//! Final renders, real-time views, and the turns they take on the GPU.

use crate::{
    Engine, Error,
    engine::now_ms,
    resident::{Geometry, Resident},
    scene::{Camera, Extent, Version},
    tracer::{Batch, Target, Tracer},
};
use std::{
    future::Future,
    pin::Pin,
    sync::Arc,
    task::{Context, Poll, Waker},
};

/// How paths find light. The first is for rendering; the other two exist to
/// check that all three converge to the same image.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u32)]
pub enum Sampling {
    /// Samples lights and the material, and weights both by the power
    /// heuristic.
    #[default]
    Mis = 0,
    /// Finds light only by sampling the lights.
    Light = 1,
    /// Finds light only by following the material's reflection.
    Material = 2,
}

/// The numbers samples are drawn from. Both converge to the same image and
/// differ only in noise. The default is chosen by measuring both under the
/// same conditions; the other exists to compare and check against.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u32)]
pub enum Sequence {
    /// A Sobol sequence scrambled for each pixel (Burley 2020), which spreads
    /// the samples of a pixel more evenly than independent numbers do.
    #[default]
    Sobol = 0,
    /// Independent random numbers.
    Random = 1,
}

/// Settings that trade accuracy for speed or pick the random sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Settings {
    /// How many times a path may scatter. Light that needs more bounces is
    /// lost, which darkens the image; the default of 8 trades that for speed.
    /// With [`Settings::MAX_BOUNCES`] the loss is below what an image can
    /// show, and paths that carry little light end early by chance instead,
    /// which loses nothing on average.
    pub max_bounces: u32,
    /// Selects the random numbers, or the scramble of the Sobol sequence.
    /// The same seed gives the same image on the same adapter, and another
    /// seed gives noise of its own.
    pub seed: u32,
    /// See [`Sampling`].
    pub sampling: Sampling,
    /// See [`Sequence`].
    pub sequence: Sequence,
}

impl Settings {
    /// The most bounces a render may ask for. Renders that are compared with
    /// reference images or closed-form answers use it, so that the path
    /// length limit takes no part in the result.
    pub const MAX_BOUNCES: u32 = 64;
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            max_bounces: 8,
            seed: 0,
            sampling: Sampling::Mis,
            sequence: Sequence::Sobol,
        }
    }
}

/// What a final render draws.
#[derive(Debug, Clone)]
pub struct RenderDesc {
    /// The scene version to draw. Later edits do not reach this render.
    pub version: Version,
    /// Where the image is seen from.
    pub camera: Camera,
    /// The image size.
    pub extent: Extent,
    /// How many samples each pixel gets.
    pub samples: u32,
    /// See [`Settings`].
    pub settings: Settings,
}

/// A rendered image in linear RGB.
#[derive(Debug, Clone, PartialEq)]
pub struct Image {
    /// The image size.
    pub extent: Extent,
    /// Rows from the top, `[red, green, blue, alpha]`. Alpha is 0 for a pixel
    /// that has no sample yet and 1 otherwise.
    pub pixels: Vec<[f32; 4]>,
}

/// How far a final render is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Progress {
    /// Samples every pixel has.
    pub samples: u32,
    /// Samples the render was asked for.
    pub of: u32,
}

/// What a real-time view drew in one frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Frame {
    /// The [`Version::id`] the frame shows.
    pub version: u64,
    /// Samples accumulated since the view last started over.
    pub samples: u32,
}

/// A batch of a final render should take about this long, so that a view
/// never waits much longer for its turn.
const BATCH_MS: f64 = 8.0;
const SMALLEST_BATCH: u32 = 4096;

impl Engine {
    /// The scene this engine renders. The handle can be sent to any thread.
    #[must_use]
    pub fn scene(&self) -> &crate::Scene {
        &self.inner.scene
    }

    /// Prepares a final render. It draws while [`Job::advance`] or
    /// [`Job::finish`] is awaited, and stops when the job is dropped.
    #[must_use]
    pub fn render(&self, desc: RenderDesc) -> Job {
        Job {
            engine: self.clone(),
            desc,
            gpu: None,
            sample: 0,
            pixel: 0,
            budget: SMALLEST_BATCH,
            view_batches: 0,
        }
    }

    /// Prepares a real-time view of the latest scene version.
    #[must_use]
    pub fn view(&self, camera: Camera, extent: Extent) -> View {
        View {
            engine: self.clone(),
            camera,
            extent,
            settings: Settings::default(),
            gpu: None,
            samples: 0,
            restart: true,
        }
    }

    async fn tracer(&self) -> Result<Arc<Tracer>, Error> {
        if let Some(tracer) = lock(&self.inner.tracer).clone() {
            return Ok(tracer);
        }
        let built = Arc::new(
            self.checked(|| Tracer::new(self.device(), self.tracing()))
                .await?,
        );
        Ok(lock(&self.inner.tracer).get_or_insert(built).clone())
    }

    /// The GPU copy of a version, shared with every render that pins it.
    async fn resident(&self, version: &Version) -> Result<Arc<Resident>, Error> {
        let data = &version.0;
        let geometry = {
            let mut cache = lock(&self.inner.cache);
            cache
                .residents
                .retain(|resident| resident.strong_count() > 0);
            let found = cache.residents.iter().filter_map(std::sync::Weak::upgrade);
            if let Some(resident) = found
                .into_iter()
                .find(|resident| resident.version == *version)
            {
                return Ok(resident);
            }
            // The last geometry is this version's if the mesh table did not
            // change, and otherwise lends the new one the BLASes of the
            // meshes both have.
            match cache.geometry.upgrade() {
                Some(last) if last.matches(data) => (Some(last), None),
                last => (None, last),
            }
        };
        let (geometry, last) = geometry;
        let built = self
            .checked(|| {
                let geometry = match geometry {
                    Some(geometry) => geometry,
                    None => Arc::new(Geometry::build(self, data, last.as_deref())?),
                };
                Resident::build(self, version, geometry).map(Arc::new)
            })
            .await??;
        let mut cache = lock(&self.inner.cache);
        cache.geometry = Arc::downgrade(&built.geometry);
        cache.residents.push(Arc::downgrade(&built));
        Ok(built)
    }

    /// Runs one batch when it is this caller's turn and returns how long the
    /// GPU took.
    async fn batch(&self, priority: Priority, gpu: &mut Gpu, batch: Batch) -> Result<f64, Error> {
        let turn = Turn {
            engine: self,
            priority,
            waiting: false,
        }
        .await;
        let started = now_ms();
        self.checked(|| gpu.target.submit(self, &gpu.tracer, &gpu.scene, batch))
            .await?;
        self.settle().await?;
        drop(turn);
        Ok(now_ms() - started)
    }

    async fn image(&self, target: &Target) -> Result<Image, Error> {
        let bytes = self
            .read(&target.accum, target.extent.pixels() * 16)
            .await?;
        let pixels = bytemuck::cast_slice::<u8, [f32; 4]>(&bytes)
            .iter()
            .map(|&[r, g, b, count]| {
                if count > 0.0 {
                    [r / count, g / count, b / count, 1.0]
                } else {
                    [0.0; 4]
                }
            })
            .collect();
        Ok(Image {
            extent: target.extent,
            pixels,
        })
    }
}

fn lock<T>(mutex: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// What a job or view holds on the GPU.
#[derive(Debug)]
struct Gpu {
    tracer: Arc<Tracer>,
    scene: Arc<Resident>,
    target: Target,
}

/// A final render in progress.
///
/// Dropping it stops the render at the next batch.
#[derive(Debug)]
pub struct Job {
    engine: Engine,
    desc: RenderDesc,
    gpu: Option<Gpu>,
    sample: u32,
    pixel: u32,
    budget: u32,
    /// The view batches the engine had run when this job last looked.
    view_batches: u64,
}

impl Job {
    /// How many samples are complete.
    #[must_use]
    pub fn progress(&self) -> Progress {
        Progress {
            samples: self.sample,
            of: self.desc.samples,
        }
    }

    fn done(&self) -> bool {
        self.sample >= self.desc.samples || self.desc.extent.pixels() == 0
    }

    /// Renders one batch: one sample for a run of pixels.
    ///
    /// # Errors
    ///
    /// [`Error::Limit`] if the image or scene is beyond the baseline limits,
    /// and [`Error::Device`] if the GPU rejects the work.
    pub async fn advance(&mut self) -> Result<Progress, Error> {
        if self.done() {
            return Ok(self.progress());
        }
        let engine = self.engine.clone();
        if self.gpu.is_none() {
            let tracer = engine.tracer().await?;
            let scene = engine.resident(&self.desc.version).await?;
            let (extent, settings) = (self.desc.extent, self.desc.settings);
            // Room for several samples of a small image in one batch.
            let work = extent.pixels() * u64::from(self.desc.samples);
            let capacity = u32::try_from(work).unwrap_or(u32::MAX);
            let target = engine
                .checked(|| Target::new(&engine, extent, settings, capacity))
                .await??;
            self.gpu = Some(Gpu {
                tracer,
                scene,
                target,
            });
        }
        let gpu = self.gpu.as_mut().expect("created above");
        let total = self.desc.extent.pixels();
        let left = u64::from(self.desc.samples - self.sample) * total - u64::from(self.pixel);
        let paths = self.budget.min(gpu.target.capacity);
        let paths = u32::try_from(left).map_or(paths, |left| paths.min(left));
        let batch = Batch {
            camera: self.desc.camera,
            sample: self.sample,
            first_pixel: self.pixel,
            paths,
        };
        let elapsed = engine.batch(Priority::Final, gpu, batch).await?;
        // Short batches only serve a view that waits for its turn. Without
        // one, larger batches spend less of the time on fixed costs.
        let view_batches = lock(&engine.inner.turns).view_batches;
        let beside_a_view = std::mem::replace(&mut self.view_batches, view_batches) != view_batches;
        if beside_a_view && elapsed > BATCH_MS * 2.0 {
            self.budget = (paths / 2).max(SMALLEST_BATCH);
        } else if !beside_a_view || elapsed < BATCH_MS / 2.0 {
            self.budget = paths.saturating_mul(2);
        }
        let place = u64::from(self.pixel) + u64::from(paths);
        self.sample += u32::try_from(place / total).expect("at most the paths of one batch");
        self.pixel = u32::try_from(place % total).expect("checked by Target::new");
        Ok(self.progress())
    }

    /// The image so far. Pixels of a sample still in progress have one sample
    /// more than the rest.
    ///
    /// # Errors
    ///
    /// [`Error::Device`] if the image cannot be read back.
    pub async fn preview(&mut self) -> Result<Image, Error> {
        match &self.gpu {
            Some(gpu) => self.engine.image(&gpu.target).await,
            None => Ok(blank(self.desc.extent)),
        }
    }

    /// Renders the remaining samples and returns the image.
    ///
    /// # Errors
    ///
    /// As [`Job::advance`].
    pub async fn finish(mut self) -> Result<Image, Error> {
        while !self.done() {
            self.advance().await?;
        }
        self.preview().await
    }
}

fn blank(extent: Extent) -> Image {
    let pixels = usize::try_from(extent.pixels()).unwrap_or(0);
    Image {
        extent,
        pixels: vec![[0.0; 4]; pixels],
    }
}

/// A real-time view: every frame adds a sample of the latest scene version.
///
/// The accumulation starts over when the scene, the camera, the size or the
/// settings change.
#[derive(Debug)]
pub struct View {
    engine: Engine,
    camera: Camera,
    extent: Extent,
    settings: Settings,
    gpu: Option<Gpu>,
    samples: u32,
    restart: bool,
}

impl View {
    /// Moves the camera.
    pub fn set_camera(&mut self, camera: Camera) {
        self.restart |= camera != self.camera;
        self.camera = camera;
    }

    /// Changes the image size. While one side is zero, frames draw nothing.
    pub fn resize(&mut self, extent: Extent) {
        if extent != self.extent {
            self.extent = extent;
            self.gpu = None;
            self.restart = true;
        }
    }

    /// Changes the settings.
    pub fn set_settings(&mut self, settings: Settings) {
        if settings != self.settings {
            self.settings = settings;
            self.gpu = None;
            self.restart = true;
        }
    }

    /// Draws one more sample of the latest scene version.
    ///
    /// # Errors
    ///
    /// As [`Job::advance`].
    pub async fn frame(&mut self) -> Result<Frame, Error> {
        let engine = self.engine.clone();
        let version = engine.scene().latest();
        if self.extent.pixels() == 0 {
            self.samples = 0;
            return Ok(Frame {
                version: version.id(),
                samples: 0,
            });
        }
        match &mut self.gpu {
            Some(gpu) if gpu.scene.version == version => {}
            Some(gpu) => {
                gpu.scene = engine.resident(&version).await?;
                self.restart = true;
            }
            None => {
                let tracer = engine.tracer().await?;
                let scene = engine.resident(&version).await?;
                let (extent, settings) = (self.extent, self.settings);
                // A frame is one sample, so one path for each pixel is enough.
                let capacity = u32::try_from(extent.pixels()).unwrap_or(u32::MAX);
                let target = engine
                    .checked(|| Target::new(&engine, extent, settings, capacity))
                    .await??;
                self.gpu = Some(Gpu {
                    tracer,
                    scene,
                    target,
                });
                self.restart = true;
            }
        }
        let gpu = self.gpu.as_mut().expect("created above");
        if std::mem::take(&mut self.restart) {
            // Sample 0 starts every pixel's sum again.
            self.samples = 0;
        }
        let total = u32::try_from(self.extent.pixels()).expect("checked by Target::new");
        let mut first_pixel = 0;
        while first_pixel < total {
            let paths = (total - first_pixel).min(gpu.target.capacity);
            let batch = Batch {
                camera: self.camera,
                sample: self.samples,
                first_pixel,
                paths,
            };
            engine.batch(Priority::View, gpu, batch).await?;
            first_pixel += paths;
        }
        self.samples += 1;
        Ok(Frame {
            version: version.id(),
            samples: self.samples,
        })
    }

    /// Reads the accumulated image back to the CPU.
    ///
    /// # Errors
    ///
    /// [`Error::Device`] if the image cannot be read back.
    pub async fn image(&mut self) -> Result<Image, Error> {
        match &self.gpu {
            Some(gpu) if !self.restart => self.engine.image(&gpu.target).await,
            _ => Ok(blank(self.extent)),
        }
    }
}

// ------------------------------------------------------------------- turns

/// Who is asking for the GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Priority {
    View,
    Final,
}

/// Who holds the GPU and who waits for it.
///
/// One batch runs at a time. A view goes before final renders, except that a
/// waiting final render gets one batch between two view batches, so both keep
/// advancing.
#[derive(Debug, Default)]
pub(crate) struct Turns {
    busy: bool,
    views: u32,
    finals: u32,
    last_was_view: bool,
    /// How many batches views have run, so a final render can tell whether
    /// a view is drawing beside it.
    view_batches: u64,
    wakers: Vec<Waker>,
}

struct Turn<'a> {
    engine: &'a Engine,
    priority: Priority,
    waiting: bool,
}

impl Turn<'_> {
    fn waiters(&self, turns: &mut Turns, change: i32) {
        let count = match self.priority {
            Priority::View => &mut turns.views,
            Priority::Final => &mut turns.finals,
        };
        *count = count.saturating_add_signed(change);
    }
}

impl<'a> Future for Turn<'a> {
    type Output = Held<'a>;

    fn poll(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Held<'a>> {
        let mut turns = lock(&self.engine.inner.turns);
        let others_wait = match self.priority {
            Priority::View => turns.finals > 0 && turns.last_was_view,
            Priority::Final => turns.views > 0 && !turns.last_was_view,
        };
        if turns.busy || others_wait {
            if !self.waiting {
                self.waiters(&mut turns, 1);
                self.waiting = true;
            }
            turns.wakers.push(context.waker().clone());
            return Poll::Pending;
        }
        if self.waiting {
            self.waiters(&mut turns, -1);
            self.waiting = false;
        }
        turns.busy = true;
        Poll::Ready(Held {
            engine: self.engine,
            priority: self.priority,
        })
    }
}

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        if self.waiting {
            let mut turns = lock(&self.engine.inner.turns);
            self.waiters(&mut turns, -1);
            wake(turns);
        }
    }
}

struct Held<'a> {
    engine: &'a Engine,
    priority: Priority,
}

impl Drop for Held<'_> {
    fn drop(&mut self) {
        let mut turns = lock(&self.engine.inner.turns);
        turns.busy = false;
        turns.last_was_view = self.priority == Priority::View;
        if self.priority == Priority::View {
            turns.view_batches += 1;
        }
        wake(turns);
    }
}

fn wake(mut turns: std::sync::MutexGuard<'_, Turns>) {
    let wakers = std::mem::take(&mut turns.wakers);
    drop(turns);
    for waker in wakers {
        waker.wake();
    }
}

/// The scene state an engine keeps on the GPU.
#[derive(Debug, Default)]
pub(crate) struct Cache {
    /// Both are weak: what no render or view pins is released.
    geometry: std::sync::Weak<Geometry>,
    residents: Vec<std::sync::Weak<Resident>>,
}

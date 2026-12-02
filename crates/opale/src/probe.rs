//! Checks that an adapter runs the kind of kernel path tracing needs.

use crate::{Engine, Error, engine::now_ms, sequence};

const LEAF: u32 = u32::MAX;
const LEAVES: usize = 4096;
const KEY_SPACE: u32 = 1 << 20;
const GROUP: u32 = 64;

/// What [`Engine::probe`] measured.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Probe {
    /// How many keys the kernel looked up.
    pub keys: u32,
    /// How many tree nodes the kernel visited in total.
    pub visits: u64,
    /// Milliseconds to compile the kernel and run it once on a few keys.
    pub prepare_ms: f64,
    /// Milliseconds to look up all keys, from submission to completion.
    pub run_ms: f64,
}

impl Engine {
    /// Runs a known-answer kernel and compares every result with the CPU.
    ///
    /// The kernel walks a bounding tree with a local stack, writes a result per
    /// key and queues the keys that hit through an atomic counter, like the
    /// path tracing kernels.
    ///
    /// # Errors
    ///
    /// [`Error::Device`] if the adapter rejects the kernel, and
    /// [`Error::Mismatch`] if it runs but a result differs from the CPU's.
    pub async fn probe(&self, keys: u32) -> Result<Probe, Error> {
        let keys = keys.clamp(GROUP, GROUP * 65_535);
        let mut random = Random(0x9e37_79b9);
        let nodes = tree(&mut random);
        let lookups: Vec<u32> = (0..keys)
            .map(|_| random.next() % (KEY_SPACE + 8192))
            .collect();
        let expected: Vec<[u32; 4]> = lookups.iter().map(|&key| walk(&nodes, key)).collect();

        let started = now_ms();
        let device = self.device();
        let gpu = self
            .checked(|| {
                let storage = |label, bytes: &[u8], extra| {
                    self.upload(label, bytes, wgpu::BufferUsages::STORAGE | extra)
                };
                let module = module(device);
                let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("opale probe"),
                    layout: None,
                    module: &module,
                    entry_point: Some("main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    cache: None,
                });
                let params = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("opale probe params"),
                    size: 16,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let results = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("opale probe results"),
                    size: u64::from(keys) * 16,
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_SRC
                        | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let counters = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("opale probe counters"),
                    size: 16,
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_SRC
                        | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let queue = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("opale probe queue"),
                    size: u64::from(keys) * 4,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                let nodes = storage(
                    "opale probe nodes",
                    bytemuck::cast_slice(&nodes),
                    wgpu::BufferUsages::empty(),
                );
                let lookups = storage(
                    "opale probe keys",
                    bytemuck::cast_slice(&lookups),
                    wgpu::BufferUsages::empty(),
                );
                let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("opale probe"),
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &[
                        entry(0, &params),
                        entry(1, &nodes),
                        entry(2, &lookups),
                        entry(3, &results),
                        entry(4, &counters),
                        entry(5, &queue),
                    ],
                });
                (pipeline, bindings, params, results, counters, queue)
            })
            .await?;
        let (pipeline, bindings, params, results, counters, queue) = gpu;

        let run = |count: u32| {
            self.queue()
                .write_buffer(&params, 0, bytemuck::cast_slice(&[count, 0, 0, 0]));
            self.queue().write_buffer(&counters, 0, &[0; 16]);
            let mut encoder =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bindings, &[]);
                pass.dispatch_workgroups(count.div_ceil(GROUP), 1, 1);
            }
            self.queue().submit([encoder.finish()]);
        };

        // The first dispatch pays for shader translation and compilation.
        self.checked(|| run(GROUP)).await?;
        self.settle().await?;
        let prepared = now_ms();
        self.checked(|| run(keys)).await?;
        self.settle().await?;
        let finished = now_ms();

        let results = self.read(&results, u64::from(keys) * 16).await?;
        let counters = self.read(&counters, 16).await?;
        let queue = self.read(&queue, u64::from(keys) * 4).await?;
        let results: &[[u32; 4]] = bytemuck::cast_slice(&results);
        let counters: &[u32] = bytemuck::cast_slice(&counters);
        let queue: &[u32] = bytemuck::cast_slice(&queue);

        let mut visits = 0u64;
        let mut hitting = Vec::new();
        for (index, (got, want)) in (0u32..).zip(results.iter().zip(&expected)) {
            let (sum, expected_sum) = (f32::from_bits(got[3]), f32::from_bits(want[3]));
            // A few ulps per square root and per addition, across drivers.
            let close = (sum - expected_sum).abs() <= expected_sum.abs() * 1e-5;
            if got[..3] != want[..3] || !close {
                return Err(Error::Mismatch(format!(
                    "key {index} gave hits {}, sum {}, steps {}, total {sum}; \
                     expected {}, {}, {}, {expected_sum}",
                    got[0], got[1], got[2], want[0], want[1], want[2],
                )));
            }
            visits += u64::from(want[2]);
            if want[0] > 0 {
                hitting.push(index);
            }
        }
        if counters[0] != keys || counters[1] as usize != hitting.len() {
            return Err(Error::Mismatch(format!(
                "the atomic counters say {} keys ran and {} were queued; expected {keys} and {}",
                counters[0],
                counters[1],
                hitting.len(),
            )));
        }
        // Kernel invocations race for queue slots, so only the set is fixed.
        let mut queued = queue[..hitting.len()].to_vec();
        queued.sort_unstable();
        if queued != hitting {
            return Err(Error::Mismatch(
                "the queue does not hold each hitting key exactly once".to_owned(),
            ));
        }
        Ok(Probe {
            keys,
            visits,
            prepare_ms: prepared - started,
            run_ms: finished - prepared,
        })
    }

    /// Draws the scrambled Sobol sequence of
    /// [`Sequence::Sobol`](crate::Sequence::Sobol) on the adapter and compares
    /// every number with `reference`, bit for bit.
    ///
    /// The sequence is the `sobol_burley` crate 0.5.0, ported to WGSL. opale
    /// gives a seed to every pixel, [`Settings::seed`](crate::Settings::seed),
    /// run of 65,536 samples and group of four dimensions, and the numbers of
    /// a group at sample `s` are the crate's `sample_4d(s % 65_536, 0, seed)`.
    /// `reference(s % 65_536, seed)` must return those, by calling the crate,
    /// which opale depends on in its tests only. The kernel draws `count`
    /// groups, for pixels, samples, seeds and groups of every size.
    ///
    /// # Errors
    ///
    /// [`Error::Device`] if the adapter rejects the kernel, and
    /// [`Error::Mismatch`] if a number differs from the reference's.
    // Public only so that opale's own tests, which have the crate, can pass
    // it in; it is not part of the API in docs/01.
    #[doc(hidden)]
    pub async fn probe_sequence(
        &self,
        count: u32,
        reference: impl Fn(u32, u32) -> [f32; 4],
    ) -> Result<(), Error> {
        let count = count.clamp(GROUP, GROUP * 65_535);
        let draws = draws(count);
        let device = self.device();
        let results = self
            .checked(|| {
                let module = module(device);
                let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("opale probe sequence"),
                    layout: None,
                    module: &module,
                    entry_point: Some("sequence"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    cache: None,
                });
                let params = self.upload(
                    "opale probe sequence params",
                    bytemuck::cast_slice(&[count, 0, 0, 0]),
                    wgpu::BufferUsages::UNIFORM,
                );
                let inputs = self.upload(
                    "opale probe sequence draws",
                    bytemuck::cast_slice(&draws),
                    wgpu::BufferUsages::STORAGE,
                );
                let results = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("opale probe sequence results"),
                    size: u64::from(count) * 16,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("opale probe sequence"),
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &[entry(0, &params), entry(3, &results), entry(6, &inputs)],
                });
                let mut encoder =
                    device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
                {
                    let mut pass =
                        encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                    pass.set_pipeline(&pipeline);
                    pass.set_bind_group(0, &bindings, &[]);
                    pass.dispatch_workgroups(count.div_ceil(GROUP), 1, 1);
                }
                self.queue().submit([encoder.finish()]);
                results
            })
            .await?;
        let drawn = self.read(&results, u64::from(count) * 16).await?;
        let drawn: &[[u32; 4]] = bytemuck::cast_slice(&drawn);
        for (got, &[pixel, sample, base, group]) in drawn.iter().zip(&draws) {
            let seed = sequence::group_seed(pixel, sample, base, group);
            let want = reference(sample & 0xffff, seed).map(f32::to_bits);
            if *got != want {
                return Err(Error::Mismatch(format!(
                    "the Sobol sequence at pixel {pixel}, sample {sample}, seed {base}, \
                     group {group} gave {got:08x?}; expected {want:08x?}"
                )));
            }
        }
        Ok(())
    }
}

/// The probe's kernels, with `sequence.wgsl` after them as the path tracing
/// kernels have it.
fn module(device: &wgpu::Device) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("opale probe"),
        source: wgpu::ShaderSource::Wgsl(
            concat!(include_str!("probe.wgsl"), include_str!("sequence.wgsl")).into(),
        ),
    })
}

/// What [`Engine::probe_sequence`] draws: a pixel, a sample, a seed and a
/// group each. Edge cases come first; the rest take samples of every size, so
/// that many fall past the first run of 65,536, small seeds as well as any,
/// and every group the kernels use.
fn draws(count: u32) -> Vec<[u32; 4]> {
    let edges = [
        [0, 0, 0, 0],
        [0, 0xffff, 0, 0],
        [0, 0x1_0000, 0, 0],
        [1, 0x1_ffff, 1, 1],
        [8_388_607, 1 << 20, 7, 2],
        [u32::MAX, u32::MAX, u32::MAX, 128],
    ];
    let mut random = Random(0x2545_f491);
    (0..count)
        .map(|index| {
            if let Some(&edge) = edges.get(index as usize) {
                return edge;
            }
            let pixel = random.next() % (1 << 23);
            let sample = random.next() >> (index % 32);
            let base = if index % 4 == 0 {
                index % 16
            } else {
                random.next()
            };
            [pixel, sample, base, index % 129]
        })
        .collect()
}

fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

/// The same generator on every platform, so every adapter gets the same tree.
struct Random(u32);

impl Random {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }
}

/// A bounding tree over random key intervals, root first.
fn tree(random: &mut Random) -> Vec<[u32; 4]> {
    let mut leaves: Vec<[u32; 3]> = (0..LEAVES)
        .map(|_| {
            let lo = random.next() % KEY_SPACE;
            let hi = lo + 1 + random.next() % 4096;
            [lo, hi, random.next()]
        })
        .collect();
    leaves.sort_unstable();
    let mut nodes = Vec::with_capacity(LEAVES * 2);
    build(&leaves, &mut nodes);
    nodes
}

fn build(leaves: &[[u32; 3]], nodes: &mut Vec<[u32; 4]>) -> u32 {
    let index = nodes.len();
    if let [[lo, hi, payload]] = *leaves {
        nodes.push([lo, hi, LEAF, payload]);
    } else {
        nodes.push([0; 4]);
        let (left, right) = leaves.split_at(leaves.len() / 2);
        let (left, right) = (build(left, nodes), build(right, nodes));
        let (a, b) = (nodes[left as usize], nodes[right as usize]);
        nodes[index] = [a[0].min(b[0]), a[1].max(b[1]), left, right];
    }
    u32::try_from(index).expect("the probe tree is small")
}

/// What the kernel must compute for one key: hits, payload sum, steps, total.
fn walk(nodes: &[[u32; 4]], key: u32) -> [u32; 4] {
    let mut stack = vec![0u32];
    let (mut hits, mut sum, mut steps, mut total) = (0u32, 0u32, 0u32, 0f32);
    while let Some(index) = stack.pop() {
        let [lo, hi, left, right] = nodes[index as usize];
        steps += 1;
        if key < lo || key >= hi {
            continue;
        }
        if left == LEAF {
            hits += 1;
            sum = sum.wrapping_add(right);
            #[allow(clippy::cast_precision_loss)]
            let value = (right & 1023) as f32 + 1.0;
            total += value.sqrt();
            continue;
        }
        stack.push(left);
        stack.push(right);
    }
    [hits, sum, steps, total.to_bits()]
}

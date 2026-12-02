//! Test bodies that run unchanged on the native adapters and in the browser.

use super::{centre_mean, cuboid, grid_means, largest_difference, quad, sphere, together};
use opale::{
    Camera, Engine, Environment, Error, Extent, Image, Light, OpenPbr, RenderDesc, Sampling,
    Sequence, Settings, Transform, Vec3, Version,
};

const UP: Vec3 = [0.0, 1.0, 0.0];

fn camera(position: Vec3, target: Vec3, vertical_fov: f32) -> Camera {
    Camera {
        position,
        target,
        up: UP,
        vertical_fov,
    }
}

/// Settings for a render that is compared with a known answer. The path
/// length limit is as far out as it goes, so it takes no part in the result.
pub fn exact() -> Settings {
    Settings {
        max_bounces: Settings::MAX_BOUNCES,
        ..Settings::default()
    }
}

fn matte(color: Vec3) -> OpenPbr {
    OpenPbr {
        base_color: color,
        specular_weight: 0.0,
        ..OpenPbr::default()
    }
}

async fn render(
    engine: &Engine,
    version: &Version,
    camera: Camera,
    side: u32,
    samples: u32,
    settings: Settings,
) -> Image {
    engine
        .render(RenderDesc {
            version: version.clone(),
            camera,
            extent: Extent::new(side, side),
            samples,
            settings,
        })
        .finish()
        .await
        .expect("the render finishes")
}

#[track_caller]
fn assert_close(actual: [f32; 3], expected: [f32; 3], tolerance: f32, what: &str) {
    for channel in 0..3 {
        let error = (actual[channel] - expected[channel]).abs();
        assert!(
            error <= tolerance * expected[channel].abs().max(1e-3),
            "{what}: got {actual:?}, expected {expected:?} within {}%",
            tolerance * 100.0
        );
    }
}

/// Lets the other future of [`together`] run.
async fn breathe() {
    let mut waited = false;
    std::future::poll_fn(|context| {
        if std::mem::replace(&mut waited, true) {
            std::task::Poll::Ready(())
        } else {
            context.waker().wake_by_ref();
            std::task::Poll::Pending
        }
    })
    .await;
}

// ------------------------------------------------------- analytic checks

/// A convex diffuse object in uniform light shows albedo × radiance.
pub async fn diffuse_sphere_in_uniform_light(engine: &Engine) {
    let (albedo, light) = ([0.2, 0.5, 0.8], [1.0, 0.5, 2.0]);
    let mut edit = engine.scene().edit();
    let ball = edit.mesh(sphere(24, 48));
    let paint = edit.material(matte(albedo));
    edit.instances(ball, paint, &[Transform::IDENTITY]);
    edit.environment(Environment::Uniform(light));
    let version = edit.commit();
    let view = camera([0.0, 0.0, 4.0], [0.0; 3], 0.6);
    let image = render(engine, &version, view, 64, 64, exact()).await;
    let expected = [0, 1, 2].map(|channel| albedo[channel] * light[channel]);
    assert_close(centre_mean(&image, 0.3), expected, 0.015, "the sphere");
    assert_eq!(
        image.pixels[0],
        [light[0], light[1], light[2], 1.0],
        "the background"
    );
}

/// A large diffuse plane under uniform light shows albedo × radiance.
pub async fn diffuse_plane_under_uniform_light(engine: &Engine) {
    let (albedo, light) = ([0.7, 0.4, 0.1], [0.8, 1.6, 2.4]);
    let mut edit = engine.scene().edit();
    let floor = edit.mesh(quad(
        [-50.0, 0.0, 50.0],
        [100.0, 0.0, 0.0],
        [0.0, 0.0, -100.0],
    ));
    let paint = edit.material(matte(albedo));
    edit.instances(floor, paint, &[Transform::IDENTITY]);
    edit.environment(Environment::Uniform(light));
    let version = edit.commit();
    let view = camera([0.0, 3.0, 0.0], [0.0, 0.0, 0.01], 0.4);
    let image = render(engine, &version, view, 64, 64, exact()).await;
    let expected = [0, 1, 2].map(|channel| albedo[channel] * light[channel]);
    assert_close(centre_mean(&image, 0.8), expected, 0.015, "the plane");
}

/// A mirror-like metal with reflectivity 1 in uniform light shows the light.
pub async fn mirror_metal_in_uniform_light(engine: &Engine) {
    let light = [1.5, 1.0, 0.5];
    let mut edit = engine.scene().edit();
    let ball = edit.mesh(sphere(24, 48));
    let chrome = edit.material(OpenPbr {
        base_color: [1.0; 3],
        base_metalness: 1.0,
        specular_roughness: 0.0,
        ..OpenPbr::default()
    });
    edit.instances(ball, chrome, &[Transform::IDENTITY]);
    edit.environment(Environment::Uniform(light));
    let version = edit.commit();
    let view = camera([0.0, 0.0, 4.0], [0.0; 3], 0.6);
    let image = render(engine, &version, view, 64, 64, exact()).await;
    assert_close(centre_mean(&image, 0.3), light, 0.015, "the mirror");
}

/// A white dielectric keeps all the light it receives: what its specular
/// layer does not reflect, its base does. In uniform light it shows the light,
/// whatever its roughness.
pub async fn white_dielectric_in_uniform_light(engine: &Engine) {
    let light = [0.9, 1.2, 0.6];
    let mut edit = engine.scene().edit();
    let ball = edit.mesh(sphere(32, 64));
    let mut positions = Vec::new();
    for (index, roughness) in [0.1, 0.5, 1.0].into_iter().enumerate() {
        let paint = edit.material(OpenPbr {
            base_color: [1.0; 3],
            specular_roughness: roughness,
            ..OpenPbr::default()
        });
        // Far enough apart that no sphere lights another.
        let position = [index as f32 * 1000.0, 0.0, 0.0];
        edit.instances(ball, paint, &[Transform::translation(position)]);
        positions.push((roughness, position));
    }
    edit.environment(Environment::Uniform(light));
    let version = edit.commit();
    for (roughness, [x, y, z]) in positions {
        let view = camera([x, y, z + 4.0], [x, y, z], 0.6);
        let image = render(engine, &version, view, 48, 128, exact()).await;
        assert_close(
            centre_mean(&image, 0.3),
            light,
            0.01,
            &format!("the dielectric of roughness {roughness}"),
        );
    }
}

/// The fraction of light a rough conductor of reflectivity 1 reflects towards
/// a viewer at cosine `mu`, by quadrature over the incoming directions. It is
/// below 1 because the microfacet model drops light that hits two facets.
fn conductor_albedo(alpha: f64, mu: f64) -> f64 {
    const STEPS: usize = 256;
    let lambda = |cosine: f64| {
        let tan2 = (1.0 - cosine * cosine).max(0.0) / (cosine * cosine);
        0.5 * ((1.0 + alpha * alpha * tan2).sqrt() - 1.0)
    };
    let out = [(1.0 - mu * mu).sqrt(), 0.0, mu];
    let mut total = 0.0;
    for polar in 0..STEPS {
        let cosine = (polar as f64 + 0.5) / STEPS as f64;
        let sine = (1.0 - cosine * cosine).sqrt();
        for around in 0..STEPS {
            let phi = 2.0 * core::f64::consts::PI * (around as f64 + 0.5) / STEPS as f64;
            let incoming = [sine * phi.cos(), sine * phi.sin(), cosine];
            let half = [0, 1, 2].map(|axis| out[axis] + incoming[axis]);
            let length = half.iter().map(|part| part * part).sum::<f64>().sqrt();
            let facet = half[2] / length;
            let spread = facet * facet * (alpha * alpha - 1.0) + 1.0;
            let normals = alpha * alpha / (core::f64::consts::PI * spread * spread);
            let visible = 1.0 / (1.0 + lambda(mu) + lambda(cosine));
            // The cosine of the rendering equation cancels the one in the BRDF.
            total += normals * visible / (4.0 * mu);
        }
    }
    total * 2.0 * core::f64::consts::PI / (STEPS * STEPS) as f64
}

/// A rough metal of reflectivity 1 in uniform light shows the light times
/// the albedo of its microfacet lobe, which quadrature gives independently.
pub async fn rough_metal_in_uniform_light(engine: &Engine) {
    let roughness = 0.7f32;
    let mut edit = engine.scene().edit();
    let ball = edit.mesh(sphere(48, 96));
    let metal = edit.material(OpenPbr {
        base_color: [1.0; 3],
        base_metalness: 1.0,
        specular_roughness: roughness,
        ..OpenPbr::default()
    });
    edit.instances(ball, metal, &[Transform::IDENTITY]);
    edit.environment(Environment::Uniform([1.0; 3]));
    let version = edit.commit();
    // A narrow view of the point that faces the camera.
    let view = camera([0.0, 0.0, 4.0], [0.0; 3], 0.02);
    let image = render(engine, &version, view, 32, 256, exact()).await;
    let expected = conductor_albedo(f64::from(roughness * roughness), 0.9999) as f32;
    assert!((0.6..0.8).contains(&expected), "{expected}");
    assert_close(
        centre_mean(&image, 0.9),
        [expected; 3],
        0.015,
        "the rough metal",
    );
}

/// The point under the centre of a square light on a parallel diffuse plane
/// has the irradiance of the closed-form form factor.
pub async fn plane_under_a_square_light(engine: &Engine) {
    let (albedo, radiance, side, height) = (0.8f32, 10.0f32, 1.0f32, 1.0f32);
    let mut edit = engine.scene().edit();
    let floor = edit.mesh(quad(
        [-20.0, 0.0, 20.0],
        [40.0, 0.0, 0.0],
        [0.0, 0.0, -40.0],
    ));
    let paint = edit.material(matte([albedo; 3]));
    edit.instances(floor, paint, &[Transform::IDENTITY]);
    let half = side * 0.5;
    // `edge_u × edge_v` points down, towards the plane.
    edit.light(Light::area(
        [-half, height, -half],
        [side, 0.0, 0.0],
        [0.0, 0.0, side],
        [radiance; 3],
    ));
    let version = edit.commit();

    // Irradiance below the centre is four times that below the corner of a
    // quarter of the light.
    let term = half / half.hypot(height) * (half / half.hypot(height)).atan();
    let irradiance = 2.0 * radiance * (term + term);
    let expected = albedo * irradiance / core::f32::consts::PI;

    // A view narrow enough that every pixel sees the point below the centre.
    let view = camera([2.0, 1.5, 2.0], [0.0; 3], 0.004);
    for sampling in [Sampling::Mis, Sampling::Light, Sampling::Material] {
        let settings = Settings {
            sampling,
            ..exact()
        };
        let samples = if sampling == Sampling::Material {
            256
        } else {
            64
        };
        let image = render(engine, &version, view, 48, samples, settings).await;
        let tolerance = if sampling == Sampling::Material {
            0.03
        } else {
            0.01
        };
        assert_close(
            centre_mean(&image, 0.9),
            [expected; 3],
            tolerance,
            &format!("under the light with {sampling:?}"),
        );
    }
}

/// An environment image of one colour lights like uniform light.
pub async fn constant_environment_image_matches_uniform_light(engine: &Engine) {
    let (albedo, light) = ([0.6, 0.6, 0.3], [0.5, 1.0, 1.5]);
    let mut edit = engine.scene().edit();
    let ball = edit.mesh(sphere(24, 48));
    let paint = edit.material(matte(albedo));
    edit.instances(ball, paint, &[Transform::IDENTITY]);
    edit.environment(Environment::image(8, 4, vec![light; 32]).expect("a valid image"));
    let version = edit.commit();
    let view = camera([0.0, 0.0, 4.0], [0.0; 3], 0.6);
    let image = render(engine, &version, view, 64, 64, exact()).await;
    let expected = [0, 1, 2].map(|channel| albedo[channel] * light[channel]);
    assert_close(centre_mean(&image, 0.3), expected, 0.02, "the sphere");
    assert_eq!(
        image.pixels[0],
        [light[0], light[1], light[2], 1.0],
        "the background"
    );
}

/// A plane facing up under an image whose upper half is lit shows
/// albedo × radiance, whichever way the light is found.
pub async fn half_lit_environment_image_over_a_plane(engine: &Engine) {
    let (albedo, sky) = (0.5f32, [2.0, 1.0, 0.5]);
    let mut pixels = vec![sky; 16 * 4];
    pixels.extend(vec![[0.0; 3]; 16 * 4]);
    let mut edit = engine.scene().edit();
    let floor = edit.mesh(quad(
        [-50.0, 0.0, 50.0],
        [100.0, 0.0, 0.0],
        [0.0, 0.0, -100.0],
    ));
    let paint = edit.material(matte([albedo; 3]));
    edit.instances(floor, paint, &[Transform::IDENTITY]);
    edit.environment(Environment::image(16, 8, pixels).expect("a valid image"));
    let version = edit.commit();
    let view = camera([0.0, 3.0, 0.0], [0.0, 0.0, 0.01], 0.4);
    for sampling in [Sampling::Mis, Sampling::Light, Sampling::Material] {
        let settings = Settings {
            sampling,
            ..exact()
        };
        let image = render(engine, &version, view, 48, 64, settings).await;
        assert_close(
            centre_mean(&image, 0.8),
            sky.map(|channel| channel * albedo),
            0.02,
            &format!("the plane with {sampling:?}"),
        );
    }
}

fn glossy_scene(engine: &Engine) -> (Version, Camera) {
    let mut edit = engine.scene().edit();
    let floor = edit.mesh(quad(
        [-10.0, 0.0, 10.0],
        [20.0, 0.0, 0.0],
        [0.0, 0.0, -20.0],
    ));
    let ball = edit.mesh(sphere(24, 48));
    let ground = edit.material(OpenPbr {
        base_color: [0.7, 0.6, 0.5],
        specular_roughness: 0.5,
        ..OpenPbr::default()
    });
    let lacquer = edit.material(OpenPbr {
        base_color: [0.7, 0.1, 0.1],
        specular_roughness: 0.4,
        ..OpenPbr::default()
    });
    let brass = edit.material(OpenPbr {
        base_color: [0.9, 0.7, 0.3],
        base_metalness: 1.0,
        specular_roughness: 0.5,
        ..OpenPbr::default()
    });
    edit.instances(floor, ground, &[Transform::IDENTITY]);
    edit.instances(ball, lacquer, &[Transform::translation([-1.1, 1.0, 0.0])]);
    edit.instances(ball, brass, &[Transform::translation([1.1, 1.0, 0.0])]);
    edit.light(Light::area(
        [-1.5, 4.0, -1.5],
        [3.0, 0.0, 0.0],
        [0.0, 0.0, 3.0],
        [6.0, 6.0, 5.0],
    ));
    edit.environment(Environment::Uniform([0.3, 0.35, 0.4]));
    (edit.commit(), camera([0.0, 2.5, 6.0], [0.0, 0.8, 0.0], 0.7))
}

/// Light sampling alone, material sampling alone and both with multiple
/// importance sampling converge to the same image.
pub async fn the_three_sampling_modes_agree(engine: &Engine) {
    let (version, view) = glossy_scene(engine);
    let mut images = Vec::new();
    for sampling in [Sampling::Mis, Sampling::Light, Sampling::Material] {
        let settings = Settings {
            sampling,
            ..exact()
        };
        // Nine cells of 256 pixels at 512 samples. Measured on Metal over
        // eight seeds, the standard deviation of a cell is at most 0.8% and
        // two modes differ by at most 2%, so 5% is well outside the noise.
        images.push(grid_means(
            &render(engine, &version, view, 48, 512, settings).await,
            3,
        ));
    }
    for (name, other) in [("light", &images[1]), ("material", &images[2])] {
        for (cell, (mis, alone)) in images[0].iter().zip(other).enumerate() {
            assert_close(
                *alone,
                *mis,
                0.05,
                &format!("cell {cell} with {name} sampling alone"),
            );
        }
    }
}

// --------------------------------------------------------- transmission

/// The largest relative difference between any of `colours` and `expected`.
fn furthest(colours: &[[f32; 3]], expected: [f32; 3]) -> f32 {
    colours
        .iter()
        .flat_map(|colour| {
            (0..3).map(move |channel| (colour[channel] / expected[channel] - 1.0).abs())
        })
        .fold(0.0, f32::max)
}

/// A dielectric that light passes through.
fn glass(roughness: f32) -> OpenPbr {
    OpenPbr {
        specular_roughness: roughness,
        transmission_weight: 1.0,
        ..OpenPbr::default()
    }
}

/// A closed dielectric that absorbs nothing gives back all the light it
/// gets, so in uniform light it shows that light from everywhere: the
/// reflection, the refraction in and out, the reflections inside and the
/// start of every ray on the right side of the surface all have to be right
/// for that. The sphere has a normal at each corner, so this also covers
/// directions that are on one side of a triangle and the other side of its
/// normal.
pub async fn clear_glass_in_uniform_light(engine: &Engine) {
    let light = [0.9, 1.2, 0.6];
    let mut edit = engine.scene().edit();
    let ball = edit.mesh(sphere(32, 64));
    let clear = edit.material(glass(0.0));
    // Without a boundary and with a tint, light goes straight through and
    // is tinted on the way in and on the way out.
    let tint = [0.5, 0.8, 1.0];
    let tinted = edit.material(OpenPbr {
        specular_weight: 0.0,
        transmission_color: tint,
        ..glass(0.3)
    });
    // A rough boundary loses the light that meets two facets, as a rough
    // metal does. The loss is printed, not asserted.
    let frosted = edit.material(glass(0.5));
    edit.instances(ball, clear, &[Transform::IDENTITY]);
    edit.instances(ball, tinted, &[Transform::translation([1000.0, 0.0, 0.0])]);
    edit.instances(ball, frosted, &[Transform::translation([2000.0, 0.0, 0.0])]);
    let half = edit.material(OpenPbr {
        base_color: [1.0; 3],
        transmission_weight: 0.5,
        ..glass(0.0)
    });
    edit.instances(ball, half, &[Transform::translation([3000.0, 0.0, 0.0])]);
    edit.environment(Environment::Uniform(light));
    let version = edit.commit();

    let view = |x: f32| camera([x, 0.0, 4.0], [x, 0.0, 0.0], 0.6);
    let image = render(engine, &version, view(0.0), 48, 256, exact()).await;
    let cells = grid_means(&image, 4);
    println!(
        "clear glass in uniform light: the cells are within {:.2}% of it",
        100.0 * furthest(&cells, light)
    );
    for (cell, mean) in cells.into_iter().enumerate() {
        assert_close(
            mean,
            light,
            0.02,
            &format!("cell {cell} of the clear glass"),
        );
    }
    let image = render(engine, &version, view(1000.0), 48, 64, exact()).await;
    assert_close(
        centre_mean(&image, 0.3),
        [0, 1, 2].map(|channel| light[channel] * tint[channel] * tint[channel]),
        0.01,
        "the tinted glass without a boundary",
    );
    let image = render(engine, &version, view(2000.0), 48, 256, exact()).await;
    let shown = centre_mean(&image, 0.3);
    println!(
        "glass of roughness 0.5 in uniform light shows {:.3} of it",
        shown[0] / light[0]
    );
    assert!(shown[0] <= light[0] * 1.01 && shown[0] >= light[0] * 0.8);

    // Half of what the boundary does not reflect passes through and half
    // meets a white diffuse base. Neither absorbs, so the light is all there.
    let image = render(engine, &version, view(3000.0), 48, 256, exact()).await;
    let cells = grid_means(&image, 4);
    println!(
        "a transmission weight of 0.5 over a white base: the cells are within {:.2}% of the light",
        100.0 * furthest(&cells, light)
    );
    for (cell, mean) in cells.into_iter().enumerate() {
        assert_close(
            mean,
            light,
            0.02,
            &format!("cell {cell} of the half transmitting sphere"),
        );
    }
}

/// A wide slab seen head-on in uniform light. With reflectivity `R` at the
/// boundary and `a` of the light left after one crossing, the bounces inside
/// add up to `T = (1−R)²a / (1−R²a²)` let through and
/// `R′ = R + R(1−R)²a² / (1−R²a²)` sent back.
pub async fn absorbing_slab_seen_head_on(engine: &Engine) {
    let light = [1.1, 0.9, 1.3];
    let left = [0.9, 0.5, 0.2];
    let thickness = 0.5;
    let mut edit = engine.scene().edit();
    let slab = edit.mesh(cuboid(
        [-200.0, -200.0, -thickness / 2.0],
        [200.0, 200.0, thickness / 2.0],
    ));
    let tinted = edit.material(OpenPbr {
        transmission_color: left,
        transmission_depth: thickness,
        ..glass(0.0)
    });
    edit.instances(slab, tinted, &[Transform::IDENTITY]);
    let surface_tint = edit.material(OpenPbr {
        transmission_color: left,
        ..glass(0.0)
    });
    edit.instances(
        slab,
        surface_tint,
        &[Transform::translation([1000.0, 0.0, 0.0])],
    );
    edit.environment(Environment::Uniform(light));
    let version = edit.commit();
    // Narrow enough that every ray meets the slab within 0.6° of its normal.
    let view = camera([0.0, 0.0, 40.0], [0.0, 0.0, 0.0], 0.02);
    let image = render(engine, &version, view, 48, 256, exact()).await;

    let ior = f64::from(OpenPbr::default().specular_ior);
    let reflected = ((ior - 1.0) / (ior + 1.0)).powi(2);
    let expected = [0, 1, 2].map(|channel| {
        let a = f64::from(left[channel]);
        let bounces = 1.0 - reflected * reflected * a * a;
        let through = (1.0 - reflected).powi(2) * a / bounces;
        let back = reflected + reflected * (1.0 - reflected).powi(2) * a * a / bounces;
        (f64::from(light[channel]) * (through + back)) as f32
    });
    let shown = centre_mean(&image, 0.5);
    println!(
        "slab: shows {shown:?}, the closed form gives {expected:?} ({:.2}% apart)",
        100.0 * furthest(&[shown], expected)
    );
    assert_close(shown, expected, 0.01, "the slab");

    // Without a depth the colour tints each refraction instead, once on the
    // way in and once on the way out, whatever happens in between.
    let view = camera([1000.0, 0.0, 40.0], [1000.0, 0.0, 0.0], 0.02);
    let image = render(engine, &version, view, 48, 256, exact()).await;
    let expected = [0, 1, 2].map(|channel| {
        let tint = f64::from(left[channel]).powi(2);
        let bounces = 1.0 - reflected * reflected;
        let through = (1.0 - reflected).powi(2) * tint / bounces;
        let back = reflected + reflected * (1.0 - reflected).powi(2) * tint / bounces;
        (f64::from(light[channel]) * (through + back)) as f32
    });
    let shown = centre_mean(&image, 0.5);
    println!(
        "slab with a tint: shows {shown:?}, the closed form gives {expected:?} ({:.2}% apart)",
        100.0 * furthest(&[shown], expected)
    );
    assert_close(shown, expected, 0.01, "the slab with a tint");
}

/// A sheet that is not closed has its medium on the whole far side. Light
/// that enters never meets another surface: a medium that absorbs keeps all
/// of it, and one that does not shows the light beyond, dimmer by the square
/// of the index because radiance is denser inside.
pub async fn an_open_sheet_of_glass_is_a_half_space(engine: &Engine) {
    let light = [1.1, 0.9, 1.3];
    let mut edit = engine.scene().edit();
    // The front of the sheet faces +z, towards the camera.
    let sheet = edit.mesh(quad(
        [-200.0, -200.0, 0.0],
        [400.0, 0.0, 0.0],
        [0.0, 400.0, 0.0],
    ));
    let clear = edit.material(glass(0.0));
    let murky = edit.material(OpenPbr {
        transmission_color: [0.5, 0.5, 0.5],
        transmission_depth: 1.0,
        ..glass(0.0)
    });
    edit.instances(sheet, clear, &[Transform::IDENTITY]);
    edit.instances(sheet, murky, &[Transform::translation([1000.0, 0.0, 0.0])]);
    edit.environment(Environment::Uniform(light));
    let version = edit.commit();

    let ior = OpenPbr::default().specular_ior;
    let reflected = ((ior - 1.0) / (ior + 1.0)).powi(2);
    for (x, share, what) in [
        (
            0.0,
            reflected + (1.0 - reflected) / (ior * ior),
            "the clear half-space",
        ),
        (1000.0, reflected, "the absorbing half-space"),
    ] {
        let view = camera([x, 0.0, 40.0], [x, 0.0, 0.0], 0.02);
        let image = render(engine, &version, view, 48, 256, exact()).await;
        assert_close(
            centre_mean(&image, 0.5),
            light.map(|l| l * share),
            0.02,
            what,
        );
    }
}

/// Light that reaches the floor through rough glass, and the glass itself,
/// come out the same whichever way the lights are found.
pub async fn the_three_sampling_modes_agree_through_glass(engine: &Engine) {
    let mut edit = engine.scene().edit();
    let floor = edit.mesh(quad([-6.0, 0.0, 6.0], [12.0, 0.0, 0.0], [0.0, 0.0, -12.0]));
    let ball = edit.mesh(sphere(32, 64));
    let ground = edit.material(matte([0.6, 0.6, 0.6]));
    let frosted = edit.material(OpenPbr {
        transmission_color: [0.6, 0.9, 0.7],
        transmission_depth: 2.0,
        ..glass(0.6)
    });
    edit.instances(floor, ground, &[Transform::IDENTITY]);
    edit.instances(ball, frosted, &[Transform::translation([0.0, 1.2, 0.0])]);
    edit.light(Light::area(
        [-1.5, 4.0, -1.5],
        [3.0, 0.0, 0.0],
        [0.0, 0.0, 3.0],
        [6.0, 6.0, 5.0],
    ));
    edit.environment(Environment::Uniform([0.3, 0.35, 0.4]));
    let version = edit.commit();
    let view = camera([0.0, 2.5, 6.0], [0.0, 0.8, 0.0], 0.7);

    let mut images = Vec::new();
    for sampling in [Sampling::Mis, Sampling::Light, Sampling::Material] {
        let settings = Settings {
            sampling,
            ..exact()
        };
        // Material sampling alone finds the lamp through the glass only by
        // chance, so it is the noisiest of the three. Measured on Metal at
        // these 2,048 samples, the modes are at most 1.1% apart.
        images.push(grid_means(
            &render(engine, &version, view, 48, 2048, settings).await,
            3,
        ));
    }
    for (name, other) in [("light", &images[1]), ("material", &images[2])] {
        let apart = images[0]
            .iter()
            .zip(other)
            .map(|(mis, alone)| furthest(&[*alone], *mis))
            .fold(0.0, f32::max);
        println!(
            "through glass, {name} sampling alone is within {:.2}% of both together",
            100.0 * apart
        );
        for (cell, (mis, alone)) in images[0].iter().zip(other).enumerate() {
            assert_close(
                *alone,
                *mis,
                0.05,
                &format!("cell {cell} through glass with {name} sampling alone"),
            );
        }
    }
    // The roughest boundary in uniform light, where the three ways differ
    // most if the density of the sampled directions is not the one the
    // weights assume: a direction refracted above the surface or reflected
    // below it counted as the other kind put them 38% apart here.
    let mut edit = engine.scene().edit();
    let ball = edit.mesh(sphere(32, 64));
    let roughest = edit.material(glass(1.0));
    edit.instances(
        ball,
        roughest,
        &[Transform::translation([5000.0, 0.0, 0.0])],
    );
    edit.environment(Environment::Uniform([1.0; 3]));
    let version = edit.commit();
    let view = camera([5000.0, 0.0, 4.0], [5000.0, 0.0, 0.0], 0.6);
    let mut shown = Vec::new();
    for sampling in [Sampling::Mis, Sampling::Light, Sampling::Material] {
        let settings = Settings {
            sampling,
            ..exact()
        };
        let image = render(engine, &version, view, 48, 1024, settings).await;
        shown.push(centre_mean(&image, 0.3));
    }
    println!(
        "the roughest glass in uniform light shows {:.3} of it; alone, light sampling {:.3} and material sampling {:.3}",
        shown[0][0], shown[1][0], shown[2][0]
    );
    assert_close(
        shown[1],
        shown[0],
        0.02,
        "the roughest glass with light sampling alone",
    );
    assert_close(
        shown[2],
        shown[0],
        0.02,
        "the roughest glass with material sampling alone",
    );
}

/// The same seed repeats an image exactly, and another seed does not, with
/// either sequence. The two sequences draw different images.
pub async fn the_same_seed_repeats_the_image(engine: &Engine) {
    let (version, view) = glossy_scene(engine);
    let mut images = Vec::new();
    for sequence in [Sequence::Sobol, Sequence::Random] {
        let settings = Settings {
            max_bounces: 3,
            sequence,
            ..Settings::default()
        };
        let first = render(engine, &version, view, 32, 8, settings).await;
        let again = render(engine, &version, view, 32, 8, settings).await;
        assert_eq!(largest_difference(&first, &again), 0.0, "{sequence:?}");
        let other = Settings {
            seed: 1,
            ..settings
        };
        let different = render(engine, &version, view, 32, 8, other).await;
        assert!(
            largest_difference(&first, &different) > 0.01,
            "{sequence:?}"
        );
        images.push(first);
    }
    assert!(largest_difference(&images[0], &images[1]) > 0.01);
}

// ------------------------------------------------------------ concurrency

fn repaint(engine: &Engine, ball: opale::MaterialId, color: Vec3) -> Version {
    let mut edit = engine.scene().edit();
    edit.set_material(ball, matte(color));
    edit.commit()
}

/// A render that commits interleave with still draws the version it pinned,
/// and the next render draws the new one. One thread: the commits run in the
/// gaps where the render waits for the GPU.
pub async fn a_render_keeps_its_version_through_commits(engine: &Engine) {
    let mut edit = engine.scene().edit();
    let mesh = edit.mesh(sphere(16, 32));
    let ball = edit.material(matte([0.8, 0.2, 0.2]));
    edit.instances(mesh, ball, &[Transform::IDENTITY]);
    edit.environment(Environment::Uniform([1.0; 3]));
    let pinned = edit.commit();
    let view = camera([0.0, 0.0, 4.0], [0.0; 3], 0.6);
    let settings = Settings::default();
    // Enough samples that the render takes several batches on any adapter.
    const SAMPLES: u32 = 64;
    let alone = render(engine, &pinned, view, 48, SAMPLES, settings).await;

    let mut job = engine.render(RenderDesc {
        version: pinned.clone(),
        camera: view,
        extent: Extent::new(48, 48),
        samples: SAMPLES,
        settings,
    });
    let commits = std::cell::Cell::new(0u32);
    let rendering = async {
        while job.advance().await.expect("a batch").samples < SAMPLES {
            breathe().await;
        }
        let during = commits.get();
        (job.preview().await.expect("the image"), during)
    };
    let editing = async {
        for step in 0u8..12 {
            let shade = f32::from(step) / 12.0;
            let _ = repaint(engine, ball, [shade, 1.0 - shade, 0.5]);
            commits.set(commits.get() + 1);
            breathe().await;
        }
    };
    let ((image, during), ()) = together(rendering, editing).await;
    assert_eq!(commits.get(), 12);
    assert!(
        during >= 2,
        "only {during} commits landed while the render was running"
    );
    assert_eq!(
        largest_difference(&image, &alone),
        0.0,
        "the pinned version changed"
    );

    let latest = engine.scene().latest();
    assert_eq!(latest.id(), pinned.id() + 12);
    let after = render(engine, &latest, view, 48, SAMPLES, settings).await;
    assert!(
        largest_difference(&after, &alone) > 0.1,
        "the new version looks the same"
    );
}

/// A real-time view and a final render of one engine both gain samples while
/// the other is running.
pub async fn a_view_and_a_final_render_advance_together(engine: &Engine) {
    const SAMPLES: u32 = 64;
    let (version, view) = glossy_scene(engine);
    let extent = Extent::new(48, 48);
    let mut job = engine.render(RenderDesc {
        version,
        camera: view,
        extent,
        samples: SAMPLES,
        settings: Settings::default(),
    });
    let mut live = engine.view(view, extent);
    let finished = std::cell::Cell::new(false);
    let rendering = async {
        let mut batches = 1;
        while job.advance().await.expect("a batch").samples < SAMPLES {
            batches += 1;
            breathe().await;
        }
        finished.set(true);
        batches
    };
    let viewing = async {
        let mut during = 0;
        while !finished.get() {
            let frame = live.frame().await.expect("a frame");
            during = frame.samples;
            breathe().await;
        }
        during
    };
    let (batches, frames) = together(rendering, viewing).await;
    // The final render grows its batches while they stay short, so even a
    // fast adapter needs several, and the view gets a turn after each.
    assert!(batches >= 4, "the final render ran {batches} batches");
    assert!(
        frames + 1 >= batches,
        "the view drew {frames} frames during {batches} batches of the final render"
    );
    let image = live.image().await.expect("the view image");
    assert!(image.pixels.iter().all(|pixel| pixel[3] == 1.0));
}

/// A view that adds one sample a frame ends with exactly the image a final
/// render of as many samples draws, however the render split its batches.
pub async fn a_view_accumulates_the_image_a_final_render_draws(engine: &Engine) {
    const SAMPLES: u32 = 24;
    let (version, view) = glossy_scene(engine);
    let image = render(engine, &version, view, 32, SAMPLES, Settings::default()).await;
    let mut live = engine.view(view, Extent::new(32, 32));
    for _ in 0..SAMPLES {
        live.frame().await.expect("a frame");
    }
    let seen = live.image().await.expect("the view image");
    assert_eq!(largest_difference(&seen, &image), 0.0);
}

/// A view draws nothing while a side is zero and starts over when the size
/// comes back.
pub async fn a_view_recovers_from_a_zero_size(engine: &Engine) {
    let (_, view) = glossy_scene(engine);
    let extent = Extent::new(32, 32);
    let mut live = engine.view(view, extent);
    for _ in 0..3 {
        live.frame().await.expect("a frame");
    }
    let before = live.image().await.expect("an image");

    live.resize(Extent::new(0, 32));
    let frame = live.frame().await.expect("a frame of nothing");
    assert_eq!(frame.samples, 0);
    assert!(
        live.image()
            .await
            .expect("an empty image")
            .pixels
            .is_empty()
    );

    live.resize(extent);
    assert_eq!(live.frame().await.expect("a frame").samples, 1);
    for _ in 0..2 {
        live.frame().await.expect("a frame");
    }
    let after = live.image().await.expect("an image");
    assert_eq!(largest_difference(&before, &after), 0.0);
}

/// A view shows a commit on its next frame and starts accumulating again.
pub async fn a_view_follows_the_latest_version(engine: &Engine) {
    let mut edit = engine.scene().edit();
    let mesh = edit.mesh(sphere(16, 32));
    let ball = edit.material(matte([0.9, 0.9, 0.9]));
    edit.instances(mesh, ball, &[Transform::IDENTITY]);
    edit.environment(Environment::Uniform([1.0; 3]));
    let first = edit.commit();
    let mut live = engine.view(camera([0.0, 0.0, 4.0], [0.0; 3], 0.6), Extent::new(32, 32));
    for _ in 0..4 {
        live.frame().await.expect("a frame");
    }
    let bright = centre_mean(&live.image().await.expect("an image"), 0.3);

    let second = repaint(engine, ball, [0.1, 0.1, 0.1]);
    let frame = live.frame().await.expect("a frame");
    assert_eq!((frame.version, frame.samples), (second.id(), 1));
    assert!(second.id() > first.id());
    for _ in 0..3 {
        live.frame().await.expect("a frame");
    }
    let dark = centre_mean(&live.image().await.expect("an image"), 0.3);
    assert_close(bright, [0.9; 3], 0.05, "before the commit");
    assert_close(dark, [0.1; 3], 0.05, "after the commit");
}

/// A version is told apart by the commit it is, not by its number: a version
/// of another scene renders as itself while a view holds the engine's own
/// version of the same number.
pub async fn a_version_of_another_scene_renders_as_itself(engine: &Engine) {
    let build = |scene: &opale::Scene, color: Vec3| {
        let mut edit = scene.edit();
        let mesh = edit.mesh(sphere(16, 32));
        let paint = edit.material(matte(color));
        edit.instances(mesh, paint, &[Transform::IDENTITY]);
        edit.environment(Environment::Uniform([1.0; 3]));
        edit.commit()
    };
    let (red, blue) = ([0.8, 0.1, 0.1], [0.1, 0.1, 0.8]);
    let own = build(engine.scene(), red);
    let other = build(&opale::Scene::new(), blue);
    assert_eq!(own.id(), other.id());
    assert!(own != other);

    let view = camera([0.0, 0.0, 4.0], [0.0; 3], 0.6);
    let mut live = engine.view(view, Extent::new(32, 32));
    live.frame()
        .await
        .expect("a frame of the engine's own scene");
    let image = render(engine, &other, view, 32, 64, Settings::default()).await;
    assert_close(centre_mean(&image, 0.3), blue, 0.05, "the other scene");
    let shown = live.image().await.expect("the view image");
    assert!(
        centre_mean(&shown, 0.3)[0] > 0.5,
        "the view shows its own scene"
    );
}

/// Once the device is gone, every render and view says so with an error. It
/// neither panics nor reports samples it did not draw.
pub async fn a_lost_device_is_an_error(engine: &Engine) {
    let (version, view) = glossy_scene(engine);
    let extent = Extent::new(48, 48);
    let desc = RenderDesc {
        version,
        camera: view,
        extent,
        // More than the first batches draw, so the render is still running.
        samples: 100_000,
        settings: Settings::default(),
    };
    let mut job = engine.render(desc.clone());
    job.advance().await.expect("a batch before the loss");
    let mut live = engine.view(view, extent);
    live.frame().await.expect("a frame before the loss");

    engine.device().destroy();
    let lost = |error: Error| {
        assert!(matches!(error, Error::Device(_)), "{error:?}");
    };
    // The loss may surface one batch late, never later.
    if let Ok(progress) = job.advance().await {
        assert!(progress.samples < 100_000);
    }
    lost(job.advance().await.expect_err("a batch on a lost device"));
    lost(
        job.preview()
            .await
            .expect_err("an image from a lost device"),
    );
    lost(live.frame().await.expect_err("a frame on a lost device"));
    lost(
        engine
            .render(desc)
            .finish()
            .await
            .expect_err("a new render on a lost device"),
    );
}

/// Requests beyond the baseline limits are errors, not panics.
pub async fn requests_beyond_the_limits_are_errors(engine: &Engine) {
    let version = engine.scene().latest();
    let view = camera([0.0, 0.0, 4.0], [0.0; 3], 0.6);
    let desc = |extent, max_bounces| RenderDesc {
        version: version.clone(),
        camera: view,
        extent,
        samples: 1,
        settings: Settings {
            max_bounces,
            ..Settings::default()
        },
    };
    let too_large = engine
        .render(desc(Extent::new(4096, 4096), 4))
        .finish()
        .await;
    assert!(matches!(too_large, Err(Error::Limit(_))), "{too_large:?}");
    let too_deep = engine.render(desc(Extent::new(8, 8), 65)).finish().await;
    assert!(matches!(too_deep, Err(Error::Limit(_))), "{too_deep:?}");
    let nothing = engine.render(desc(Extent::new(0, 8), 4)).finish().await;
    assert_eq!(nothing.expect("an empty image").pixels.len(), 0);
    let black = engine.render(desc(Extent::new(8, 8), 4)).finish().await;
    assert!(
        black
            .expect("an empty scene renders")
            .pixels
            .iter()
            .all(|p| *p == [0.0, 0.0, 0.0, 1.0])
    );
}

/// The most triangles a scene holds: 48 bytes each in one 128 MiB storage
/// binding, less the two of the square that area lights share.
pub const MOST_TRIANGLES: u32 = (128 << 20) / 48 - 2;

/// A plane of exactly as many triangles as one binding holds renders, and one
/// triangle more is an error. It takes a while without optimization, so the
/// harnesses run it only when asked.
pub async fn the_largest_scene_fits_one_binding(engine: &Engine) {
    const ACROSS: u32 = 1100;
    const DOWN: u32 = 1271;
    assert_eq!(ACROSS * DOWN * 2, MOST_TRIANGLES);
    let mut positions = Vec::with_capacity(((ACROSS + 1) * (DOWN + 1)) as usize);
    for row in 0..=DOWN {
        for column in 0..=ACROSS {
            positions.push([
                column as f32 / ACROSS as f32 * 100.0 - 50.0,
                0.0,
                row as f32 / DOWN as f32 * 100.0 - 50.0,
            ]);
        }
    }
    let mut indices = Vec::with_capacity(MOST_TRIANGLES as usize * 3);
    for row in 0..DOWN {
        for column in 0..ACROSS {
            let corner = row * (ACROSS + 1) + column;
            let below = corner + ACROSS + 1;
            indices.extend([corner, below, corner + 1, corner + 1, below, below + 1]);
        }
    }
    let (albedo, light) = ([0.7, 0.4, 0.1], [0.8, 1.6, 2.4]);
    let mut edit = engine.scene().edit();
    let floor = edit.mesh(opale::Mesh::new(positions, indices).expect("a valid mesh"));
    let paint = edit.material(matte(albedo));
    edit.instances(floor, paint, &[Transform::IDENTITY]);
    edit.environment(Environment::Uniform(light));
    let version = edit.commit();
    let view = camera([0.0, 3.0, 0.0], [0.0, 0.0, 0.01], 0.4);
    let image = render(engine, &version, view, 64, 64, exact()).await;
    let expected = [0, 1, 2].map(|channel| albedo[channel] * light[channel]);
    assert_close(centre_mean(&image, 0.8), expected, 0.015, "the plane");

    let mut edit = engine.scene().edit();
    let extra = edit.mesh(quad([60.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]));
    edit.instances(extra, paint, &[Transform::IDENTITY]);
    let version = edit.commit();
    let desc = RenderDesc {
        version,
        camera: view,
        extent: Extent::new(8, 8),
        samples: 1,
        settings: Settings::default(),
    };
    let too_many = engine.render(desc).finish().await;
    assert!(matches!(too_many, Err(Error::Limit(_))), "{too_many:?}");
}

// -------------------------------------------------------- a changing scene

/// What changes before each frame of [`a_changing_scene`]. Each kind makes
/// the engine prepare what the one before it did, and one thing more.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Change {
    /// The camera moves. The view starts over; the scene stays as it is.
    Camera,
    /// A material changes. The tables of a version are made again.
    Material,
    /// A mesh of two triangles is replaced. The triangles of every mesh are
    /// laid out and uploaded again; the tree of the large mesh is kept.
    SmallMesh,
    /// The large mesh is replaced. Its tree is built again as well.
    LargeMesh,
}

impl Change {
    /// Every kind, from the least work to the most.
    pub const ALL: [Self; 4] = [
        Self::Camera,
        Self::Material,
        Self::SmallMesh,
        Self::LargeMesh,
    ];

    fn label(self) -> &'static str {
        match self {
            Self::Camera => "the camera moves",
            Self::Material => "a material changes",
            Self::SmallMesh => "a small mesh is replaced",
            Self::LargeMesh => "the large mesh is replaced",
        }
    }
}

/// A wavy square of `2 * grid * grid` triangles.
fn waves(grid: u32, phase: f32) -> opale::Mesh {
    let side = grid + 1;
    let mut positions = Vec::with_capacity((side * side) as usize);
    for row in 0..side {
        for column in 0..side {
            let x = column as f32 / grid as f32 * 16.0 - 8.0;
            let z = row as f32 / grid as f32 * 16.0 - 8.0;
            let height = 0.3 * (1.3 * x + phase).sin() * (1.1 * z + 0.5 * phase).cos();
            positions.push([x, height, z]);
        }
    }
    let mut indices = Vec::with_capacity((grid * grid * 6) as usize);
    for row in 0..grid {
        for column in 0..grid {
            let corner = row * side + column;
            let below = corner + side;
            indices.extend([corner, below, corner + 1, corner + 1, below, below + 1]);
        }
    }
    opale::Mesh::new(positions, indices).expect("a valid mesh")
}

/// The width and height of the sky image of [`a_changing_scene`].
pub const CHANGING_SKY: (u32, u32) = (1024, 512);

/// A sky that is brighter overhead, with one bright patch.
fn patchy_sky() -> Environment {
    let (width, height) = CHANGING_SKY;
    let mut pixels = Vec::with_capacity((width * height) as usize);
    for row in 0..height {
        let up = (core::f32::consts::PI * (row as f32 + 0.5) / height as f32).cos();
        for column in 0..width {
            let patch = (100..130).contains(&row) && (500..540).contains(&column);
            let light = if patch { 20.0 } else { 0.3 + 0.7 * up.max(0.0) };
            pixels.push([light; 3]);
        }
    }
    Environment::image(width, height, pixels).expect("a valid sky")
}

/// Times the frames of a view while the scene changes before every frame.
///
/// The scene is a wavy square of `2 * grid * grid` triangles and a small
/// marker, under a uniform sky or an image. For each kind of [`Change`], it
/// returns how long each of `versions` frames took in milliseconds of
/// `clock`. A frame is one sample. The time includes the commit, and not the
/// making of a mesh, which is the app's work.
pub async fn a_changing_scene(
    engine: &Engine,
    grid: u32,
    image_sky: bool,
    extent: Extent,
    versions: u32,
    clock: &dyn Fn() -> f64,
) -> Vec<(Change, Vec<f64>)> {
    let marker_at = |step: u32| {
        let height = 0.5 + 0.01 * (step % 2) as f32;
        quad([-9.0, height, -9.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0])
    };
    let eye = |step: u32| camera([0.01 * (step % 2) as f32, 6.0, 12.0], [0.0; 3], 0.6);
    let grey = |step: u32| matte([0.5, 0.4 + 0.1 * (step % 2) as f32, 0.5]);

    let mut edit = engine.scene().edit();
    let paint = edit.material(grey(0));
    let mut large = edit.mesh(waves(grid, 0.0));
    let mut surface = edit.instances(large, paint, &[Transform::IDENTITY]);
    let mut small = edit.mesh(marker_at(0));
    let mut marker = edit.instances(small, paint, &[Transform::IDENTITY]);
    edit.environment(if image_sky {
        patchy_sky()
    } else {
        Environment::Uniform([1.0; 3])
    });
    let _ = edit.commit();

    // The first frame compiles the kernels and builds everything, and a
    // device takes a few frames more to reach its pace.
    let mut view = engine.view(eye(0), extent);
    for step in 0..8 {
        view.set_camera(eye(step));
        view.frame().await.expect("a frame");
    }
    view.set_camera(eye(0));
    let mut replacements: Vec<opale::Mesh> = (1..=versions)
        .map(|step| waves(grid, 0.3 * step as f32))
        .collect();

    let mut rows = Vec::new();
    for change in Change::ALL {
        let mut frames = Vec::with_capacity(versions as usize);
        for step in 1..=versions {
            let replacement = (change == Change::LargeMesh).then(|| replacements.pop());
            let started = clock();
            let mut edit = engine.scene().edit();
            match change {
                Change::Camera => view.set_camera(eye(step)),
                Change::Material => edit.set_material(paint, grey(step)),
                Change::SmallMesh => {
                    edit.remove_instances(marker);
                    edit.remove_mesh(small);
                    small = edit.mesh(marker_at(step));
                    marker = edit.instances(small, paint, &[Transform::IDENTITY]);
                }
                Change::LargeMesh => {
                    edit.remove_instances(surface);
                    edit.remove_mesh(large);
                    large = edit.mesh(replacement.flatten().expect("one mesh for each step"));
                    surface = edit.instances(large, paint, &[Transform::IDENTITY]);
                }
            }
            if change == Change::Camera {
                drop(edit);
            } else {
                let _ = edit.commit();
            }
            let frame = view.frame().await.expect("a frame");
            frames.push(clock() - started);
            assert_eq!(frame.samples, 1, "every change starts the view over");
        }
        rows.push((change, frames));
    }
    rows
}

/// The rows of [`a_changing_scene`] as text: the median and the range of each
/// kind of change, and what each kind adds to the one before it.
pub fn changing_scene_report(rows: &[(Change, Vec<f64>)]) -> String {
    let mut text = String::new();
    let mut before: Option<f64> = None;
    for (change, frames) in rows {
        let mut sorted = frames.clone();
        sorted.sort_by(f64::total_cmp);
        let Some((&least, &most)) = sorted.first().zip(sorted.last()) else {
            continue;
        };
        let median = sorted[sorted.len() / 2];
        let added = before.map_or_else(String::new, |before| {
            format!(" | {:+.1} ms", median - before)
        });
        text += &format!(
            "  {:<26} | {median:>7.1} ({least:.1}-{most:.1}) ms{added}\n",
            change.label()
        );
        before = Some(median);
    }
    text
}

// ------------------------------------------------------- reference scenes

/// The side of the reference images in pixels.
pub const REFERENCE_SIDE: u32 = 64;
/// Samples per pixel of the committed reference images.
pub const REFERENCE_SAMPLES: u32 = 16384;
/// The seed of the committed reference images.
pub const REFERENCE_SEED: u32 = 20_261_201;
/// Samples per pixel a test renders to compare with the reference.
pub const TEST_SAMPLES: u32 = 1024;
/// The seed of the test renders, so that they share no sample with the
/// reference images.
pub const TEST_SEED: u32 = 1;
/// The largest mean FLIP error between a test render and its reference image.
pub const FLIP_TOLERANCE: f32 = 0.05;
/// The scenes with a committed reference image.
pub const REFERENCE_SCENES: [&str; 3] = ["box", "materials", "instances"];

/// A closed room with coloured walls, a ceiling light, a block and a sphere.
fn closed_box(engine: &Engine) -> (Version, Camera) {
    let mut edit = engine.scene().edit();
    let room = edit.mesh(cuboid([-1.0, 0.0, -1.0], [1.0, 2.0, 1.0]));
    let white = edit.material(matte([0.73, 0.73, 0.73]));
    edit.instances(room, white, &[Transform::IDENTITY]);
    let wall = edit.mesh(quad([0.0, 0.0, 1.0], [0.0, 0.0, -2.0], [0.0, 2.0, 0.0]));
    let red = edit.material(matte([0.63, 0.065, 0.05]));
    let green = edit.material(matte([0.14, 0.45, 0.091]));
    edit.instances(wall, red, &[Transform::translation([-0.999, 0.0, 0.0])]);
    edit.instances(wall, green, &[Transform::translation([0.999, 0.0, 0.0])]);
    let block = edit.mesh(cuboid([-0.25, 0.0, -0.25], [0.25, 1.0, 0.25]));
    let lacquer = edit.material(OpenPbr {
        base_color: [0.2, 0.3, 0.7],
        specular_roughness: 0.2,
        ..OpenPbr::default()
    });
    let turned = Transform::rotation(UP, 0.4).then(Transform::translation([-0.4, 0.0, -0.45]));
    edit.instances(block, lacquer, &[turned]);
    let ball = edit.mesh(sphere(24, 48));
    let steel = edit.material(OpenPbr {
        base_color: [0.8, 0.8, 0.85],
        base_metalness: 1.0,
        specular_roughness: 0.15,
        ..OpenPbr::default()
    });
    let placed = Transform::scaling([0.3; 3]).then(Transform::translation([0.4, 0.3, 0.05]));
    edit.instances(ball, steel, &[placed]);
    edit.light(Light::area(
        [-0.3, 1.998, -0.75],
        [0.6, 0.0, 0.0],
        [0.0, 0.0, 0.6],
        [18.0, 14.0, 9.0],
    ));
    (
        edit.commit(),
        camera([0.0, 1.0, 0.97], [0.0, 1.0, -1.0], 1.4),
    )
}

/// A sky that is brighter towards the top, with a warm patch for a sun.
fn sky() -> Environment {
    let (width, height) = (32u32, 16u32);
    let mut pixels = Vec::new();
    for row in 0..height {
        for column in 0..width {
            let up = 1.0 - (row as f32 + 0.5) / height as f32;
            let mut pixel = [0.15 + 0.3 * up, 0.18 + 0.36 * up, 0.21 + 0.54 * up];
            if (3..5).contains(&row) && (20..22).contains(&column) {
                pixel = [30.0, 26.0, 20.0];
            }
            pixels.push(pixel);
        }
    }
    Environment::image(width, height, pixels).expect("a valid sky")
}

/// Nine spheres over a floor: rows of dielectrics, mixes and metals, columns
/// of roughness, under a sky image and an area light.
fn material_grid(engine: &Engine) -> (Version, Camera) {
    let mut edit = engine.scene().edit();
    let floor = edit.mesh(quad(
        [-10.0, 0.0, 10.0],
        [20.0, 0.0, 0.0],
        [0.0, 0.0, -20.0],
    ));
    let ground = edit.material(OpenPbr {
        base_color: [0.5, 0.5, 0.5],
        specular_roughness: 0.6,
        ..OpenPbr::default()
    });
    edit.instances(floor, ground, &[Transform::IDENTITY]);
    let ball = edit.mesh(sphere(24, 48));
    let colors = [[0.8, 0.25, 0.2], [0.25, 0.6, 0.3], [0.95, 0.75, 0.35]];
    for (row, color) in colors.into_iter().enumerate() {
        for (column, roughness) in [0.05, 0.3, 0.7].into_iter().enumerate() {
            let paint = edit.material(OpenPbr {
                base_color: color,
                base_metalness: row as f32 * 0.5,
                specular_roughness: roughness,
                specular_ior: 1.5 + 0.3 * column as f32,
                ..OpenPbr::default()
            });
            let position = [(column as f32 - 1.0) * 1.1, 0.5, (row as f32 - 1.0) * 1.1];
            let placed = Transform::scaling([0.5; 3]).then(Transform::translation(position));
            edit.instances(ball, paint, &[placed]);
        }
    }
    edit.light(Light::area(
        // Above and to the left, facing down towards the spheres.
        [-3.0, 2.5, 0.75],
        [0.0, 0.0, -1.5],
        [1.0, 1.0, 0.0],
        [10.0, 9.0, 8.0],
    ));
    edit.environment(sky());
    (
        edit.commit(),
        camera([0.0, 3.2, 4.2], [0.0, 0.3, 0.0], 0.75),
    )
}

/// 144 turned blocks and 36 spheres that each come from one mesh.
fn instance_field(engine: &Engine) -> (Version, Camera) {
    let mut edit = engine.scene().edit();
    let floor = edit.mesh(quad(
        [-20.0, 0.0, 20.0],
        [40.0, 0.0, 0.0],
        [0.0, 0.0, -40.0],
    ));
    let ground = edit.material(matte([0.6, 0.6, 0.6]));
    edit.instances(floor, ground, &[Transform::IDENTITY]);
    let block = edit.mesh(cuboid([-0.5, 0.0, -0.5], [0.5, 1.0, 0.5]));
    let clay = edit.material(OpenPbr {
        base_color: [0.75, 0.45, 0.3],
        specular_roughness: 0.5,
        ..OpenPbr::default()
    });
    let mut blocks = Vec::new();
    for index in 0..144u32 {
        let (column, row) = ((index % 12) as f32, (index / 12) as f32);
        let height = 0.3 + 0.7 * ((index * 37 % 11) as f32 / 10.0);
        blocks.push(
            Transform::scaling([0.3, height, 0.3])
                .then(Transform::rotation(UP, index as f32 * 0.37))
                .then(Transform::translation([
                    (column - 5.5) * 0.6,
                    0.0,
                    (row - 5.5) * 0.6,
                ])),
        );
    }
    edit.instances(block, clay, &blocks);
    let ball = edit.mesh(sphere(16, 32));
    let chrome = edit.material(OpenPbr {
        base_color: [0.9, 0.9, 0.9],
        base_metalness: 1.0,
        specular_roughness: 0.1,
        ..OpenPbr::default()
    });
    let mut balls = Vec::new();
    for index in 0..36u32 {
        let (column, row) = ((index % 6) as f32, (index / 6) as f32);
        balls.push(Transform::scaling([0.12; 3]).then(Transform::translation([
            (column - 2.5) * 1.2,
            1.3,
            (row - 2.5) * 1.2,
        ])));
    }
    edit.instances(ball, chrome, &balls);
    edit.light(Light::area(
        [-2.0, 5.0, -2.0],
        [4.0, 0.0, 0.0],
        [0.0, 0.0, 4.0],
        [5.0, 5.0, 4.5],
    ));
    edit.environment(Environment::Uniform([0.35, 0.4, 0.5]));
    (
        edit.commit(),
        camera([4.5, 4.0, 6.0], [0.0, 0.3, 0.0], 0.75),
    )
}

/// Builds one of [`REFERENCE_SCENES`] in the scene of `engine`, which must
/// still be empty, and returns the version and the camera to render it with.
pub fn reference_scene(engine: &Engine, name: &str) -> (Version, Camera) {
    assert_eq!(
        engine.scene().latest().id(),
        0,
        "a reference scene needs an engine of its own"
    );
    match name {
        "box" => closed_box(engine),
        "materials" => material_grid(engine),
        "instances" => instance_field(engine),
        other => panic!("no reference scene is called {other}"),
    }
}

/// Renders a scene [`reference_scene`] built.
pub async fn render_reference(
    engine: &Engine,
    scene: &(Version, Camera),
    samples: u32,
    settings: Settings,
) -> Image {
    render(engine, &scene.0, scene.1, REFERENCE_SIDE, samples, settings).await
}

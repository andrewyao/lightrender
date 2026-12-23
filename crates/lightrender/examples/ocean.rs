//! A swell at golden hour, to a PNG:
//! `cargo run -p lightrender --example ocean -- out.png [seconds] [coarse]`.

use glam::{Vec2, Vec3};
use lightrender::ocean::{Detail, Hull, Ocean, Ring, Shade, Wave};
use lightrender::{Environment, ModelId, ModelInfo, Offscreen, SceneDraw, View, assets, write_png};

#[path = "../tests/fixture/mod.rs"]
mod fixture;

fn wave(degrees: f32, length: f32, amplitude: f32, gather: f32, phase: f32) -> Wave {
    let (z, x) = degrees.to_radians().sin_cos();
    Wave {
        way: Vec2::new(x, z),
        length,
        amplitude,
        gather,
        phase,
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let out = args.next().unwrap_or_else(|| "target/ocean.png".to_owned());
    let seconds: f32 = args.next().and_then(|s| s.parse().ok()).unwrap_or(12.0);
    let coarse = args.next().is_some();
    let installed = assets::install(assets::Assets {
        figures: fixture::FIGURES,
        beasts: fixture::BEASTS,
        models: &[fixture::PROPS],
        info: &fixture::MODELS,
        surfaces: None,
    })
    .expect("the fixtures install");
    let size = [1280, 720];
    let mut off = Offscreen::new(installed, size).expect("a GPU adapter");
    off.set_ocean(Some(Ocean {
        waves: vec![
            wave(200.0, 34.0, 0.30, 0.9, 0.3),
            wave(222.0, 21.0, 0.17, 1.0, 2.1),
            wave(181.0, 13.0, 0.10, 1.0, 4.4),
            wave(243.0, 8.3, 0.065, 1.0, 1.2),
            wave(168.0, 5.7, 0.045, 0.9, 5.0),
            wave(215.0, 3.9, 0.032, 0.9, 3.3),
            wave(262.0, 2.7, 0.022, 0.8, 0.7),
            wave(150.0, 1.9, 0.015, 0.8, 2.9),
        ],
        deep: [0.012, 0.045, 0.06],
        glow: [0.02, 0.12, 0.11],
        ripple: 1.0,
        foam: 0.5,
        cloud: 0.5,
        detail: if coarse { Detail::COARSE } else { Detail::FINE },
        hull: Some(Hull {
            center: Vec2::ZERO,
            yaw: 0.0,
            half: Vec2::new(0.95, 2.6),
        }),
        shade: Some(Shade {
            at: Vec3::new(-1.6, -0.6, 7.0),
            yaw: 1.2,
            length: 1.4,
        }),
        rings: vec![Ring {
            center: Vec2::new(2.5, 9.0),
            age: 1.0,
            strength: 0.8,
        }],
        seconds: f64::from(seconds),
    }));
    let eye = Vec3::new(0.0, 1.9, -0.3);
    let view = View::look(eye, eye + Vec3::new(0.0, -0.16, 1.0), off.aspect());
    let rgba = off.render(
        &view,
        &SceneDraw {
            instances: &[],
            models: &[],
            figures: &[],
            wedges: &[],
            veils: &[],
            lights: &[],
            env: Environment {
                sky: [0.36, 0.5, 0.7],
                sun: Vec3::new(0.42, 0.2, 1.0),
                sun_color: [1.35, 0.86, 0.46],
                haze: [0.78, 0.55, 0.42, 0.55],
                fog: [150.0, 5200.0],
                ..Environment::default()
            },
            seconds,
        },
    );
    write_png(out.as_ref(), size, &rgba).expect("the PNG writes");
}

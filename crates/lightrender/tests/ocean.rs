//! The sea as drawn against the sea as `Ocean::height` tells it: posts
//! stood in the waves are wet to just where it says. In a process of its
//! own, as a process installs one set of assets.

use glam::{Vec2, Vec3};
use lightrender::ocean::{Detail, Hull, Ocean, Wave};
use lightrender::{
    Environment, Instance, Material, ModelId, ModelInfo, Offscreen, SceneDraw, Shape, View, assets,
};

mod fixture;

const SIZE: [u32; 2] = [640, 480];

fn sea(detail: Detail, seconds: f64) -> Ocean {
    let wave = |x: f32, z: f32, length: f32, amplitude: f32, phase: f32| Wave {
        way: Vec2::new(x, z),
        length,
        amplitude,
        gather: 1.0,
        phase,
    };
    Ocean {
        waves: vec![
            wave(0.4, -1.0, 24.0, 0.45, 0.3),
            wave(1.0, -0.6, 11.0, 0.2, 2.0),
            wave(-0.3, -1.0, 6.0, 0.08, 4.0),
        ],
        deep: [0.01, 0.04, 0.05],
        glow: [0.02, 0.1, 0.1],
        ripple: 1.0,
        foam: 0.0,
        cloud: 0.4,
        detail,
        hull: None,
        shade: None,
        rings: Vec::new(),
        seconds,
    }
}

fn drawn(off: &mut Offscreen, view: &View, instances: &[Instance]) -> Vec<u8> {
    off.render(
        view,
        &SceneDraw {
            instances,
            models: &[],
            figures: &[],
            wedges: &[],
            veils: &[],
            lights: &[],
            env: Environment {
                fog: [500.0, 5000.0],
                ..Environment::default()
            },
            seconds: 0.0,
        },
    )
}

fn at(rgba: &[u8], [x, y]: [usize; 2]) -> [i32; 3] {
    let i = (y * SIZE[0] as usize + x) * 4;
    [rgba[i], rgba[i + 1], rgba[i + 2]].map(i32::from)
}

#[test]
fn the_sea_is_drawn_where_it_says_it_is_and_kept_out_of_a_hull() {
    let installed = assets::install(assets::Assets {
        figures: fixture::FIGURES,
        beasts: fixture::BEASTS,
        models: &[fixture::PROPS],
        info: &fixture::MODELS,
        surfaces: None,
    })
    .unwrap();
    let mut off = Offscreen::new(installed, SIZE).unwrap();
    off.set_bloom(false);
    let eye = Vec3::new(0.0, 3.0, 0.0);
    let view = View::look(eye, Vec3::new(0.0, 0.5, 10.0), off.aspect());
    for detail in [Detail::FINE, Detail::COARSE] {
        for seconds in [0.0, 1.7, 3600.4] {
            for x in [-3.0, 0.0, 2.5] {
                let foot = Vec2::new(x, 10.0);
                let o = sea(detail, seconds);
                let height = o.height(foot);
                off.set_ocean(Some(o));
                let post = Instance::new(
                    Shape::Box,
                    Vec3::new(foot.x, 0.0, foot.y),
                    Vec3::new(0.12, 6.0, 0.02),
                    0.0,
                    [1.0, 0.0, 0.0],
                )
                .with_material(Material::Glow);
                let rgba = drawn(&mut off, &view, &[post]);
                let [px, py] = view
                    .project(Vec3::new(foot.x, height, foot.y), SIZE)
                    .unwrap();
                let red = |y: usize| {
                    let [r, g, b] = at(&rgba, [px as usize, y]);
                    r > 150 && r > g + 60 && r > b + 60
                };
                let wet = (0..SIZE[1] as usize).rev().find(|&y| red(y)).unwrap();
                // A metre there is some 55 pixels.
                assert!(
                    (wet as f32 - py).abs() <= 4.0,
                    "{detail:?} {seconds} s, x {x}: wet to row {wet}, said {py}"
                );
            }
        }
    }

    // The same spot, wet and then inside a hull: nothing but what is there.
    let floor = Instance::new(
        Shape::Box,
        Vec3::new(0.0, -1.0, 6.0),
        Vec3::new(8.0, 0.1, 8.0),
        0.0,
        [1.0, 0.0, 0.0],
    )
    .with_material(Material::Glow);
    let [px, py] = view
        .project(Vec3::new(0.0, -0.95, 6.0), SIZE)
        .unwrap()
        .map(|p| p as usize);
    let mut o = sea(Detail::FINE, 0.0);
    off.set_ocean(Some(o.clone()));
    let [r, ..] = at(&drawn(&mut off, &view, &[floor]), [px, py]);
    assert!(r < 180, "the sea covers it: {r}");
    o.hull = Some(Hull {
        center: Vec2::new(0.0, 6.0),
        yaw: 0.6,
        half: Vec2::new(2.0, 3.0),
    });
    off.set_ocean(Some(o));
    let [r, g, _] = at(&drawn(&mut off, &view, &[floor]), [px, py]);
    assert!(r > 180 && g < 100, "the hull is dry: {r} {g}");

    off.set_ocean(None);
    let [r, g, b] = at(&drawn(&mut off, &view, &[]), [px, py]);
    assert!(g > r && g > b, "the ground is back: {r} {g} {b}");
}

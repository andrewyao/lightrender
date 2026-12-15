//! A game's own surfaces, drawn. In a process of its own: a process
//! installs one set of assets, and these carry the fixture's surfaces.

use std::f32::consts::PI;

use glam::Vec3;
use lightrender::{
    Environment, Instance, Material, ModelId, ModelInfo, Offscreen, OrbitCamera, SceneDraw, Shape,
    View, assets,
};

mod fixture;

const SIZE: [u32; 2] = [160, 120];
const BRICK_RED: [f32; 3] = [0.6, 0.3, 0.2];

fn pixel(rgba: &[u8], view: &View, p: Vec3) -> [i32; 3] {
    let [x, y] = view.project(p, SIZE).expect("in front of the eye");
    let i = (y as usize * SIZE[0] as usize + x as usize) * 4;
    [rgba[i], rgba[i + 1], rgba[i + 2]].map(i32::from)
}

#[test]
fn an_instance_with_a_surface_draws_as_the_game_s_surface_says() {
    let installed = assets::install(assets::Assets {
        figures: fixture::FIGURES,
        beasts: fixture::BEASTS,
        models: &[fixture::PROPS],
        info: &fixture::MODELS,
        surfaces: Some(fixture::SURFACES),
    })
    .unwrap();
    let mut off = Offscreen::new(installed, SIZE).unwrap();
    off.set_bloom(false);
    let mut cam = OrbitCamera::new(Vec3::new(0.0, 1.5, 0.0));
    cam.yaw = PI;
    cam.pitch = 0.0;
    cam.distance = 15.0;
    let view = cam.view(off.aspect());
    let block = |x: f32, height: f32, material: Material, surface: Option<u8>| Instance {
        surface,
        ..Instance::new(
            Shape::Box,
            Vec3::new(x, height / 2.0, 0.0),
            Vec3::new(1.5, height, 1.0),
            0.0,
            BRICK_RED,
        )
        .with_material(material)
    };
    let rgba = off.render(
        &view,
        &SceneDraw {
            instances: &[
                block(-2.5, 1.5, Material::Plain, None),
                block(0.0, 1.5, Material::Plain, Some(0)),
                block(2.5, 3.0, Material::Brick, Some(1)),
                block(-5.0, 1.5, Material::Metal, Some(2)),
                block(5.0, 1.5, Material::Plaster, Some(2)),
            ],
            models: &[],
            figures: &[],
            wedges: &[],
            veils: &[],
            lights: &[],
            env: Environment::default(),
            seconds: 0.0,
        },
    );
    if let Some(dir) = std::env::var_os("LIGHTRENDER_DUMP") {
        let path = std::path::Path::new(&dir).join("custom.png");
        lightrender::write_png(&path, SIZE, &rgba).unwrap();
    }
    // Each block's face toward the eye.
    let face = |x: f32, y: f32| pixel(&rgba, &view, Vec3::new(x, y, 0.5));

    let [r, g, b] = face(0.0, 0.75);
    assert!(
        r > 200 && b > 200 && g < 100,
        "slot 0 glows magenta: {:?}",
        [r, g, b]
    );
    let [r, g, b] = face(-2.5, 0.75);
    assert!(
        r > g && g >= b && b < 200,
        "a plain block keeps its colour: {:?}",
        [r, g, b]
    );
    // Slot 1 lights what lies more than a quarter of its height over its
    // centre: its size reaches the surface, in metres.
    let [r, g, _] = face(2.5, 1.5 + 0.4 * 3.0);
    assert!(g > r + 60, "lit green high up: {:?}", [r, g]);
    let [r, g, _] = face(2.5, 1.5 + 0.1 * 3.0);
    assert!(r > g, "unlit just over its centre: {:?}", [r, g]);
    // Slot 2 sees the instance's material.
    let [r, _, b] = face(-5.0, 0.75);
    assert!(b > r + 100, "metal under slot 2 glows blue: {:?}", [r, b]);
    let [r, _, b] = face(5.0, 0.75);
    assert!(
        b < 100 && r < 100,
        "plaster under slot 2 stays dark: {:?}",
        [r, b]
    );
}

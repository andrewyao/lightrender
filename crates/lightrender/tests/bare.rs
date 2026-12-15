//! A game that places no models installs none, and still draws. In a
//! process of its own: a process installs one set of assets.

use glam::Vec3;
use lightrender::figure::{Character, Figure, Outfit, Paint, Pose};
use lightrender::{
    Environment, Instance, ModelId, ModelInfo, Offscreen, OrbitCamera, Placed, SceneDraw, Shape,
    assets,
};

mod fixture;

#[test]
fn a_game_without_models_draws_its_shapes_and_figures() {
    let installed = assets::install(assets::Assets {
        figures: fixture::FIGURES,
        beasts: fixture::BEASTS,
        models: &[],
        info: &[],
        surfaces: None,
    })
    .unwrap();
    assert_eq!(ModelId(0).height(), 0.0, "there is no model 0");
    let mut off = Offscreen::new(installed, [160, 120]).unwrap();
    let view = OrbitCamera::new(Vec3::new(0.0, 0.5, 0.0)).view(off.aspect());
    let figure = Figure {
        character: Character::Woman,
        outfit: Outfit::Bare,
        feet: Vec3::ZERO,
        yaw: 0.0,
        paint: Paint::default(),
        pose: Pose::default(),
        scale: 1.0,
    };
    let crate_box = Instance::new(
        Shape::Box,
        Vec3::new(1.0, 0.25, 0.0),
        Vec3::splat(0.5),
        0.0,
        [0.8, 0.5, 0.2],
    );
    let mut draw = |instances: &[Instance], figures: &[Figure], models: &[Placed]| {
        let rgba = off.render(
            &view,
            &SceneDraw {
                instances,
                models,
                figures,
                wedges: &[],
                veils: &[],
                lights: &[],
                env: Environment::default(),
                seconds: 0.0,
            },
        );
        (rgba, off.triangles())
    };
    let (empty, none) = draw(&[], &[], &[]);
    let (full, some) = draw(&[crate_box], &[figure], &[]);
    assert!(some > none + 1000, "{some} triangles");
    assert_ne!(full, empty);
    // A model the game never installed is left out, not a panic.
    let stray = Placed::new(ModelId(3), Vec3::ZERO, 0.0, Vec3::ONE);
    assert_eq!(draw(&[], &[], &[stray]).0, empty);
}

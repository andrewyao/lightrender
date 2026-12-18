//! A game installs only the bodies it draws: the man without the woman,
//! and no animals. In a process of its own: a process installs one set of
//! assets.

use glam::Vec3;
use lightrender::figure::{self, Character, Figure, Outfit, Paint, Pose};
use lightrender::{Environment, ModelId, ModelInfo, Offscreen, OrbitCamera, SceneDraw, assets};

mod fixture;

#[test]
fn a_game_with_only_the_man_and_no_animals_draws_him_and_nothing_else() {
    let installed = assets::install(assets::Assets {
        figures: fixture::FIGURES_MAN,
        beasts: b"LSBS\0",
        models: &[],
        info: &[],
        surfaces: None,
    })
    .unwrap();
    assert!(figure::loaded(Character::Man));
    for c in [Character::Woman, Character::Deer, Character::Wolf] {
        assert!(!figure::loaded(c), "{c:?} is not installed");
    }
    let mut off = Offscreen::new(installed, [160, 120]).unwrap();
    let mut cam = OrbitCamera::new(Vec3::new(0.0, 0.9, 0.0));
    cam.yaw = std::f32::consts::PI;
    cam.pitch = 0.3;
    cam.distance = 4.0;
    let view = cam.view(off.aspect());
    let mut draw = |character| {
        let figure = Figure {
            character,
            outfit: Outfit::Bare,
            feet: Vec3::ZERO,
            yaw: 0.0,
            paint: Paint::default(),
            pose: Pose::default(),
            scale: 1.0,
        };
        let rgba = off.render(
            &view,
            &SceneDraw {
                instances: &[],
                models: &[],
                figures: &[figure],
                wedges: &[],
                veils: &[],
                lights: &[],
                env: Environment::default(),
                seconds: 0.0,
            },
        );
        (rgba, off.triangles())
    };
    let (empty, none) = draw(Character::Woman);
    assert_eq!(draw(Character::Deer).1, none, "no deer to draw");
    let (man, some) = draw(Character::Man);
    assert!(some > none + 1000, "the man is {some} triangles");
    let covered = man
        .chunks(4)
        .zip(empty.chunks(4))
        .filter(|(a, b)| a.iter().zip(*b).any(|(x, y)| x.abs_diff(*y) > 8))
        .count();
    assert!(covered > 80, "the man covers {covered} pixels");
}

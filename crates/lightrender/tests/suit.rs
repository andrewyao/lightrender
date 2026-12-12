//! A person from before version 4 dyed as one suit, as lightandexplore and
//! lightandseek draw their people. In a process of its own: a process
//! installs one set of people.

use std::f32::consts::PI;

use glam::Vec3;
use lightrender::figure::{Character, Figure, Outfit, Paint, Pose};
use lightrender::{
    Environment, ModelId, ModelInfo, Offscreen, OrbitCamera, SceneDraw, View, assets,
};

mod fixture;

const SIZE: [u32; 2] = [160, 120];
const BLUE: [f32; 3] = [0.2, 0.35, 0.95];

fn pixel(rgba: &[u8], view: &View, p: Vec3) -> [u8; 3] {
    let [x, y] = view.project(p, SIZE).expect("in view");
    let i = ((y as u32 * SIZE[0] + x as u32) * 4) as usize;
    [rgba[i], rgba[i + 1], rgba[i + 2]]
}

#[test]
fn a_figure_wears_its_suit_keeps_its_skin_and_shades_the_ground_behind_it() {
    let mut off = Offscreen::new(fixture::install_with(fixture::FIGURES_V1), SIZE).unwrap();
    let mut cam = OrbitCamera::new(Vec3::new(0.0, 0.5, 0.0));
    cam.yaw = PI;
    cam.pitch = 0.3;
    cam.distance = 1.6;
    let view = cam.view(off.aspect());
    let figure = Figure {
        character: Character::Man,
        outfit: Outfit::Bare,
        feet: Vec3::ZERO,
        yaw: 0.0,
        paint: Paint::suit(BLUE),
        pose: Pose::default(),
        scale: 1.0,
    };
    let draw = |off: &mut Offscreen, figures: &[Figure]| {
        off.render(
            &view,
            &SceneDraw {
                instances: &[],
                models: &[],
                figures,
                wedges: &[],
                veils: &[],
                lights: &[],
                env: Environment::default(),
                seconds: 0.0,
            },
        )
    };
    let with = draw(&mut off, &[figure]);
    let without = draw(&mut off, &[]);
    let [r, g, b] = pixel(&with, &view, Vec3::new(0.0, 0.5, 0.0));
    assert!(
        b > 100 && b > r + 40 && b > g + 30,
        "blue shorts: {:?}",
        [r, g, b]
    );
    let [r, g, b] = pixel(&with, &view, Vec3::new(0.0, 0.72, 0.0));
    assert!(r > b + 30 && r > g, "a bare chest: {:?}", [r, g, b]);
    // The default sun is (0.45, 1, 0.3): the body's shadow falls toward -x, -z.
    let shaded = Vec3::new(-0.27, 0.0, -0.18);
    let sum = |c: [u8; 3]| c.iter().map(|&v| u32::from(v)).sum::<u32>();
    let (dark, bare) = (pixel(&with, &view, shaded), pixel(&without, &view, shaded));
    assert!(
        sum(dark) * 10 < sum(bare) * 9,
        "shadowed: {dark:?} vs {bare:?}"
    );
}

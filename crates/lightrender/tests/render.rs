//! Headless renders, read back pixel by pixel.

use std::f32::consts::{FRAC_PI_6, PI};

use glam::Vec3;
use lightrender::{
    Environment, Grade, Instance, Material, ModelId, ModelInfo, Offscreen, OrbitCamera, Placed,
    SceneDraw, Shape, Terrain, Veil, View, Wedge, assets,
};

mod fixture;

const SIZE: [u32; 2] = [160, 120];
const BLUE: [f32; 3] = [0.2, 0.35, 0.95];
const RED: [f32; 3] = [0.95, 0.1, 0.1];

fn render(off: &mut Offscreen, view: &View, instances: &[Instance], wedges: &[Wedge]) -> Vec<u8> {
    off.render(
        view,
        &SceneDraw {
            instances,
            models: &[],
            figures: &[],
            wedges,
            veils: &[],
            lights: &[],
            env: Environment::default(),
            seconds: 0.0,
        },
    )
}

fn pixel(rgba: &[u8], view: &View, p: Vec3) -> [u8; 3] {
    let [x, y] = view.project(p, SIZE).expect("in front of the eye");
    let i = (y as usize * SIZE[0] as usize + x as usize) * 4;
    [rgba[i], rgba[i + 1], rgba[i + 2]]
}

#[test]
fn a_wedge_tints_the_ground_it_opens_toward_and_nothing_behind() {
    let mut off = Offscreen::new(fixture::install(), SIZE).unwrap();
    let mut cam = OrbitCamera::new(Vec3::ZERO);
    cam.pitch = 1.2;
    cam.distance = 8.0;
    let view = cam.view(off.aspect());
    let wedge = Wedge {
        center: Vec3::ZERO,
        yaw: 0.0,
        half_angle: FRAC_PI_6,
        radius: 2.0,
        color: [1.0, 0.0, 0.0, 0.6],
    };
    let ahead = Vec3::new(0.0, 0.0, 1.5);
    let behind = Vec3::new(0.0, 0.0, -1.5);
    let beside = Vec3::new(1.5, 0.0, 0.0);

    let with = render(&mut off, &view, &[], &[wedge]);
    let without = render(&mut off, &view, &[], &[]);

    let [r, g, _] = pixel(&with, &view, ahead);
    assert!(r > g, "red over the grass ahead: {:?}", [r, g]);
    let [r0, g0, _] = pixel(&without, &view, ahead);
    assert!(g0 > r0, "bare grass is green: {:?}", [r0, g0]);
    for p in [behind, beside] {
        assert_eq!(pixel(&with, &view, p), pixel(&without, &view, p), "{p}");
    }
}

#[test]
fn a_veil_tints_what_lies_behind_it_from_either_side_without_hiding_it() {
    let mut off = Offscreen::new(fixture::install(), SIZE).unwrap();
    let veil = Veil {
        corners: [
            Vec3::new(-2.0, -1.0, 0.0),
            Vec3::new(2.0, -1.0, 0.0),
            Vec3::new(0.0, 3.0, 0.0),
        ],
        color: [1.0, 0.0, 0.0, 0.5],
    };
    for side in [1.0f32, -1.0] {
        let eye = Vec3::new(0.0, 3.0, -6.0 * side);
        let view = View::look(eye, Vec3::new(0.0, 0.0, 2.0 * side), off.aspect());
        fn draw(veils: &[Veil]) -> SceneDraw<'_> {
            SceneDraw {
                instances: &[],
                models: &[],
                figures: &[],
                wedges: &[],
                veils,
                lights: &[],
                env: Environment::default(),
                seconds: 0.0,
            }
        }
        let with = off.render(&view, &draw(&[veil]));
        let without = off.render(&view, &draw(&[]));
        let ground = Vec3::new(0.0, 0.0, 2.0 * side);
        let [r, g, _] = pixel(&with, &view, ground);
        let [r0, g0, _] = pixel(&without, &view, ground);
        assert!(
            r > r0 && g > 0 && g < g0 + 1,
            "grass tinted red, still showing: {:?} from {:?}",
            [r, g],
            [r0, g0]
        );
        let aside = Vec3::new(4.0, 0.0, 2.0 * side);
        assert_eq!(pixel(&with, &view, aside), pixel(&without, &view, aside));
    }
}

#[test]
fn a_tall_box_shades_the_ground_away_from_the_sun_and_only_there() {
    let mut off = Offscreen::new(fixture::install(), SIZE).unwrap();
    // Bloom spreads the tower's light a little way: not a shadow.
    off.set_bloom(false);
    let mut cam = OrbitCamera::new(Vec3::ZERO);
    cam.pitch = 1.2;
    cam.distance = 9.0;
    let view = cam.view(off.aspect());
    let tower = Instance::new(
        Shape::Box,
        Vec3::new(0.0, 1.5, 0.0),
        Vec3::new(1.0, 3.0, 1.0),
        0.0,
        RED,
    );
    // The default sun is (0.45, 1, 0.3): the tower's shadow falls toward
    // -x, -z, reaching (-1.35, 0, -0.9) from its top.
    let shaded = Vec3::new(-0.9, 0.0, -0.6);
    let sunlit = Vec3::new(1.5, 0.0, -0.5);

    let with = render(&mut off, &view, &[tower], &[]);
    let without = render(&mut off, &view, &[], &[]);

    let dark = pixel(&with, &view, shaded);
    let bare = pixel(&without, &view, shaded);
    let sum = |c: [u8; 3]| c.iter().map(|&v| u32::from(v)).sum::<u32>();
    assert!(
        sum(dark) * 10 < sum(bare) * 8,
        "the shadow darkens the ground: {dark:?} vs {bare:?}"
    );
    assert_eq!(pixel(&with, &view, sunlit), pixel(&without, &view, sunlit));
}

#[test]
fn a_brick_wall_varies_across_its_face_where_a_plain_one_does_not() {
    let mut off = Offscreen::new(fixture::install(), SIZE).unwrap();
    let mut cam = OrbitCamera::new(Vec3::new(0.0, 1.0, 0.0));
    cam.yaw = PI;
    cam.pitch = 0.0;
    // Near enough that a mortar joint spans about a pixel.
    cam.distance = 1.2;
    let view = cam.view(off.aspect());
    let wall = Instance::new(
        Shape::Box,
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(3.0, 2.0, 0.2),
        0.0,
        [0.6, 0.3, 0.2],
    );
    // A band across the middle of the face the camera sees.
    let spread = |rgba: &[u8]| {
        let lum: Vec<f32> = (0..40)
            .map(|i| {
                let p = Vec3::new(-0.6 + 0.03 * i as f32, 0.8 + 0.01 * i as f32, 0.1);
                let [r, g, b] = pixel(rgba, &view, p);
                f32::from(r) + f32::from(g) + f32::from(b)
            })
            .collect();
        let mean = lum.iter().sum::<f32>() / lum.len() as f32;
        lum.iter().map(|l| (l - mean).abs()).sum::<f32>() / lum.len() as f32
    };

    let plain = spread(&render(&mut off, &view, &[wall], &[]));
    let brick = spread(&render(
        &mut off,
        &view,
        &[wall.with_material(Material::Brick)],
        &[],
    ));
    assert!(plain < 2.0, "a plain face is flat: {plain}");
    assert!(brick > 10.0, "bricks and mortar vary: {brick}");
}

#[test]
fn a_world_drawn_at_toy_scale_shows_its_bricks_when_told_its_scale() {
    let mut off = Offscreen::new(fixture::install(), SIZE).unwrap();
    let mut cam = OrbitCamera::new(Vec3::new(0.0, 10.0, 0.0));
    cam.yaw = PI;
    cam.pitch = 0.0;
    cam.distance = 12.0;
    let view = cam.view(off.aspect());
    let wall = Instance::new(
        Shape::Box,
        Vec3::new(0.0, 10.0, 0.0),
        Vec3::new(30.0, 20.0, 2.0),
        0.0,
        [0.6, 0.3, 0.2],
    )
    .with_material(Material::Brick);
    let mut spread = |metres_per_unit: f32| {
        let rgba = off.render(
            &view,
            &SceneDraw {
                instances: &[wall],
                models: &[],
                figures: &[],
                wedges: &[],
                veils: &[],
                lights: &[],
                env: Environment {
                    metres_per_unit,
                    ..Environment::default()
                },
                seconds: 0.0,
            },
        );
        let lum: Vec<f32> = (0..40)
            .map(|i| {
                let p = Vec3::new(-6.0 + 0.3 * i as f32, 8.0 + 0.1 * i as f32, 1.0);
                let [r, g, b] = pixel(&rgba, &view, p);
                f32::from(r) + f32::from(g) + f32::from(b)
            })
            .collect();
        let mean = lum.iter().sum::<f32>() / lum.len() as f32;
        lum.iter().map(|l| (l - mean).abs()).sum::<f32>() / lum.len() as f32
    };
    let as_metres = spread(1.0);
    let as_toy = spread(0.1);
    assert!(
        as_metres < 8.0,
        "bricks a pixel across fade out: {as_metres}"
    );
    assert!(as_toy > 15.0, "bricks at toy scale show: {as_toy}");
}

#[test]
fn a_figure_wears_its_paint_shows_skin_below_its_shorts_and_shades_the_ground_behind_it() {
    use lightrender::figure::{Character, Cut, Figure, Outfit, Paint, Pose};
    let mut off = Offscreen::new(fixture::install(), SIZE).unwrap();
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
        paint: Paint {
            top: BLUE,
            bottom: [0.9, 0.1, 0.1],
            cut: Cut {
                leg: 0.5,
                ..Cut::default()
            },
            ..Paint::default()
        },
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
    let [r, g, b] = pixel(&with, &view, Vec3::new(0.0, 0.66, 0.05));
    assert!(b > r + 30 && b > g + 20, "a blue top: {:?}", [r, g, b]);
    let [r, g, b] = pixel(&with, &view, Vec3::new(0.06, 0.45, 0.05));
    assert!(r > g + 40 && r > b + 40, "red shorts: {:?}", [r, g, b]);
    // The idle stance spreads the legs, so look along the shins' height
    // wherever the figure changes the frame (its shadow too) for lit skin.
    let shins: Vec<[u8; 3]> = (-20..20)
        .map(|i| Vec3::new(i as f32 * 0.01, 0.2, 0.0))
        .map(|p| (pixel(&with, &view, p), pixel(&without, &view, p)))
        .filter(|(w, o)| {
            w.iter()
                .zip(o)
                .map(|(&a, &b)| a.abs_diff(b) as u32)
                .sum::<u32>()
                > 40
        })
        .map(|(w, _)| w)
        .collect();
    assert!(
        shins.iter().any(|&[r, g, b]| r > 150
            && u32::from(g) * 4 > u32::from(r) * 3
            && u32::from(b) * 2 > u32::from(r)),
        "bare shins: {shins:?}"
    );
    // The default sun is (0.45, 1, 0.3): the body's shadow falls toward -x, -z.
    let shaded = Vec3::new(-0.27, 0.0, -0.18);
    let sum = |c: [u8; 3]| c.iter().map(|&v| u32::from(v)).sum::<u32>();
    let (dark, bare) = (pixel(&with, &view, shaded), pixel(&without, &view, shaded));
    assert!(
        sum(dark) * 10 < sum(bare) * 9,
        "shadowed: {dark:?} vs {bare:?}"
    );
}

#[test]
fn what_lies_wholly_past_the_fog_is_left_out_and_what_reaches_in_is_drawn() {
    let mut off = Offscreen::new(fixture::install(), SIZE).unwrap();
    let view = View::look(
        Vec3::new(0.0, 2.0, 0.0),
        Vec3::new(0.0, 12.0, 100.0),
        off.aspect(),
    );
    let end = Environment::default().fog_end();
    let empty = render(&mut off, &view, &[], &[]);
    let tower = |center: Vec3, size: Vec3| Instance::new(Shape::Box, center, size, 0.0, RED);
    // Wholly past the fog's end, so nothing of it is drawn.
    let past = tower(
        Vec3::new(0.0, 20.0, end + 40.0),
        Vec3::new(10.0, 40.0, 10.0),
    );
    assert!(
        render(&mut off, &view, &[past], &[]) == empty,
        "drawn past the fog"
    );
    // Centred past the end, but its near face is inside the fog.
    let near_face = Vec3::new(0.0, 10.0, end - 15.0);
    let deep = tower(
        Vec3::new(0.0, 20.0, end + 40.0),
        Vec3::new(10.0, 40.0, 110.0),
    );
    let drawn = render(&mut off, &view, &[deep], &[]);
    assert_ne!(
        pixel(&drawn, &view, near_face),
        pixel(&empty, &view, near_face)
    );
}

/// The scene pass leaves out a figure wholly behind the eye, as it does
/// shapes and models.
#[test]
fn a_figure_behind_the_eye_is_not_drawn() {
    use lightrender::figure::{Character, Figure, Outfit, Paint, Pose};
    let mut off = Offscreen::new(fixture::install(), SIZE).unwrap();
    let view = View::look(
        Vec3::new(0.0, 1.6, 0.0),
        Vec3::new(0.0, 1.0, -10.0),
        off.aspect(),
    );
    let man = |z: f32| Figure {
        character: Character::Man,
        outfit: Outfit::Bare,
        feet: Vec3::new(0.0, 0.0, z),
        yaw: 0.0,
        paint: Paint::default(),
        pose: Pose::default(),
        scale: 1.0,
    };
    let mut drawn = |figures: &[Figure]| {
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
        );
        off.triangles()
    };
    let none = drawn(&[]);
    assert!(drawn(&[man(-6.0)]) > none + 1000, "a man ahead is drawn");
    assert_eq!(drawn(&[man(8.0)]), none, "a man behind is not");
}

#[test]
fn figures_wholly_past_the_fog_are_left_out() {
    use lightrender::figure::{Character, FIGURE_REACH, Figure, Outfit, Paint, Pose};
    let mut off = Offscreen::new(fixture::install(), SIZE).unwrap();
    let eye = Vec3::new(0.0, 2.0, 0.0);
    let view = View::look(eye, Vec3::new(0.0, 22.0, 100.0), off.aspect());
    let end = Environment::default().fog_end();
    // A crowd high above the eye, where a figure's fogged face differs from
    // the sky behind it, its feet `far` from the eye.
    let crowd = |far: f32| -> Vec<Figure> {
        (0..40)
            .map(|i| {
                let up = Vec3::new((i % 8) as f32 * 0.4 - 1.4, (i / 8) as f32 * 0.4 + 0.4, 1.0);
                Figure {
                    character: Character::Man,
                    outfit: Outfit::Bare,
                    feet: eye + up.normalize() * far,
                    yaw: 0.0,
                    paint: Paint {
                        top: BLUE,
                        ..Paint::default()
                    },
                    pose: Pose::default(),
                    scale: 1.0,
                }
            })
            .collect()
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
    let empty = draw(&mut off, &[]);
    assert!(
        draw(&mut off, &crowd(end + FIGURE_REACH - 0.5)) != empty,
        "a crowd reaching into the fog shows"
    );
    assert!(
        draw(&mut off, &crowd(end + FIGURE_REACH + 0.5)) == empty,
        "a crowd past the fog is left out"
    );
}

#[test]
fn a_face_deep_in_the_fog_is_the_sky_behind_it_so_leaving_it_out_shows_no_pop() {
    let mut off = Offscreen::new(fixture::install(), SIZE).unwrap();
    let view = View::look(
        Vec3::new(0.0, 2.0, 0.0),
        Vec3::new(0.0, 12.0, 100.0),
        off.aspect(),
    );
    let end = Environment::default().fog_end();
    let empty = render(&mut off, &view, &[], &[]);
    // Its foot is inside the fog, so it is drawn; high on its face, the fog
    // is total and the sky behind is well above the horizon.
    let tower = Instance::new(
        Shape::Box,
        Vec3::new(0.0, 30.0, end + 4.0),
        Vec3::new(10.0, 60.0, 10.0),
        0.0,
        RED,
    );
    let drawn = render(&mut off, &view, &[tower], &[]);
    let high = Vec3::new(0.0, 50.0, end - 1.0);
    let [a, b] = [pixel(&drawn, &view, high), pixel(&empty, &view, high)];
    let off_by = a
        .iter()
        .zip(b)
        .map(|(x, y)| x.abs_diff(y))
        .max()
        .unwrap_or(0);
    assert!(off_by <= 3, "fogged face {a:?} vs sky {b:?}");
}

#[test]
fn a_tower_past_the_fog_still_throws_its_shadow_back_into_view() {
    let mut off = Offscreen::new(fixture::install(), SIZE).unwrap();
    let view = View::look(
        Vec3::new(0.0, 8.0, 0.0),
        Vec3::new(0.0, 0.0, 60.0),
        off.aspect(),
    );
    // A low sun beyond the tower: its shadow stretches twice its height
    // back toward the eye.
    let env = Environment {
        sun: Vec3::new(0.0, 1.0, 2.0),
        ..Environment::default()
    };
    let end = env.fog_end();
    let tower = Instance::new(
        Shape::Box,
        Vec3::new(0.0, 20.0, end + 42.0),
        Vec3::new(6.0, 40.0, 6.0),
        0.0,
        RED,
    );
    let draw = |off: &mut Offscreen, instances: &[Instance]| {
        off.render(
            &view,
            &SceneDraw {
                instances,
                models: &[],
                figures: &[],
                wedges: &[],
                veils: &[],
                lights: &[],
                env,
                seconds: 0.0,
            },
        )
    };
    let empty = draw(&mut off, &[]);
    let drawn = draw(&mut off, &[tower]);
    let ground = Vec3::new(0.0, 0.0, 60.0);
    let [lit, shaded] = [pixel(&empty, &view, ground), pixel(&drawn, &view, ground)];
    assert!(
        shaded.iter().zip(lit).all(|(s, l)| s < &l),
        "its shadow on the ground: {shaded:?} vs {lit:?}"
    );
}

#[test]
fn the_hdr_target_and_the_direct_fallback_draw_the_same_scene() {
    let mut hdr = Offscreen::new(fixture::install(), SIZE).unwrap();
    // The fallback has none.
    hdr.set_bloom(false);
    let mut direct = Offscreen::with_hdr(fixture::install(), SIZE, false).unwrap();
    let mut cam = OrbitCamera::new(Vec3::ZERO);
    cam.pitch = 0.6;
    cam.distance = 9.0;
    let view = cam.view(hdr.aspect());
    let tower = Instance::new(
        Shape::Box,
        Vec3::new(0.0, 1.5, 0.0),
        Vec3::new(1.0, 3.0, 1.0),
        0.0,
        BLUE,
    );
    let wedge = Wedge {
        center: Vec3::new(0.0, 0.0, 1.0),
        yaw: 0.0,
        half_angle: FRAC_PI_6,
        radius: 2.5,
        color: [1.0, 0.0, 0.0, 0.6],
    };
    let a = render(&mut hdr, &view, &[tower], &[wedge]);
    let b = render(&mut direct, &view, &[tower], &[wedge]);

    let diffs: Vec<u32> = a
        .iter()
        .zip(&b)
        .map(|(&x, &y)| u32::from(x.abs_diff(y)))
        .collect();
    let mean = diffs.iter().sum::<u32>() as f32 / diffs.len() as f32;
    let worst = diffs.iter().max().copied().unwrap_or(0);
    // Only the post pass's dither tells them apart: a level either way.
    assert!(mean < 0.5, "mean difference {mean}");
    assert!(worst <= 2, "worst difference {worst}");
    let ahead = Vec3::new(0.0, 0.0, 2.5);
    let [r, g, _] = pixel(&a, &view, ahead);
    assert!(r > g, "the wedge still shows red: {:?}", [r, g]);
}

#[test]
fn bloom_spreads_a_glow_onto_what_is_around_it_and_not_far() {
    let mut off = Offscreen::new(fixture::install(), SIZE).unwrap();
    let mut cam = OrbitCamera::new(Vec3::ZERO);
    cam.pitch = 1.2;
    cam.distance = 9.0;
    let view = cam.view(off.aspect());
    let lamp = Instance::new(
        Shape::Box,
        Vec3::new(0.0, 0.5, 0.0),
        Vec3::new(1.0, 1.0, 1.0),
        0.0,
        [1.0, 0.1, 0.05],
    )
    .with_material(Material::Glow);
    // Ground a tenth of a metre off the lamp's side.
    let beside = Vec3::new(-0.6, 0.0, 0.0);
    let far = Vec3::new(3.5, 0.0, -2.5);

    let bloomed = render(&mut off, &view, &[lamp], &[]);
    off.set_bloom(false);
    let plain = render(&mut off, &view, &[lamp], &[]);

    let [r, g, _] = pixel(&bloomed, &view, beside);
    let [r0, g0, _] = pixel(&plain, &view, beside);
    assert!(
        i32::from(r) - i32::from(g) >= i32::from(r0) - i32::from(g0) + 6,
        "the ground beside the lamp reddens: {:?} vs {:?}",
        [r, g],
        [r0, g0]
    );
    let (x, y) = (pixel(&bloomed, &view, far), pixel(&plain, &view, far));
    let close = x.iter().zip(&y).all(|(&u, &v)| u.abs_diff(v) <= 6);
    assert!(close, "far ground keeps its colour: {x:?} vs {y:?}");
}

#[test]
fn a_shadow_lands_a_hundred_metres_out_on_a_large_map() {
    let mut off = Offscreen::new(fixture::install(), SIZE).unwrap();
    off.set_bloom(false);
    // High up, looking at ground 100 m out.
    let view = View::look(
        Vec3::new(0.0, 30.0, 0.0),
        Vec3::new(0.0, 0.0, 100.0),
        off.aspect(),
    );
    // A high sun from the side: a low one would stretch the maps' reach
    // along its light. Late fog leaves the ground out there in view.
    let env = Environment {
        sun: Vec3::new(1.0, 3.0, 0.0),
        fog: [60.0, 150.0],
        ..Environment::default()
    };
    // Its shadow falls 10 m toward -x, across the ground straight ahead.
    let tower = Instance::new(
        Shape::Box,
        Vec3::new(8.0, 15.0, 100.0),
        Vec3::new(4.0, 30.0, 8.0),
        0.0,
        RED,
    );
    let draw = |off: &mut Offscreen, instances: &[Instance]| {
        off.render(
            &view,
            &SceneDraw {
                instances,
                models: &[],
                figures: &[],
                wedges: &[],
                veils: &[],
                lights: &[],
                env,
                seconds: 0.0,
            },
        )
    };
    let empty = draw(&mut off, &[]);
    let drawn = draw(&mut off, &[tower]);
    let ground = Vec3::new(0.0, 0.0, 100.0);
    let [lit, shaded] = [pixel(&empty, &view, ground), pixel(&drawn, &view, ground)];
    let sum = |c: [u8; 3]| c.iter().map(|&v| u32::from(v)).sum::<u32>();
    assert!(
        sum(shaded) + 30 < sum(lit),
        "its shadow on the ground: {shaded:?} vs {lit:?}"
    );
}

#[test]
fn a_grade_recolours_the_scene_alike_through_either_target() {
    let mut hdr = Offscreen::new(fixture::install(), SIZE).unwrap();
    hdr.set_bloom(false);
    let mut direct = Offscreen::with_hdr(fixture::install(), SIZE, false).unwrap();
    let mut cam = OrbitCamera::new(Vec3::ZERO);
    cam.pitch = 0.9;
    cam.distance = 7.0;
    let view = cam.view(hdr.aspect());
    let block = Instance::new(
        Shape::Box,
        Vec3::new(0.0, 0.75, 0.0),
        Vec3::splat(1.5),
        0.0,
        RED,
    );
    let draw = |off: &mut Offscreen, grade: Grade| {
        off.render(
            &view,
            &SceneDraw {
                instances: &[block],
                models: &[],
                figures: &[],
                wedges: &[],
                veils: &[],
                lights: &[],
                env: Environment {
                    grade,
                    ..Environment::default()
                },
                seconds: 0.0,
            },
        )
    };
    let grey = Grade {
        saturation: 0.0,
        ..Grade::NONE
    };
    let face = Vec3::new(0.0, 1.5, 0.0);
    let [r, g, b] = pixel(&draw(&mut hdr, grey), &view, face);
    assert!(
        r.abs_diff(g) <= 2 && g.abs_diff(b) <= 2,
        "grey: {:?}",
        [r, g, b]
    );

    let warm = Grade {
        gain: [1.2, 1.0, 0.8],
        saturation: 1.2,
        contrast: 1.15,
        shadows: [0.8, 0.85, 1.1],
        ..Grade::NONE
    };
    let a = draw(&mut hdr, warm);
    let b = draw(&mut direct, warm);
    let worst = a
        .iter()
        .zip(&b)
        .map(|(&x, &y)| x.abs_diff(y))
        .max()
        .unwrap_or(0);
    assert!(worst <= 2, "the targets differ by {worst}");
    let plain = draw(&mut hdr, Grade::NONE);
    let ground = Vec3::new(2.5, 0.0, 2.5);
    let ([wr, _, wb], [pr, _, pb]) = (pixel(&a, &view, ground), pixel(&plain, &view, ground));
    assert!(
        i32::from(wr) - i32::from(wb) > i32::from(pr) - i32::from(pb) + 10,
        "the warm grade warms the ground: {:?} vs {:?}",
        pixel(&a, &view, ground),
        pixel(&plain, &view, ground)
    );
}

#[test]
fn ground_seen_between_a_trees_leaves_is_sunlit_from_where_the_sun_is() {
    const BIG: [u32; 2] = [480, 480];
    let mut off = Offscreen::new(fixture::install(), BIG).unwrap();
    off.set_bloom(false);
    // An orthographic eye looking along the sunlight: whatever it sees
    // between the leaves, the sun reaches too, unless the cards' clear
    // margins cast shadow.
    let sun = Vec3::new(0.4, 1.0, 0.3);
    let crown = Vec3::new(0.0, 4.0, 0.0);
    let eye = crown + sun.normalize() * 40.0;
    let half = 4.0;
    let view = View {
        eye,
        view: glam::camera::rh::view::look_to_mat4(eye, -sun.normalize(), Vec3::Y),
        // Reversed depth, as the renderer draws: near maps to 1.
        proj: glam::camera::rh::proj::directx::orthographic(-half, half, -half, half, 100.0, 1.0),
    };
    let env = Environment {
        sun,
        // Red, so ground and leaves tell apart.
        ground: [0.8, 0.15, 0.1],
        fog: [200.0, 300.0],
        ..Environment::default()
    };
    let pine = Placed {
        tint: [0.26, 0.42, 0.24],
        ..Placed::new(fixture::SPRUCE, Vec3::ZERO, 0.0, Vec3::ONE)
    };
    let mut draw = |models: &[Placed]| {
        off.render(
            &view,
            &SceneDraw {
                instances: &[],
                models,
                figures: &[],
                wedges: &[],
                veils: &[],
                lights: &[],
                env,
                seconds: 0.0,
            },
        )
    };
    let bare = draw(&[]);
    let with = draw(&[pine]);
    if let Some(dir) = std::env::var_os("LIGHTRENDER_DUMP") {
        lightrender::write_png(&std::path::Path::new(&dir).join("tree.png"), BIG, &with).unwrap();
    }
    let (mut leaves, mut ground, mut shaded) = (0, 0, 0);
    for (w, b) in with.chunks_exact(4).zip(bare.chunks_exact(4)) {
        // Bare ground, lit or shaded, is as red as this; bark and leaf
        // edges are not.
        let red = u32::from(w[1]).max(u32::from(w[2])) * 3 < u32::from(w[0]);
        if w[1] > w[0] {
            leaves += 1;
        } else if !red {
            continue;
        } else if i32::from(w[0]) < i32::from(b[0]) - 40 {
            shaded += 1;
        } else {
            ground += 1;
        }
    }
    assert!(leaves > 20_000, "the pine shows {leaves} pixels of needles");
    // Without the cutout in the shadow pass, the cards' clear margins
    // shade some 6000 pixels of what shows between the needles.
    assert!(
        shaded * 100 < leaves,
        "{shaded} pixels of ground seen between the needles are shaded, {ground} lit"
    );
}

/// A ridge running along z, its top at x = 0: a sheer face down to the
/// west, a long slope down to the east, land a metre up either side.
fn ridge() -> Terrain {
    let side = 41;
    let origin = glam::Vec2::new(-20.0, -20.0);
    let mut heights = Vec::new();
    for _z in -1..=side as i32 {
        for x in -1..=side as i32 {
            let x = origin.x + x as f32;
            heights.push(if x < 0.0 {
                (16.0 + 4.0 * x).max(1.0)
            } else {
                (16.0 - 1.6 * x).max(1.0)
            });
        }
    }
    Terrain {
        origin,
        step: 1.0,
        side,
        heights,
        color: [0.3, 0.45, 0.2],
        roads: Vec::new(),
        road_width: 4.0,
        litter: 0.0,
    }
}

#[test]
fn a_ridge_is_lit_on_the_side_toward_the_sun_and_shadows_the_land_behind_it() {
    let mut off = Offscreen::new(fixture::install(), SIZE).unwrap();
    off.set_bloom(false);
    let mut cam = OrbitCamera::new(Vec3::new(0.0, 4.0, 0.0));
    cam.yaw = 0.0;
    cam.pitch = 1.35;
    cam.distance = 40.0;
    let view = cam.view(off.aspect());
    let lum = |c: [u8; 3]| c.iter().map(|&v| u32::from(v)).sum::<u32>();
    let flat = Terrain {
        heights: vec![1.0; 43 * 43],
        ..ridge()
    };

    off.set_terrain(7, &flat);
    let bare = render(&mut off, &view, &[], &[]);
    off.set_terrain(7, &ridge());
    let with = render(&mut off, &view, &[], &[]);
    if let Some(dir) = std::env::var_os("LIGHTRENDER_DUMP") {
        lightrender::write_png(&std::path::Path::new(&dir).join("ridge.png"), SIZE, &with).unwrap();
    }

    // The default sun, (0.45, 1, 0.3), stands to the east.
    let east = pixel(&with, &view, Vec3::new(5.0, 8.0, 0.0));
    let west = pixel(&with, &view, Vec3::new(-2.0, 8.0, 0.0));
    assert!(
        lum(east) * 2 > lum(west) * 3,
        "east slope {east:?}, west face {west:?}"
    );
    // The top, 15 m over the land, throws its shadow 6.75 m west: past the
    // face's foot.
    let behind = Vec3::new(-5.5, 1.0, 0.0);
    let (dark, lit) = (pixel(&with, &view, behind), pixel(&bare, &view, behind));
    assert!(
        lum(dark) * 10 < lum(lit) * 8,
        "the ridge shades the land west of it: {dark:?} vs {lit:?}"
    );
    // Past the shadow's end, and away east, the land is lit alike.
    for open in [Vec3::new(-9.5, 1.0, 0.0), Vec3::new(14.0, 1.0, 0.0)] {
        assert_eq!(
            pixel(&with, &view, open),
            pixel(&bare, &view, open),
            "{open}"
        );
    }

    off.drop_terrain(7);
    let gone = render(&mut off, &view, &[], &[]);
    let east_gone = pixel(&gone, &view, Vec3::new(5.0, 8.0, 0.0));
    assert_ne!(east_gone, east, "dropped land is no longer drawn");
}

#[test]
fn a_packed_body_is_drawn_once_loaded_and_freed_when_dropped() {
    use lightrender::figure::{self, Character, Figure, Outfit, Paint, Pose};
    let mut off = Offscreen::new(fixture::install(), SIZE).unwrap();
    let mut cam = OrbitCamera::new(Vec3::new(0.0, 0.4, 0.0));
    cam.yaw = PI;
    cam.pitch = 0.5;
    cam.distance = 4.0;
    let view = cam.view(off.aspect());
    let spider = |scale| Figure {
        character: Character::Spider,
        outfit: Outfit::Bare,
        feet: Vec3::ZERO,
        yaw: 0.0,
        paint: Paint {
            top: BLUE,
            ..Paint::default()
        },
        pose: Pose::default(),
        scale,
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
    let changed = |a: &[u8], b: &[u8]| a.chunks(4).zip(b.chunks(4)).filter(|(x, y)| x != y).count();
    let empty = draw(&mut off, &[]);
    let before = off.bodies();
    assert!(!figure::loaded(Character::Spider));
    assert_eq!(
        changed(&draw(&mut off, &[spider(1.0)]), &empty),
        0,
        "not drawn before it loads"
    );

    let pack = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixture/packs/spider-cave.bin"
    ))
    .unwrap();
    assert_eq!(off.load_pack(&pack).unwrap(), vec![Character::Spider]);
    assert!(figure::loaded(Character::Spider));
    assert_eq!(off.bodies(), before + 1);
    let small = changed(&draw(&mut off, &[spider(1.0)]), &empty);
    let big = changed(&draw(&mut off, &[spider(1.8)]), &empty);
    assert!(small > 100, "a spider covers {small} pixels");
    assert!(
        big > small * 2,
        "scaled up it covers more: {big} vs {small}"
    );

    off.drop_pack(&[Character::Spider]);
    assert!(!figure::loaded(Character::Spider));
    assert_eq!(off.bodies(), before);
    assert_eq!(
        changed(&draw(&mut off, &[spider(1.0)]), &empty),
        0,
        "gone once dropped"
    );
    assert!(
        off.load_pack(&pack[..pack.len() / 2]).is_err(),
        "a cut pack is refused"
    );
    assert!(!figure::loaded(Character::Spider));
}

/// Level land 40 m square around the origin, with `roads` 4 m wide.
fn meadow(roads: Vec<[glam::Vec2; 2]>) -> Terrain {
    Terrain {
        heights: vec![1.0; 43 * 43],
        roads,
        ..ridge()
    }
}

fn earthy(c: [u8; 3]) -> bool {
    c[0] >= c[1]
}

#[test]
fn a_road_is_painted_into_the_land_as_earth_between_grass() {
    let mut off = Offscreen::new(fixture::install(), SIZE).unwrap();
    off.set_bloom(false);
    let mut cam = OrbitCamera::new(Vec3::new(0.0, 1.0, 0.0));
    cam.pitch = 1.45;
    cam.distance = 22.0;
    let view = cam.view(off.aspect());
    let road = |z: f32| [glam::Vec2::new(-30.0, z), glam::Vec2::new(30.0, z)];
    off.set_terrain(1, &meadow(vec![road(0.0)]));
    let rgba = render(&mut off, &view, &[], &[]);
    if let Some(dir) = std::env::var_os("LIGHTRENDER_DUMP") {
        lightrender::write_png(&std::path::Path::new(&dir).join("road.png"), SIZE, &rgba).unwrap();
    }

    let xs = [-8.0, -4.0, 0.0, 4.0, 8.0];
    let at = |x: f32, z: f32| pixel(&rgba, &view, Vec3::new(x, 1.0, z));
    let tracks = xs
        .iter()
        .flat_map(|&x| [at(x, -1.1), at(x, 1.1)])
        .filter(|&c| earthy(c))
        .count();
    assert!(
        tracks >= 9,
        "{tracks} of 10 points in the wheel tracks are earth"
    );
    for x in xs {
        for z in [-5.0, 5.0] {
            assert!(
                !earthy(at(x, z)),
                "({x}, {z}) off the road is grass: {:?}",
                at(x, z)
            );
        }
    }

    // Two roads 12 m apart: the land between them keeps its grass, though
    // the side of the nearest road flips halfway across.
    off.set_terrain(1, &meadow(vec![road(-6.0), road(6.0)]));
    let rgba = render(&mut off, &view, &[], &[]);
    for x in xs {
        for z in [-0.5, 0.0, 0.5] {
            let c = pixel(&rgba, &view, Vec3::new(x, 1.0, z));
            assert!(!earthy(c), "({x}, {z}) between the roads is grass: {c:?}");
        }
    }
}

#[test]
fn fallen_leaves_strew_the_land_only_where_it_has_them() {
    let mut off = Offscreen::new(fixture::install(), SIZE).unwrap();
    off.set_bloom(false);
    let mut cam = OrbitCamera::new(Vec3::new(0.0, 1.0, 0.0));
    cam.pitch = 1.5;
    cam.distance = 2.0;
    let view = cam.view(off.aspect());
    let leafy = |rgba: &[u8]| {
        rgba.chunks_exact(4)
            .filter(|c| u16::from(c[0]) > u16::from(c[1]) + 12 && c[0] > c[2])
            .count()
    };
    off.set_terrain(1, &meadow(Vec::new()));
    let bare = leafy(&render(&mut off, &view, &[], &[]));
    off.set_terrain(
        1,
        &Terrain {
            litter: 1.0,
            ..meadow(Vec::new())
        },
    );
    let rgba = render(&mut off, &view, &[], &[]);
    if let Some(dir) = std::env::var_os("LIGHTRENDER_DUMP") {
        lightrender::write_png(&std::path::Path::new(&dir).join("litter.png"), SIZE, &rgba)
            .unwrap();
    }
    let strewn = leafy(&rgba);
    let all = (SIZE[0] * SIZE[1]) as usize;
    assert_eq!(bare, 0, "bare grass has no leaves");
    assert!(
        strewn > all / 50 && strewn < all / 2,
        "{strewn} of {all} pixels are fallen leaves"
    );
}

#[test]
fn the_wind_sways_grass_by_its_tips_and_leaves_its_roots_still() {
    const BIG: [u32; 2] = [320, 240];
    let mut off = Offscreen::new(fixture::install(), BIG).unwrap();
    off.set_bloom(false);
    // Level with the roots, so every root lies on the same rows however
    // far back it stands.
    let mut cam = OrbitCamera::new(Vec3::new(0.0, 0.03, 0.0));
    cam.pitch = 0.0;
    cam.distance = 1.6;
    let view = cam.view(off.aspect());
    let clump = Placed {
        tint: [0.3, 0.5, 0.2],
        ..Placed::new(fixture::GRASS, Vec3::ZERO, 0.0, Vec3::ONE)
    };
    let env = Environment {
        grade: Grade::NONE,
        ..Environment::default()
    };
    let mut at = |seconds: f32| {
        off.render(
            &view,
            &SceneDraw {
                instances: &[],
                models: &[clump],
                figures: &[],
                wedges: &[],
                veils: &[],
                lights: &[],
                env,
                seconds,
            },
        )
    };
    let (calm, gust) = (at(0.0), at(1.3));
    if let Some(dir) = std::env::var_os("LIGHTRENDER_DUMP") {
        lightrender::write_png(&std::path::Path::new(&dir).join("wind.png"), BIG, &gust).unwrap();
    }
    // Pixels that change plainly between the two moments, in the rows
    // about a height on the clump.
    let moved = |y: f32| {
        let [_, row] = view.project(Vec3::new(0.0, y, 0.0), BIG).expect("in view");
        let row = row as u32;
        (row.saturating_sub(3)..row + 3)
            .flat_map(|r| (0..BIG[0]).map(move |x| ((r * BIG[0] + x) * 4) as usize))
            .filter(|&i| (0..3).any(|c| calm[i + c].abs_diff(gust[i + c]) > 24))
            .count()
    };
    let (roots, tips) = (moved(0.03), moved(0.3));
    // A root shifts by a fraction of a pixel, flipping only a few edges.
    assert!(tips > 100, "only {tips} pixels move at the tips");
    assert!(
        roots * 10 < tips,
        "{roots} pixels move at the roots, {tips} at the tips"
    );
}

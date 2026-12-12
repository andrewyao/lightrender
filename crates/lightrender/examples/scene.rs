//! Renders a hand-built sample scene to a PNG, and next to it close-ups of
//! both characters in each outfit, from ahead and from behind, standing,
//! walking, sprinting, in the air, and drawing a bow, one in blue and one
//! in red. It draws the crate's test fixtures.
//!
//! cargo run -p lightrender --example scene -- [out.png] [--cinematic]

use std::f32::consts::{FRAC_PI_2, FRAC_PI_6, PI};
use std::path::{Path, PathBuf};

use glam::Vec3;
use lightrender::figure::{Character, Figure, Hands, Outfit, Paint, Pose};
use lightrender::{
    Environment, Grade, Instance, ModelId, ModelInfo, Offscreen, OrbitCamera, SceneDraw, Shape,
    Wedge, assets, write_png,
};

#[path = "../tests/fixture/mod.rs"]
mod fixture;

const SIZE: [u32; 2] = [960, 600];
/// The close-ups are larger, so a garment's edges show.
const CLOSE_UP: [u32; 2] = [1920, 1200];

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (flags, paths): (Vec<String>, Vec<String>) =
        std::env::args().skip(1).partition(|a| a.starts_with("--"));
    let out = paths.first().map_or_else(
        || PathBuf::from("target/lightrender-scene.png"),
        PathBuf::from,
    );
    let env = Environment {
        grade: if flags.iter().any(|f| f == "--cinematic") {
            Grade::CINEMATIC
        } else {
            Grade::NONE
        },
        ..Environment::default()
    };

    let block = |x, z, size: Vec3, color| {
        Instance::new(Shape::Box, Vec3::new(x, size.y / 2.0, z), size, 0.0, color)
    };
    let mut instances = vec![
        block(-6.5, -5.0, Vec3::new(4.0, 3.0, 3.0), [0.82, 0.72, 0.58]),
        block(5.5, -7.0, Vec3::new(3.0, 4.5, 3.0), [0.55, 0.6, 0.7]),
        block(-0.6, 3.2, Vec3::new(3.0, 0.9, 0.8), [0.62, 0.42, 0.26]),
        block(3.6, 2.4, Vec3::new(0.8, 0.9, 2.2), [0.62, 0.42, 0.26]),
    ];
    for (x, z) in [(-4.0, 1.5), (4.5, -2.5), (-2.0, -6.0)] {
        instances.push(Instance::new(
            Shape::Cylinder,
            Vec3::new(x, 0.75, z),
            Vec3::new(0.35, 1.5, 0.35),
            0.0,
            [0.45, 0.3, 0.18],
        ));
        instances.push(Instance::new(
            Shape::Sphere,
            Vec3::new(x, 2.1, z),
            Vec3::splat(1.8),
            0.0,
            [0.3, 0.55, 0.25],
        ));
    }
    // The seeker stands facing the camera, one hider runs side-on, and one
    // walks away with the counter hiding its lower half.
    let seeker = (Vec3::new(0.0, 0.0, -1.0), 0.0);
    let figures = [
        Figure {
            character: Character::Man,
            outfit: Outfit::Peasant,
            feet: seeker.0,
            yaw: seeker.1,
            paint: Paint {
                top: [0.9, 0.2, 0.18],
                ..Paint::default()
            },
            pose: Pose::default(),
            scale: 1.0,
        },
        Figure {
            character: Character::Woman,
            outfit: Outfit::Ranger,
            feet: Vec3::new(2.4, 0.0, 0.2),
            yaw: FRAC_PI_2,
            paint: Paint {
                top: [0.25, 0.45, 0.95],
                ..Paint::default()
            },
            pose: moving(0.25, 4.0),
            scale: 1.0,
        },
        Figure {
            character: Character::Man,
            outfit: Outfit::Bare,
            feet: Vec3::new(-0.8, 0.0, 2.5),
            yaw: PI,
            paint: Paint {
                top: [0.95, 0.8, 0.2],
                ..Paint::default()
            },
            pose: moving(0.6, 0.6),
            scale: 1.0,
        },
    ];
    let wedges = [Wedge {
        center: seeker.0,
        yaw: seeker.1,
        half_angle: FRAC_PI_6,
        radius: 2.0,
        color: [0.95, 0.05, 0.05, 0.8],
    }];

    let mut off = Offscreen::new(fixture::install(), SIZE)?;
    let mut cam = OrbitCamera::new(Vec3::new(0.6, 0.4, 0.8));
    cam.yaw = PI + 0.35;
    cam.pitch = 0.42;
    cam.distance = 7.5;
    let rgba = off.render(
        &cam.view(off.aspect()),
        &SceneDraw {
            instances: &instances,
            models: &[],
            figures: &figures,
            wedges: &wedges,
            veils: &[],
            lights: &[],
            env,
            seconds: 0.0,
        },
    );
    write_png(&out, SIZE, &rgba)?;
    println!("wrote {}", out.display());

    // Side-on, so the stride shows: standing, walking, sprinting, airborne,
    // and drawing a bow at a walk.
    let poses = [
        Pose::default(),
        moving(0.25, 0.6),
        moving(0.25, 4.4),
        Pose {
            air: 1.0,
            clock: 0.5,
            ..Pose::default()
        },
        Pose {
            hands: Hands::Bow {
                raise: 1.0,
                pull: 1.0,
                fetch: 0.0,
            },
            ..moving(0.6, 1.2)
        },
    ];
    let rows = [
        (Character::Man, [0.25, 0.45, 0.95], 0.0),
        (Character::Woman, [0.9, 0.2, 0.18], -1.2),
    ];
    let mut near = Offscreen::new(fixture::install(), CLOSE_UP)?;
    let mut close = OrbitCamera::new(Vec3::new(0.0, 0.45, -0.6));
    close.yaw = PI;
    close.pitch = 0.2;
    close.distance = 4.2;
    for outfit in Outfit::ALL {
        for (side, turn) in [("front", 0.0), ("back", PI)] {
            let lineup: Vec<Figure> = rows
                .iter()
                .flat_map(|&(character, color, z)| {
                    poses.iter().enumerate().map(move |(i, &pose)| Figure {
                        character,
                        outfit,
                        feet: Vec3::new(2.0 - i as f32, 0.0, z),
                        yaw: -FRAC_PI_2 + 0.5 + turn,
                        paint: Paint {
                            top: color,
                            ..Paint::default()
                        },
                        pose,
                        scale: 1.0,
                    })
                })
                .collect();
            let rgba = near.render(
                &close.view(near.aspect()),
                &SceneDraw {
                    instances: &[],
                    models: &[],
                    figures: &lineup,
                    wedges: &[],
                    veils: &[],
                    lights: &[],
                    env,
                    seconds: 0.0,
                },
            );
            let path = beside(&out, &format!("{outfit:?}-{side}").to_lowercase());
            write_png(&path, CLOSE_UP, &rgba)?;
            println!("wrote {}", path.display());
        }
    }

    // The animals in the first four poses, a row each.
    let herd: Vec<Figure> = Character::BEASTS
        .iter()
        .enumerate()
        .flat_map(|(row, &character)| {
            poses[..4].iter().enumerate().map(move |(i, &pose)| Figure {
                character,
                outfit: Outfit::Bare,
                feet: Vec3::new(3.0 - 2.0 * i as f32, 0.0, 1.5 - 1.6 * row as f32),
                yaw: -FRAC_PI_2 + 0.5,
                paint: Paint {
                    top: [0.8, 0.8, 0.8],
                    ..Paint::default()
                },
                pose,
                scale: 1.0,
            })
        })
        .collect();
    let mut wide = OrbitCamera::new(Vec3::new(0.0, 0.5, -0.9));
    wide.yaw = PI;
    wide.pitch = 0.35;
    wide.distance = 9.0;
    let rgba = off.render(
        &wide.view(off.aspect()),
        &SceneDraw {
            instances: &[],
            models: &[],
            figures: &herd,
            wedges: &[],
            veils: &[],
            lights: &[],
            env,
            seconds: 0.0,
        },
    );
    let herd_out = beside(&out, "animals");
    write_png(&herd_out, SIZE, &rgba)?;
    println!("wrote {}", herd_out.display());
    Ok(())
}

/// `out` with `-suffix` added to its name.
fn beside(out: &Path, suffix: &str) -> PathBuf {
    out.with_file_name(format!(
        "{}-{suffix}.png",
        out.file_stem().and_then(|s| s.to_str()).unwrap_or("scene")
    ))
}

fn moving(phase: f32, speed: f32) -> Pose {
    Pose {
        phase,
        speed,
        ..Pose::default()
    }
}

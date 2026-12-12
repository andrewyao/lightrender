//! Helpers a game uses to build its frame: shapes laid between two points,
//! groups of parts carried by one transform, and the follow camera's eased
//! height. None of them touches the GPU.

use glam::{Mat3, Mat4, Quat, Vec3};

use crate::draw::{Instance, Material, Shape};

/// A thin box from `a` to `b`, `across` wide and tall: wide level with the
/// ground where it can be.
pub fn rod(a: Vec3, b: Vec3, across: [f32; 2], color: [f32; 3], material: Material) -> Instance {
    let d = b - a;
    Instance {
        model: Mat4::from_scale_rotation_translation(
            Vec3::new(across[0], across[1], d.length().max(1e-4)),
            Quat::from_rotation_arc(Vec3::Z, d.normalize_or(Vec3::Z)),
            (a + b) / 2.0,
        ),
        ..Instance::new(Shape::Box, Vec3::ZERO, Vec3::ONE, 0.0, color)
    }
    .with_material(material)
}

/// `shape` stood along the line from `a` to `b`, `thick` across: a post, a
/// pole, a limb.
pub fn along(
    shape: Shape,
    a: Vec3,
    b: Vec3,
    thick: f32,
    color: [f32; 3],
    material: Material,
) -> Instance {
    let d = b - a;
    Instance {
        model: Mat4::from_scale_rotation_translation(
            Vec3::new(thick, d.length().max(1e-4), thick),
            Quat::from_rotation_arc(Vec3::Y, d.normalize_or(Vec3::Y)),
            (a + b) / 2.0,
        ),
        ..Instance::new(shape, Vec3::ZERO, Vec3::ONE, 0.0, color)
    }
    .with_material(material)
}

/// The frame at `at` whose +X points along `dir` and whose +Y is as near
/// up as that allows. Straight up or down, +Z is +X.
pub fn aimed(at: Vec3, dir: Vec3) -> Mat4 {
    let dir = dir.normalize_or(Vec3::Z);
    let side = dir.cross(Vec3::Y).normalize_or(Vec3::X);
    Mat4::from_translation(at) * Mat4::from_mat3(Mat3::from_cols(dir, side.cross(dir), side))
}

/// `parts`, built about the origin, moved into `place`.
pub fn placed(place: Mat4, parts: Vec<Instance>) -> impl Iterator<Item = Instance> {
    parts.into_iter().map(move |i| Instance {
        model: place * i.model,
        ..i
    })
}

/// Within this of the feet the eye glides; farther, as after a respawn or
/// a long fall, it jumps there.
const EYE_GLIDE: f32 = 8.0;
/// The time the eye takes to close most of the way: about two thirds of
/// the gap goes in this many milliseconds.
const EYE_EASE_MS: f64 = 180.0;

/// The follow camera's height `dt_ms` on from `eye`, chasing the feet's
/// height `z`, so steps and small hops don't jolt the view. With no `eye`
/// yet, it starts at `z`.
pub fn ease_eye(eye: Option<f32>, z: f32, dt_ms: f64) -> f32 {
    match eye {
        Some(e) if (z - e).abs() < EYE_GLIDE => {
            e + (z - e) * (1.0 - (-dt_ms / EYE_EASE_MS).exp()) as f32
        }
        _ => z,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn centre(i: &Instance) -> Vec3 {
        i.model.transform_point3(Vec3::ZERO)
    }

    #[test]
    fn a_rod_spans_its_two_ends() {
        let (a, b) = (Vec3::new(1.0, 2.0, 0.0), Vec3::new(1.0, 2.0, 4.0));
        let r = rod(a, b, [0.2, 0.1], [1.0; 3], Material::Plain);
        // The unit box's ends, ±0.5 along Z, land on the two points.
        assert!(
            r.model
                .transform_point3(Vec3::new(0.0, 0.0, -0.5))
                .abs_diff_eq(a, 1e-5)
        );
        assert!(
            r.model
                .transform_point3(Vec3::new(0.0, 0.0, 0.5))
                .abs_diff_eq(b, 1e-5)
        );
        assert!((r.model.transform_vector3(Vec3::X).length() - 0.2).abs() < 1e-5);
    }

    #[test]
    fn a_shape_along_a_line_stands_from_end_to_end() {
        let (a, b) = (Vec3::ZERO, Vec3::new(3.0, 4.0, 0.0));
        let p = along(Shape::Cylinder, a, b, 0.5, [1.0; 3], Material::Metal);
        assert!(centre(&p).abs_diff_eq((a + b) / 2.0, 1e-5));
        assert!(p.model.transform_point3(Vec3::Y * 0.5).abs_diff_eq(b, 1e-5));
        assert_eq!((p.shape, p.material), (Shape::Cylinder, Material::Metal));
    }

    #[test]
    fn an_aimed_frame_points_x_along_the_aim_and_keeps_y_up() {
        let at = Vec3::new(1.0, 1.0, 1.0);
        let m = aimed(at, Vec3::new(0.0, 0.0, 2.0));
        assert!(m.transform_point3(Vec3::ZERO).abs_diff_eq(at, 1e-6));
        assert!(m.transform_vector3(Vec3::X).abs_diff_eq(Vec3::Z, 1e-6));
        assert!(m.transform_vector3(Vec3::Y).abs_diff_eq(Vec3::Y, 1e-6));
        // Straight up has no level side: the frame still turns, not NaNs.
        let up = aimed(at, Vec3::Y);
        assert!(up.transform_vector3(Vec3::X).abs_diff_eq(Vec3::Y, 1e-6));
        assert!(!up.is_nan());
    }

    #[test]
    fn placed_parts_move_together() {
        let parts = vec![
            Instance::new(Shape::Box, Vec3::X, Vec3::ONE, 0.0, [1.0; 3]),
            Instance::new(Shape::Box, -Vec3::X, Vec3::ONE, 0.0, [1.0; 3]),
        ];
        let moved: Vec<_> = placed(Mat4::from_translation(Vec3::Z * 5.0), parts).collect();
        assert!(centre(&moved[0]).abs_diff_eq(Vec3::new(1.0, 0.0, 5.0), 1e-6));
        assert!(centre(&moved[1]).abs_diff_eq(Vec3::new(-1.0, 0.0, 5.0), 1e-6));
    }

    #[test]
    fn the_eye_glides_after_a_step_and_jumps_after_a_respawn() {
        assert_eq!(ease_eye(None, 3.0, 16.0), 3.0, "it starts at the feet");
        let stepped = ease_eye(Some(0.0), 0.5, 16.0);
        assert!(stepped > 0.0 && stepped < 0.1, "a step eases in: {stepped}");
        assert!(
            (ease_eye(Some(0.0), 0.5, 2000.0) - 0.5).abs() < 1e-3,
            "and settles"
        );
        assert_eq!(ease_eye(Some(0.0), 30.0, 16.0), 30.0, "a respawn jumps");
    }
}

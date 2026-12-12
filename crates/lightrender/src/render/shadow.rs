//! The sun's cascaded shadow maps: how many, how wide, and where each
//! one sits so it covers what the eye sees without crawling.

use glam::{Mat4, Vec3};

use crate::camera::View;

/// WebGL2 guarantees 2D textures this wide and no wider.
pub(crate) const SHADOW_RES: u32 = 2048;
/// The sun's shadow maps, nested: each covers a square of ground this many
/// metres to a side of its centre, finest first. A point takes the finest
/// map that holds it, so shadows are sharp near the camera and still
/// reach the fog's end on the largest maps.
pub(crate) const CASCADES: [f32; 3] = [12.0, 36.0, 100.0];
/// How far toward the sun the shadow volume reaches past its centre, and
/// away from it: tall enough for the city's towers.
pub(crate) const SHADOW_DEPTH: f32 = 150.0;

/// How far ahead of the eye a shadow map's centre leans, in its half
/// widths, when the camera looks level: the ground behind the eye is out of
/// view, so the map spends its area ahead.
const LEAN: f32 = 0.66;

/// Where a shadow map `half` metres to a side is centred: on the ground
/// the camera looks at, or further ahead, by up to `LEAN` of `half`, the
/// more level the camera looks; but never further from the eye than
/// `half`, so the ground under the eye is always covered. The ground lies
/// level at height `ground`, as it does under the eye.
pub(crate) fn shadow_focus(view: &View, half: f32, ground: f32) -> Vec3 {
    let eye = view.eye;
    let ahead = view.view.inverse().transform_vector3(Vec3::NEG_Z);
    let flat = Vec3::new(eye.x, ground, eye.z);
    let level = Vec3::new(ahead.x, 0.0, ahead.z);
    // How far across the ground the view ray runs before landing on it.
    let landing = if ahead.y < -1e-3 {
        level.length() * ((eye.y - ground) / -ahead.y).max(0.0)
    } else {
        f32::INFINITY
    };
    let reach = landing.max(half * LEAN * level.length()).min(half);
    flat + level.normalize_or_zero() * reach
}

/// World to a shadow map's clip space: an orthographic box `half` metres to
/// a side, looking along the sunlight, centred on `shadow_focus`. Its
/// orientation never changes for a given sun, and its centre snaps to whole
/// texels, so a moving camera slides the map without making shadow edges
/// crawl.
pub(crate) fn sun_view_proj(view: &View, sun: Vec3, half: f32, ground: f32) -> Mat4 {
    let toward = sun.normalize_or(Vec3::Y);
    let up = if toward.y.abs() > 0.99 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    let light = glam::camera::rh::view::look_to_mat4(Vec3::ZERO, -toward, up);
    let c = light.transform_point3(shadow_focus(view, half, ground));
    let texel = 2.0 * half / SHADOW_RES as f32;
    let (x, y) = ((c.x / texel).round() * texel, (c.y / texel).round() * texel);
    let proj = glam::camera::rh::proj::directx::orthographic(
        x - half,
        x + half,
        y - half,
        y + half,
        -c.z - SHADOW_DEPTH,
        -c.z + SHADOW_DEPTH,
    );
    proj * light
}


#[cfg(test)]
pub(crate) mod tests {
    use glam::{Vec3, Vec3Swizzles, Vec4Swizzles};

    use super::{CASCADES, SHADOW_RES, sun_view_proj};
    use crate::camera::{FollowCamera, View};

    pub(crate) const SUN: Vec3 = Vec3::new(0.45, 1.0, 0.3);

    pub(crate) fn clip(view: &View, half: f32, p: Vec3) -> Vec3 {
        let c = sun_view_proj(view, SUN, half, 0.0) * p.extend(1.0);
        c.xyz() / c.w
    }

    pub(crate) fn holds(view: &View, half: f32, p: Vec3) -> bool {
        let c = clip(view, half, p);
        c.x.abs() < 1.0 && c.y.abs() < 1.0 && (0.0..=1.0).contains(&c.z)
    }

    /// A caster and the shadow it throws share a ray toward the sun, so
    /// share a place on every map: a tower over the avatar shades it if its
    /// top lies within a map's depth.
    #[test]
    fn every_cascade_holds_the_followed_avatar_and_the_towers_over_it() {
        let target = Vec3::new(12.0, 0.0, -30.0);
        let view = FollowCamera::new(target, 0.7).view(1.6);
        for half in CASCADES {
            assert!(holds(&view, half, target), "{half} m cascade");
            let top = clip(&view, half, target + Vec3::Y * 60.0);
            assert!(
                (0.0..=1.0).contains(&top.z),
                "{half} m cascade: depth {}",
                top.z
            );
        }
        for half in &CASCADES[1..] {
            let p = target + Vec3::X * 20.0;
            assert!(holds(&view, *half, p), "{half} m cascade misses {p}");
        }
    }

    #[test]
    fn the_outermost_cascade_reaches_the_fog_on_the_largest_maps() {
        let target = Vec3::ZERO;
        let view = FollowCamera::new(target, 0.0).view(1.6);
        let eye = Vec3::new(view.eye.x, 0.0, view.eye.z);
        let ahead = (target - eye).normalize();
        let half = CASCADES[CASCADES.len() - 1];
        // The farthest fog ends 150 m out.
        for d in [10.0, 80.0, 150.0] {
            let p = eye + ahead * d;
            assert!(holds(&view, half, p), "{d} m ahead");
        }
    }

    #[test]
    fn a_sub_texel_camera_move_moves_each_shadow_map_by_whole_texels() {
        let texel_ndc = 2.0 / SHADOW_RES as f32;
        let a = FollowCamera::new(Vec3::new(3.0, 0.0, 4.0), 0.3).view(1.6);
        let world = Vec3::new(5.0, 0.0, 9.0);
        for half in CASCADES {
            for step in [0.001, 0.013, 0.37, 2.9] {
                let b = FollowCamera::new(Vec3::new(3.0 + step, 0.0, 4.0), 0.3).view(1.6);
                let shift = (clip(&b, half, world) - clip(&a, half, world)).xy() / texel_ndc;
                assert!(
                    (shift - shift.round()).abs().max_element() < 1e-2,
                    "{half} m cascade: step {step} shifted by {shift} texels"
                );
            }
        }
    }
}

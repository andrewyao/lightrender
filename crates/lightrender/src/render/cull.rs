//! What each pass draws. Every instance and model is tested against the
//! scene's view and each shadow map's box, swapped for its far twin where
//! detail would be lost, and sorted by kind so each kind draws as one
//! instanced run.

use glam::{Mat4, Vec3};

use super::GpuInstance;
use super::shadow::CASCADES;
use crate::camera::View;

/// The scene pass, then one per shadow map.
pub(crate) const PASSES: usize = 1 + CASCADES.len();

/// What a pass draws: what lies inside all six of its planes, and ground
/// cover only if `underfoot`, each thing as its far twin past `far`'s
/// distance from its point. A plane that bounds nothing, as an endless
/// far plane does, holds everything.
pub(crate) struct Sight {
    planes: [glam::Vec4; 6],
    underfoot: bool,
    far: Option<(Vec3, f32)>,
}

impl Sight {
    pub(crate) fn of(m: Mat4) -> Sight {
        let (x, y, z, w) = (m.row(0), m.row(1), m.row(2), m.row(3));
        let planes = [w + x, w - x, w + y, w - y, z, w - z].map(|p| {
            let n = p.truncate().length();
            if n > 1e-6 { p / n } else { glam::Vec4::W }
        });
        Sight {
            planes,
            underfoot: true,
            far: None,
        }
    }

    /// Whether any of the sphere at `center` of radius `reach` lies inside.
    pub(crate) fn holds(&self, (center, reach): (Vec3, f32)) -> bool {
        self.planes
            .iter()
            .all(|p| p.truncate().dot(center) + p.w >= -reach)
    }

    /// The kind `item` draws as, if it draws at all.
    pub(crate) fn draws(&self, item: &Item) -> Option<usize> {
        if (!self.underfoot && item.underfoot) || !self.holds(item.bound) {
            return None;
        }
        Some(match self.far {
            Some((from, beyond)) if item.bound.0.distance(from) >= beyond => item.far,
            _ => item.kind,
        })
    }
}

/// How far from the eye a tree draws as its far twin.
pub(crate) const FAR: f32 = 35.0;

/// The scene pass's sight, then each shadow map's. Past the finest map,
/// shadows are coarse enough that ground cover casts none and trees cast
/// their far twins'.
pub(crate) fn sights(view: &View, suns: &[Mat4; CASCADES.len()]) -> [Sight; PASSES] {
    std::array::from_fn(|p| match p {
        0 => Sight {
            far: Some((view.eye, FAR)),
            ..Sight::of(view.view_proj())
        },
        1 => Sight::of(suns[0]),
        _ => Sight {
            underfoot: false,
            far: Some((view.eye, 0.0)),
            ..Sight::of(suns[p - 1])
        },
    })
}

/// One instance or model on its way to the GPU.
pub(crate) struct Item {
    pub gpu: GpuInstance,
    /// Its shape's place in `Shape::ALL`, or its model's `ModelId`.
    pub kind: usize,
    /// Its far twin's place.
    pub far: usize,
    /// A sphere that holds it.
    pub bound: (Vec3, f32),
    /// Whether it is ground cover.
    pub underfoot: bool,
}

/// `items` into `staging`: pass by pass and, within a pass, kind by kind,
/// each pass keeping what it draws. Returns how many of each of the
/// `kinds` kinds each pass draws.
pub(crate) fn sort_into_runs(
    staging: &mut Vec<GpuInstance>,
    sights: &[Sight; PASSES],
    items: &[Item],
    kinds: usize,
) -> [Vec<u32>; PASSES] {
    staging.clear();
    let mut runs: [Vec<u32>; PASSES] = std::array::from_fn(|_| vec![0; kinds]);
    let mut drawn: Vec<(usize, GpuInstance)> = Vec::with_capacity(items.len());
    for (sight, pass) in sights.iter().zip(&mut runs) {
        drawn.clear();
        drawn.extend(items.iter().filter_map(|i| Some((sight.draws(i)?, i.gpu))));
        drawn.sort_by_key(|&(kind, _)| kind);
        for &(kind, gpu) in &drawn {
            staging.push(gpu);
            pass[kind] += 1;
        }
    }
    runs
}


#[cfg(test)]
mod tests {
    use glam::Vec3;

    use super::{Item, Sight, sights, sort_into_runs};
    use crate::camera::FollowCamera;
    use crate::render::shadow::tests::{SUN, holds};
    use crate::render::shadow::{CASCADES, sun_view_proj};

    /// A pass keeps a point exactly when it lands on the pass's target, and
    /// a sphere when any of it could.
    #[test]
    fn a_sight_holds_what_lands_in_its_pass() {
        let view = FollowCamera::new(Vec3::new(0.0, 1.0, 0.0), 0.0).view(1.5);
        let eye = Sight::of(view.view_proj());
        let ahead = view.view.inverse().transform_vector3(Vec3::NEG_Z);
        assert!(
            eye.holds((view.eye + ahead * 20.0, 0.0)),
            "what the eye looks at"
        );
        assert!(
            !eye.holds((view.eye - ahead * 20.0, 1.0)),
            "what is behind the eye"
        );
        let side = view.view.inverse().transform_vector3(Vec3::X);
        let off = view.eye + ahead * 10.0 + side * 30.0;
        assert!(!eye.holds((off, 0.5)), "a pebble off to the side");
        assert!(eye.holds((off, 30.0)), "a sphere reaching into view");

        for half in CASCADES {
            let sun = Sight::of(sun_view_proj(&view, SUN, half, 0.0));
            for x in -40..40 {
                for z in -40..40 {
                    for y in [0.0, 8.0, 60.0] {
                        let p = Vec3::new(x as f32 * 4.0 + 0.5, y, z as f32 * 4.0 + 0.5);
                        assert_eq!(
                            sun.holds((p, 0.0)),
                            holds(&view, half, p),
                            "{p} on the {half} m map"
                        );
                    }
                }
            }
        }
    }

    /// Ground cover underfoot shows and casts into the finest shadow map,
    /// but no other; a stone beside it casts into every map.
    #[test]
    fn ground_cover_casts_only_into_the_finest_shadow_map() {
        let view = FollowCamera::new(Vec3::new(0.0, 1.0, 0.0), 0.0).view(1.5);
        let suns = CASCADES.map(|half| sun_view_proj(&view, SUN, half, 0.0));
        let at = |kind, underfoot| Item {
            gpu: [0.0; 20],
            kind,
            far: kind,
            bound: (Vec3::new(0.0, 0.2, 2.0), 0.3),
            underfoot,
        };
        let items = [at(0, true), at(1, false)];
        let runs = sort_into_runs(&mut Vec::new(), &sights(&view, &suns), &items, 2);
        assert_eq!(runs, [[1, 1], [1, 1], [0, 1], [0, 1]]);
    }

    /// A tree near the eye draws whole in the scene and the finest shadow
    /// map, and as its far twin in the wider maps; one far off draws as
    /// its twin in the scene too.
    #[test]
    fn a_tree_draws_as_its_far_twin_far_off_and_in_the_wider_shadow_maps() {
        let view = FollowCamera::new(Vec3::new(0.0, 1.0, 0.0), 0.0).view(1.5);
        let ahead = view.view.inverse().transform_vector3(Vec3::NEG_Z);
        let suns = CASCADES.map(|half| sun_view_proj(&view, SUN, half, 0.0));
        let tree = |d: f32| Item {
            gpu: [0.0; 20],
            kind: 0,
            far: 1,
            bound: (view.eye + ahead * d, 5.0),
            underfoot: false,
        };
        let near = sort_into_runs(&mut Vec::new(), &sights(&view, &suns), &[tree(8.0)], 2);
        assert_eq!(near, [[1, 0], [1, 0], [0, 1], [0, 1]]);
        let far = sort_into_runs(&mut Vec::new(), &sights(&view, &suns), &[tree(60.0)], 2);
        assert_eq!(far[0], [0, 1]);
    }
}

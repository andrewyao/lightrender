//! What each pass draws. Every instance and model is tested against the
//! scene's view and each shadow map's box, swapped for its far twin where
//! detail would be lost, and sorted by kind so each kind draws as one
//! instanced run.

use glam::{Mat4, Vec3};

use super::GpuInstance;
use super::shadow::{CASCADES, SHADOW_RES};
use crate::camera::View;

/// The scene pass, then one per shadow map.
pub(crate) const PASSES: usize = 1 + CASCADES.len();

/// What a pass draws: what lies inside all six of its planes, and ground
/// cover only if `underfoot`, each thing as its far twin past `far`'s
/// distance from its point or where it shows smaller than `SMALL` from
/// there. A shadow map leaves out what casts no shadow, and what reaches
/// less than `least` across. A plane that bounds nothing, as an endless
/// far plane does, holds everything.
pub(crate) struct Sight {
    planes: [glam::Vec4; 6],
    underfoot: bool,
    far: Option<(Vec3, f32)>,
    casters: bool,
    least: f32,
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
            casters: false,
            least: 0.0,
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
        let (center, reach) = item.bound;
        if (!self.underfoot && item.underfoot)
            || (self.casters && (!item.casts || reach < self.least))
            || !self.holds(item.bound)
        {
            return None;
        }
        Some(match self.far {
            Some((from, beyond)) => {
                let d = center.distance(from);
                if d >= beyond || reach < d * SMALL {
                    item.far
                } else {
                    item.kind
                }
            }
            None => item.kind,
        })
    }
}

/// How far from the eye a tree draws as its far twin.
pub(crate) const FAR: f32 = 35.0;
/// A thing whose reach is less than this share of its distance from the
/// eye draws as its far twin wherever it is: about 30 pixels across on a
/// 1080-line screen, where a ball's 12 sides still look round.
pub(crate) const SMALL: f32 = 0.03;

/// The scene pass's sight, then each shadow map's. Past the finest map,
/// shadows are coarse enough that ground cover casts none and trees cast
/// their far twins'.
pub(crate) fn sights(view: &View, suns: &[Mat4; CASCADES.len()]) -> [Sight; PASSES] {
    std::array::from_fn(|p| match p {
        0 => Sight {
            far: Some((view.eye, FAR)),
            ..Sight::of(view.view_proj())
        },
        1 => Sight {
            casters: true,
            least: texel(0),
            ..Sight::of(suns[0])
        },
        _ => Sight {
            underfoot: false,
            far: Some((view.eye, 0.0)),
            casters: true,
            least: texel(p - 1),
            ..Sight::of(suns[p - 1])
        },
    })
}

/// The width of one texel of shadow map `i`: a caster narrower casts
/// next to nothing in it.
fn texel(i: usize) -> f32 {
    2.0 * CASCADES[i] / SHADOW_RES as f32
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
    /// Whether it casts a shadow: a light does not.
    pub casts: bool,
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
            casts: true,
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
            casts: true,
        };
        let near = sort_into_runs(&mut Vec::new(), &sights(&view, &suns), &[tree(8.0)], 2);
        assert_eq!(near, [[1, 0], [1, 0], [0, 1], [0, 1]]);
        let far = sort_into_runs(&mut Vec::new(), &sights(&view, &suns), &[tree(60.0)], 2);
        assert_eq!(far[0], [0, 1]);
    }

    /// A bauble at arm's length draws fine; the same bauble across the
    /// room shows small and draws coarse, while a sofa as far off is big
    /// enough to keep its detail.
    #[test]
    fn a_small_thing_draws_coarse_where_it_shows_small() {
        let view = FollowCamera::new(Vec3::new(0.0, 1.0, 0.0), 0.0).view(1.5);
        let ahead = view.view.inverse().transform_vector3(Vec3::NEG_Z);
        let suns = CASCADES.map(|half| sun_view_proj(&view, SUN, half, 0.0));
        let at = |d: f32, reach: f32| Item {
            gpu: [0.0; 20],
            kind: 0,
            far: 1,
            bound: (view.eye + ahead * d, reach),
            underfoot: false,
            casts: true,
        };
        let scene =
            |item| sort_into_runs(&mut Vec::new(), &sights(&view, &suns), &[item], 2)[0].clone();
        assert_eq!(scene(at(3.0, 0.3)), [1, 0], "a bauble near");
        assert_eq!(scene(at(25.0, 0.3)), [0, 1], "a bauble far");
        assert_eq!(scene(at(25.0, 3.0)), [1, 0], "a sofa as far");
    }

    /// A light shows but casts no shadow, and a crumb too small for a
    /// shadow map's texels casts into none of the wider maps.
    #[test]
    fn a_light_and_a_crumb_cast_no_shadow() {
        let view = FollowCamera::new(Vec3::new(0.0, 1.0, 0.0), 0.0).view(1.5);
        let suns = CASCADES.map(|half| sun_view_proj(&view, SUN, half, 0.0));
        let at = |reach: f32, casts| Item {
            gpu: [0.0; 20],
            kind: 0,
            far: 0,
            bound: (Vec3::new(0.0, 0.5, 2.0), reach),
            underfoot: false,
            casts,
        };
        let runs = |item| sort_into_runs(&mut Vec::new(), &sights(&view, &suns), &[item], 1);
        assert_eq!(runs(at(0.3, false)), [[1], [0], [0], [0]], "a light");
        assert_eq!(runs(at(0.3, true)), [[1], [1], [1], [1]], "a stone");
        assert_eq!(runs(at(0.02, true)), [[1], [1], [0], [0]], "a crumb");
    }
}

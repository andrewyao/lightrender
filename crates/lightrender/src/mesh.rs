//! The unit meshes behind each `Shape`. Round shapes are lathed: a profile of
//! (radius, y) points with their normals, swept around the Y axis. The blob
//! is a subdivided icosahedron pushed out in lumps.

use std::collections::BTreeMap;
use std::f32::consts::{FRAC_PI_2, PI, TAU};

use glam::{Vec2, Vec3};

use crate::draw::{Shape, Terrain};

/// Position, normal, then how far the point lies from the nearest road's
/// centreline in road half-widths: signed (exact across one straight piece),
/// then unsigned (which keeps two roads' opposite signs from meeting at a
/// false zero between them), then how thickly fallen leaves lie there. Only
/// land has roads and leaves; shapes lie far from any road, bare.
pub type Vertex = [f32; 9];

/// A road distance no road reaches.
const FAR: f32 = 1e4;

fn vertex(p: [f32; 3], n: [f32; 3]) -> Vertex {
    [p[0], p[1], p[2], n[0], n[1], n[2], FAR, FAR, 0.0]
}

#[derive(Debug)]
pub struct MeshData {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u16>,
}

/// How finely a shape is cut: `Fine` where it shows large, `Coarse` where
/// it shows small, and in the wider shadow maps.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Detail {
    Fine,
    Coarse,
}

impl Detail {
    pub const ALL: [Detail; 2] = [Detail::Fine, Detail::Coarse];

    /// Sides round a smooth lathed shape.
    fn segments(self) -> usize {
        match self {
            Detail::Fine => 32,
            Detail::Coarse => 12,
        }
    }

    /// Sides round a cylinder or cone: posts, towers, and walls of logs, of
    /// which a town has hundreds.
    fn sides(self) -> usize {
        match self {
            Detail::Fine => 16,
            Detail::Coarse => 8,
        }
    }

    /// Bands from pole to pole of a sphere.
    fn rings(self) -> usize {
        match self {
            Detail::Fine => 16,
            Detail::Coarse => 8,
        }
    }

    /// Times the blob's icosahedron is split.
    fn subdivisions(self) -> usize {
        match self {
            Detail::Fine => 2,
            Detail::Coarse => 1,
        }
    }

    /// Steps round each quarter of a rounded box's edge.
    fn bevel(self) -> usize {
        match self {
            Detail::Fine => 3,
            Detail::Coarse => 1,
        }
    }
}

pub fn build(shape: Shape, detail: Detail) -> MeshData {
    let (segments, sides, rings) = (detail.segments(), detail.sides(), detail.rings());
    match shape {
        Shape::Box => cube(),
        Shape::Cylinder => lathe(
            sides,
            &[
                [0.0, 0.5, 0.0, 1.0],
                [0.5, 0.5, 0.0, 1.0],
                [0.5, 0.5, 1.0, 0.0],
                [0.5, -0.5, 1.0, 0.0],
                [0.5, -0.5, 0.0, -1.0],
                [0.0, -0.5, 0.0, -1.0],
            ],
        ),
        Shape::Sphere => lathe(segments, &arc(0.0, PI, rings, 0.0)),
        Shape::Capsule => {
            let mut profile = arc(0.0, FRAC_PI_2, rings / 2, 0.5);
            profile.extend(arc(FRAC_PI_2, PI, rings / 2, -0.5));
            lathe(segments, &profile)
        }
        Shape::Cone => {
            // The slant's outward normal: (height, radius) normalised.
            let (nr, ny) = (1.0 / 1.25f32.sqrt(), 0.5 / 1.25f32.sqrt());
            lathe(
                sides,
                &[
                    [0.0, 0.5, nr, ny],
                    [0.5, -0.5, nr, ny],
                    [0.5, -0.5, 0.0, -1.0],
                    [0.0, -0.5, 0.0, -1.0],
                ],
            )
        }
        Shape::Torus => ring(segments, rings * 2, TORUS_RING, TORUS_TUBE),
        Shape::Ring => ring(segments, rings, RING_RING, RING_TUBE),
        Shape::Blob => blob(detail.subdivisions()),
        Shape::Prism => prism(),
        Shape::Rounded => rounded(detail.bevel()),
    }
}

/// The torus's ring and tube radii: 0.5 across and 0.3 thick.
const TORUS_RING: f32 = 0.35;
const TORUS_TUBE: f32 = 0.15;
/// The ring's: 0.5 across and 0.08 thick.
const RING_RING: f32 = 0.46;
const RING_TUBE: f32 = 0.04;

/// A tube of radius `tube` swept around a circle of radius `radius`, in
/// `segments` sides round the circle and `steps` round the tube.
fn ring(segments: usize, steps: usize, radius: f32, tube: f32) -> MeshData {
    lathe(
        segments,
        &(0..=steps)
            .map(|i| {
                let t = i as f32 / steps as f32 * TAU;
                let (s, c) = t.sin_cos();
                [radius + tube * s, tube * c, s, c]
            })
            .collect::<Vec<_>>(),
    )
}
/// A lumpy ball no more than 0.5 from the centre anywhere, its icosahedron
/// split `subdivisions` times.
fn blob(subdivisions: usize) -> MeshData {
    let t = (1.0 + 5f32.sqrt()) / 2.0;
    let mut points: Vec<Vec3> = [
        [-1.0, t, 0.0],
        [1.0, t, 0.0],
        [-1.0, -t, 0.0],
        [1.0, -t, 0.0],
        [0.0, -1.0, t],
        [0.0, 1.0, t],
        [0.0, -1.0, -t],
        [0.0, 1.0, -t],
        [t, 0.0, -1.0],
        [t, 0.0, 1.0],
        [-t, 0.0, -1.0],
        [-t, 0.0, 1.0],
    ]
    .map(|p| Vec3::from(p).normalize())
    .to_vec();
    let mut faces: Vec<[u16; 3]> = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    for _ in 0..subdivisions {
        let mut middles: BTreeMap<(u16, u16), u16> = BTreeMap::new();
        let mut middle = |a: u16, b: u16, points: &mut Vec<Vec3>| {
            *middles.entry((a.min(b), a.max(b))).or_insert_with(|| {
                let p = (points[a as usize] + points[b as usize]).normalize();
                points.push(p);
                (points.len() - 1) as u16
            })
        };
        faces = faces
            .into_iter()
            .flat_map(|[a, b, c]| {
                let ab = middle(a, b, &mut points);
                let bc = middle(b, c, &mut points);
                let ca = middle(c, a, &mut points);
                [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
            })
            .collect();
    }
    let lumps: [(Vec3, f32); 7] = [
        (Vec3::new(0.3, 0.9, 0.2), 0.16),
        (Vec3::new(-0.8, 0.3, 0.4), 0.12),
        (Vec3::new(0.7, -0.1, -0.6), 0.13),
        (Vec3::new(-0.2, 0.2, -0.95), 0.1),
        (Vec3::new(0.1, -0.9, 0.3), 0.08),
        (Vec3::new(0.9, 0.3, 0.5), 0.1),
        (Vec3::new(-0.6, -0.5, -0.3), 0.09),
    ];
    let radius = |d: Vec3| {
        let lumpy: f32 = lumps
            .iter()
            .map(|&(at, w)| w * d.dot(at.normalize()).max(0.0).powi(3))
            .sum();
        let ripple = 0.035 * (7.0 * d.x).sin() * (6.0 * d.y + 1.0).sin() * (8.0 * d.z + 2.0).sin();
        1.0 + lumpy + ripple
    };
    let mut points: Vec<Vec3> = points.into_iter().map(|d| d * radius(d)).collect();
    let far = points.iter().map(|p| p.length()).fold(0.0, f32::max);
    for p in &mut points {
        *p *= 0.5 / far;
    }
    let mut normals = vec![Vec3::ZERO; points.len()];
    for &[a, b, c] in &faces {
        let [pa, pb, pc] = [a, b, c].map(|i| points[i as usize]);
        let n = (pb - pa).cross(pc - pa);
        for i in [a, b, c] {
            normals[i as usize] += n;
        }
    }
    MeshData {
        vertices: points
            .iter()
            .zip(&normals)
            .map(|(p, n)| {
                let n = n.normalize_or(*p);
                vertex(p.to_array(), n.to_array())
            })
            .collect(),
        indices: faces.into_iter().flatten().collect(),
    }
}

/// A wedge: a triangle across X and Y, its base on y = -0.5 and its ridge
/// along Z at x = 0, y = 0.5, run along Z from -0.5 to 0.5.
fn prism() -> MeshData {
    let corners = [[-0.5f32, -0.5], [0.5, -0.5], [0.0, 0.5]];
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut quad = |q: [[f32; 3]; 4], n: [f32; 3], vertices: &mut Vec<Vertex>| {
        let base = vertices.len() as u16;
        for p in q {
            vertices.push(vertex(p, n));
        }
        indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
    };
    for i in 0..3 {
        let [ax, ay] = corners[i];
        let [bx, by] = corners[(i + 1) % 3];
        let n = Vec3::new(by - ay, ax - bx, 0.0).normalize();
        // Corners run counter-clockwise seen from +Z, so (dy, -dx) points out.
        quad(
            [[ax, ay, 0.5], [ax, ay, -0.5], [bx, by, -0.5], [bx, by, 0.5]],
            n.to_array(),
            &mut vertices,
        );
    }
    for (z, order) in [(0.5f32, [0usize, 1, 2]), (-0.5, [0, 2, 1])] {
        let base = vertices.len() as u16;
        for k in order {
            let [x, y] = corners[k];
            vertices.push(vertex([x, y, z], [0.0, 0.0, z * 2.0]));
        }
        indices.extend([base, base + 1, base + 2]);
    }
    MeshData { vertices, indices }
}

/// Points on a radius 0.5 arc from polar angle `from` to `to`, lifted by
/// `dy`. Polar angle 0 is straight up.
fn arc(from: f32, to: f32, steps: usize, dy: f32) -> Vec<[f32; 4]> {
    (0..=steps)
        .map(|i| {
            let t = from + (to - from) * i as f32 / steps as f32;
            let (s, c) = t.sin_cos();
            [0.5 * s, 0.5 * c + dy, s, c]
        })
        .collect()
}

/// Sweeps `profile` (radius, y, normal radial, normal y), ordered top to
/// bottom, around Y in `segments` sides. Repeating a point with a new
/// normal makes a crease.
fn lathe(segments: usize, profile: &[[f32; 4]]) -> MeshData {
    let mut vertices = Vec::with_capacity(profile.len() * (segments + 1));
    for &[r, y, nr, ny] in profile {
        for j in 0..=segments {
            let (s, c) = (j as f32 / segments as f32 * TAU).sin_cos();
            vertices.push(vertex([r * s, y, r * c], [nr * s, ny, nr * c]));
        }
    }
    let row = segments as u16 + 1;
    let mut indices = Vec::new();
    for k in 0..profile.len() as u16 - 1 {
        for j in 0..segments as u16 {
            let (a, b) = (k * row + j, k * row + j + 1);
            let (c, d) = (a + row, b + row);
            indices.extend([a, c, d, a, d, b]);
        }
    }
    MeshData { vertices, indices }
}

/// How far in from each face a rounded box's edges start to curve.
const ROUNDING: f32 = 0.18;

/// A box whose edges and corners are rounded over `ROUNDING`, each quarter
/// round in `steps` steps. Each face is a grid on the cube, every point
/// pushed out from the box `ROUNDING` smaller to `ROUNDING` from it, so
/// faces meet on shared points and normals.
fn rounded(steps: usize) -> MeshData {
    let inner = 0.5 - ROUNDING;
    // Spaced so the round turns by equal angles.
    let band: Vec<f32> = (0..=steps)
        .map(|i| {
            let t = (1.0 - i as f32 / steps as f32) * std::f32::consts::FRAC_PI_4;
            0.5 - ROUNDING * (1.0 - t.tan())
        })
        .collect();
    let mut along: Vec<f32> = band.iter().map(|&u| -u).collect();
    along.extend(band.iter().rev().copied());
    let n = along.len();
    let mut vertices = Vec::with_capacity(6 * n * n);
    let mut indices = Vec::with_capacity(6 * 6 * (n - 1) * (n - 1));
    for axis in 0..3 {
        for sign in [-1.0f32, 1.0] {
            let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
            let base = vertices.len() as u16;
            for &a in &along {
                for &b in &along {
                    let mut p = Vec3::ZERO;
                    p[axis] = 0.5 * sign;
                    p[u] = a;
                    p[v] = b;
                    let core = p.clamp(Vec3::splat(-inner), Vec3::splat(inner));
                    let out = (p - core).normalize();
                    vertices.push(vertex((core + out * ROUNDING).to_array(), out.to_array()));
                }
            }
            let row = n as u16;
            for i in 0..row - 1 {
                for j in 0..row - 1 {
                    let (a, b) = (base + i * row + j, base + i * row + j + 1);
                    let (c, d) = (a + row, b + row);
                    // u x v points along +axis, so a face on the minus
                    // side winds the other way.
                    if sign > 0.0 {
                        indices.extend([a, c, d, a, d, b]);
                    } else {
                        indices.extend([a, d, c, a, b, d]);
                    }
                }
            }
        }
    }
    MeshData { vertices, indices }
}

fn cube() -> MeshData {
    let mut vertices = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    for axis in 0..3 {
        for sign in [-1.0f32, 1.0] {
            let mut n = [0.0; 3];
            n[axis] = sign;
            // Two axes spanning the face, ordered so u x v points along n.
            let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
            let base = vertices.len() as u16;
            for (du, dv) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                let mut p = [0.0; 3];
                p[axis] = 0.5 * sign;
                p[u] = 0.5 * du * sign;
                p[v] = 0.5 * dv;
                vertices.push(vertex(p, n));
            }
            indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }
    MeshData { vertices, indices }
}

/// The land's surface in world space. Each cell is four triangles around
/// its centre, so the surface leans along neither diagonal.
pub fn terrain(t: &Terrain) -> MeshData {
    let n = t.side as isize;
    let (o, s) = (t.origin, t.step);
    let up = |dx: f32, dz: f32| Vec3::new(-dx, 1.0, -dz).normalize();
    let vertex = |p: Vec3, n: Vec3| {
        let [signed, unsigned] = road_distance(t, Vec2::new(p.x, p.z));
        [p.x, p.y, p.z, n.x, n.y, n.z, signed, unsigned, t.litter]
    };
    let mut vertices = Vec::with_capacity(t.side * t.side + (t.side - 1) * (t.side - 1));
    for z in 0..n {
        for x in 0..n {
            let dx = (t.at(x + 1, z) - t.at(x - 1, z)) / (2.0 * s);
            let dz = (t.at(x, z + 1) - t.at(x, z - 1)) / (2.0 * s);
            let p = Vec3::new(o.x + x as f32 * s, t.at(x, z), o.y + z as f32 * s);
            vertices.push(vertex(p, up(dx, dz)));
        }
    }
    let corner = |x: isize, z: isize| (z * n + x) as u16;
    let mut indices = Vec::with_capacity((t.side - 1) * (t.side - 1) * 12);
    for z in 0..n - 1 {
        for x in 0..n - 1 {
            let (a, b, c, d) = (
                t.at(x, z),
                t.at(x + 1, z),
                t.at(x + 1, z + 1),
                t.at(x, z + 1),
            );
            let mid = Vec3::new(
                o.x + (x as f32 + 0.5) * s,
                (a + b + c + d) / 4.0,
                o.y + (z as f32 + 0.5) * s,
            );
            let slope = up((b - a + c - d) / (2.0 * s), (d - a + c - b) / (2.0 * s));
            let m = vertices.len() as u16;
            vertices.push(vertex(mid, slope));
            let [a, b, c, d] = [
                corner(x, z),
                corner(x + 1, z),
                corner(x + 1, z + 1),
                corner(x, z + 1),
            ];
            indices.extend_from_slice(&[a, m, b, b, m, c, c, m, d, d, m, a]);
        }
    }
    MeshData { vertices, indices }
}

/// How far `p` lies from the nearest of `t`'s roads, in road half-widths:
/// signed by the side of that road's piece it lies on, then unsigned.
fn road_distance(t: &Terrain, p: Vec2) -> [f32; 2] {
    let half = t.road_width / 2.0;
    t.roads
        .iter()
        .map(|&[a, b]| {
            let ab = b - a;
            let along = ((p - a).dot(ab) / ab.length_squared().max(1e-6)).clamp(0.0, 1.0);
            let d = p.distance(a + ab * along) / half;
            [if ab.perp_dot(p - a) < 0.0 { -d } else { d }, d]
        })
        .min_by(|x, y| x[1].total_cmp(&y[1]))
        .unwrap_or([FAR, FAR])
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    fn pos(v: &Vertex) -> Vec3 {
        Vec3::from_slice(&v[..3])
    }

    #[test]
    fn land_measures_its_distance_from_the_road_in_half_widths_signed_by_side() {
        let t = Terrain {
            origin: Vec2::ZERO,
            step: 1.0,
            side: 2,
            heights: vec![0.0; 16],
            color: [0.0; 3],
            roads: vec![[Vec2::new(-10.0, 0.0), Vec2::new(10.0, 0.0)]],
            road_width: 4.0,
            litter: 0.0,
        };
        assert_eq!(road_distance(&t, Vec2::new(3.0, 0.0)), [0.0, 0.0]);
        assert_eq!(road_distance(&t, Vec2::new(3.0, 5.0)), [2.5, 2.5]);
        assert_eq!(road_distance(&t, Vec2::new(3.0, -5.0)), [-2.5, 2.5]);
        let past_the_end = road_distance(&t, Vec2::new(13.0, 4.0));
        assert!((past_the_end[1] - 2.5).abs() < 1e-6, "{past_the_end:?}");
        let bare = Terrain {
            roads: Vec::new(),
            ..t
        };
        assert!(road_distance(&bare, Vec2::ZERO)[1] >= FAR);
    }

    /// Back-face culling depends on it, and so does lighting.
    #[test]
    fn every_triangle_winds_counter_clockwise_seen_from_outside() {
        for (shape, detail) in every_mesh() {
            let m = build(shape, detail);
            let mut real = 0;
            for t in m.indices.chunks(3) {
                let [a, b, c] = [0, 1, 2].map(|i| pos(&m.vertices[t[i] as usize]));
                let face = (b - a).cross(c - a);
                // Lathe poles and creases leave slivers with no area.
                if face.length() < 1e-6 {
                    continue;
                }
                real += 1;
                let n: Vec3 = t
                    .iter()
                    .map(|&i| Vec3::from_slice(&m.vertices[i as usize][3..]))
                    .sum();
                assert!(face.dot(n) > 0.0, "{shape:?} {detail:?} triangle {t:?}");
            }
            assert!(real >= 8, "{shape:?} {detail:?}");
        }
    }

    #[test]
    fn unit_shapes_have_their_documented_extents() {
        for (shape, half) in [
            (Shape::Box, Vec3::splat(0.5)),
            (Shape::Cylinder, Vec3::splat(0.5)),
            (Shape::Sphere, Vec3::splat(0.5)),
            (Shape::Capsule, Vec3::new(0.5, 1.0, 0.5)),
            (Shape::Cone, Vec3::splat(0.5)),
            (Shape::Torus, Vec3::new(0.5, 0.15, 0.5)),
            (Shape::Ring, Vec3::new(0.5, 0.04, 0.5)),
            (Shape::Rounded, Vec3::splat(0.5)),
        ] {
            for detail in Detail::ALL {
                let m = build(shape, detail);
                let max = m.vertices.iter().map(pos).fold(Vec3::MIN, Vec3::max);
                let min = m.vertices.iter().map(pos).fold(Vec3::MAX, Vec3::min);
                assert!(
                    max.abs_diff_eq(half, 1e-5),
                    "{shape:?} {detail:?} max {max}"
                );
                assert!(
                    min.abs_diff_eq(-half, 1e-5),
                    "{shape:?} {detail:?} min {min}"
                );
                for v in &m.vertices {
                    assert!((Vec3::from_slice(&v[3..]).length() - 1.0).abs() < 1e-5);
                }
            }
        }
    }

    /// A coarse twin is what saves the triangles: each round shape's is
    /// under half of its fine mesh, a ball's under a fifth.
    #[test]
    fn a_coarse_shape_has_a_fraction_of_its_fine_triangles() {
        for shape in Shape::ALL {
            let [fine, coarse] = Detail::ALL.map(|d| build(shape, d).indices.len());
            match shape {
                Shape::Box | Shape::Prism => assert_eq!(fine, coarse, "{shape:?}"),
                Shape::Sphere => assert!(coarse * 5 < fine, "{shape:?} {coarse} of {fine}"),
                _ => assert!(coarse * 2 <= fine, "{shape:?} {coarse} of {fine}"),
            }
        }
    }

    /// Rounded edges, but flat faces: the middle of each face is flat and
    /// faces it, and an edge's middle leans half way between two faces.
    #[test]
    fn a_rounded_box_has_flat_faces_and_round_edges() {
        let m = build(Shape::Rounded, Detail::Fine);
        let at = |p: Vec3| {
            m.vertices
                .iter()
                .find(|v| pos(v).abs_diff_eq(p, 1e-4))
                .map(|v| Vec3::from_slice(&v[3..6]))
        };
        let inner = 0.5 - ROUNDING;
        let face = at(Vec3::new(0.5, inner, inner)).expect("a face point");
        assert!(face.abs_diff_eq(Vec3::X, 1e-5), "{face}");
        let r = ROUNDING * std::f32::consts::FRAC_1_SQRT_2;
        let edge = at(Vec3::new(inner + r, inner + r, inner)).expect("the edge's middle");
        assert!(
            edge.abs_diff_eq(Vec3::new(1.0, 1.0, 0.0).normalize(), 1e-4),
            "{edge}"
        );
    }

    fn every_mesh() -> impl Iterator<Item = (Shape, Detail)> {
        Shape::ALL
            .into_iter()
            .flat_map(|s| Detail::ALL.map(|d| (s, d)))
    }

    #[test]
    fn every_shape_lies_within_its_reach() {
        for (shape, detail) in every_mesh() {
            let far = build(shape, detail)
                .vertices
                .iter()
                .map(|v| pos(v).length())
                .fold(0.0, f32::max);
            assert!(
                far <= crate::draw::SHAPE_REACH + 1e-5,
                "{shape:?} {detail:?} {far}"
            );
        }
    }

    #[test]
    fn the_prism_rises_from_a_flat_base_to_a_ridge() {
        let m = build(Shape::Prism, Detail::Fine);
        let max = m.vertices.iter().map(pos).fold(Vec3::MIN, Vec3::max);
        let min = m.vertices.iter().map(pos).fold(Vec3::MAX, Vec3::min);
        assert!(max.abs_diff_eq(Vec3::splat(0.5), 1e-6), "max {max}");
        assert!(min.abs_diff_eq(Vec3::splat(-0.5), 1e-6), "min {min}");
        let top: Vec<Vec3> = m.vertices.iter().map(pos).filter(|p| p.y > 0.49).collect();
        assert!(top.iter().all(|p| p.x.abs() < 1e-6), "ridge {top:?}");
    }

    /// Foliage and rocks rely on it: no seams, no spikes, round enough to
    /// stand in for a sphere.
    #[test]
    fn the_blob_is_a_closed_lumpy_ball_within_the_unit_sphere() {
        let m = build(Shape::Blob, Detail::Fine);
        let radii: Vec<f32> = m.vertices.iter().map(|v| pos(v).length()).collect();
        let far = radii.iter().copied().fold(0.0, f32::max);
        let near = radii.iter().copied().fold(1.0, f32::min);
        assert!((far - 0.5).abs() < 1e-5, "far {far}");
        assert!(near > 0.35 && near < 0.48, "near {near}: lumpy but whole");
        let mut edges = BTreeMap::new();
        for t in m.indices.chunks(3) {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                *edges.entry((a.min(b), a.max(b))).or_insert(0) += 1;
            }
        }
        assert!(
            edges.values().all(|&n| n == 2),
            "every edge joins two faces"
        );
        assert!(m.vertices.len() < u16::MAX as usize);
    }
}

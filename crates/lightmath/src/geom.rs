//! Plane and space vectors. The ground plane is `Vec2 { x, y }`, which the
//! renderer maps to world `(x, 0, y)` with Y up.
//!
//! Every float that crosses the wire is one of these types or goes through
//! `finite`, so decode rejects NaN and infinity at the leaf.

use std::ops::{Add, Mul, Neg, Sub};

use serde::{Deserialize, Deserializer, Serialize};

#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize)]
pub struct Vec2 {
    pub x: f32,
    pub y: f32,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

fn non_finite<E: serde::de::Error>() -> E {
    E::custom("non-finite float")
}

/// `#[serde(deserialize_with = "finite")]` for a bare `f32` field.
pub fn finite<'de, D: Deserializer<'de>>(d: D) -> Result<f32, D::Error> {
    let v = f32::deserialize(d)?;
    if v.is_finite() {
        Ok(v)
    } else {
        Err(non_finite())
    }
}

#[derive(Deserialize)]
#[serde(rename = "Vec2")]
struct RawVec2 {
    x: f32,
    y: f32,
}

#[derive(Deserialize)]
#[serde(rename = "Vec3")]
struct RawVec3 {
    x: f32,
    y: f32,
    z: f32,
}

impl<'de> Deserialize<'de> for Vec2 {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let RawVec2 { x, y } = RawVec2::deserialize(d)?;
        if x.is_finite() && y.is_finite() {
            Ok(Vec2 { x, y })
        } else {
            Err(non_finite())
        }
    }
}

impl<'de> Deserialize<'de> for Vec3 {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let RawVec3 { x, y, z } = RawVec3::deserialize(d)?;
        if x.is_finite() && y.is_finite() && z.is_finite() {
            Ok(Vec3 { x, y, z })
        } else {
            Err(non_finite())
        }
    }
}

impl Vec2 {
    pub const ZERO: Vec2 = Vec2 { x: 0.0, y: 0.0 };

    pub const fn new(x: f32, y: f32) -> Vec2 {
        Vec2 { x, y }
    }

    pub fn dot(self, o: Vec2) -> f32 {
        self.x * o.x + self.y * o.y
    }

    pub fn length(self) -> f32 {
        self.dot(self).sqrt()
    }

    pub fn distance(self, o: Vec2) -> f32 {
        (self - o).length()
    }

    pub fn abs(self) -> Vec2 {
        Vec2::new(self.x.abs(), self.y.abs())
    }

    /// Zero stays zero.
    pub fn normalize_or_zero(self) -> Vec2 {
        let len = self.length();
        if len > 0.0 {
            self * (1.0 / len)
        } else {
            Vec2::ZERO
        }
    }

    pub fn lerp(self, o: Vec2, t: f32) -> Vec2 {
        self + (o - self) * t
    }

    pub fn clamp(self, min: Vec2, max: Vec2) -> Vec2 {
        Vec2::new(self.x.clamp(min.x, max.x), self.y.clamp(min.y, max.y))
    }
}

impl Add for Vec2 {
    type Output = Vec2;
    fn add(self, o: Vec2) -> Vec2 {
        Vec2::new(self.x + o.x, self.y + o.y)
    }
}

impl Sub for Vec2 {
    type Output = Vec2;
    fn sub(self, o: Vec2) -> Vec2 {
        Vec2::new(self.x - o.x, self.y - o.y)
    }
}

impl Mul<f32> for Vec2 {
    type Output = Vec2;
    fn mul(self, s: f32) -> Vec2 {
        Vec2::new(self.x * s, self.y * s)
    }
}

impl Neg for Vec2 {
    type Output = Vec2;
    fn neg(self) -> Vec2 {
        Vec2::new(-self.x, -self.y)
    }
}

impl Vec3 {
    pub const fn new(x: f32, y: f32, z: f32) -> Vec3 {
        Vec3 { x, y, z }
    }
}

/// Forward on the ground plane for `yaw` radians about +Y. Yaw 0 faces +y
/// (world +Z), yaw π/2 faces +x.
pub fn facing(yaw: f32) -> Vec2 {
    Vec2::new(yaw.sin(), yaw.cos())
}

/// Strafe-right for `yaw`, which is `facing × up` in world space.
pub fn right(yaw: f32) -> Vec2 {
    Vec2::new(-yaw.cos(), yaw.sin())
}

/// The yaw whose `facing` points along `dir`.
pub fn yaw_toward(dir: Vec2) -> f32 {
    dir.x.atan2(dir.y)
}

#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Aabb2 {
    pub min: Vec2,
    pub max: Vec2,
}

impl Aabb2 {
    pub fn centered(center: Vec2, half: Vec2) -> Aabb2 {
        Aabb2 {
            min: center - half,
            max: center + half,
        }
    }

    pub fn center(&self) -> Vec2 {
        (self.min + self.max) * 0.5
    }

    pub fn contains(&self, p: Vec2) -> bool {
        p.x >= self.min.x && p.x <= self.max.x && p.y >= self.min.y && p.y <= self.max.y
    }

    pub fn grow(&self, by: f32) -> Aabb2 {
        Aabb2 {
            min: self.min - Vec2::new(by, by),
            max: self.max + Vec2::new(by, by),
        }
    }

    pub fn overlaps(&self, o: &Aabb2) -> bool {
        self.min.x < o.max.x && o.min.x < self.max.x && self.min.y < o.max.y && o.min.y < self.max.y
    }
}

/// A solid's shape on the ground plane.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Footprint {
    Aabb(Aabb2),
    Circle {
        center: Vec2,
        #[serde(deserialize_with = "finite")]
        radius: f32,
    },
    /// A capsule: every point within `radius` of the segment `a`..`b`.
    /// Walls are rows of these, overlapping, so bodies slide along them
    /// instead of catching between posts.
    Segment {
        a: Vec2,
        b: Vec2,
        #[serde(deserialize_with = "finite")]
        radius: f32,
    },
}

/// The point of segment `a`..`b` nearest `p`.
fn nearest_on(a: Vec2, b: Vec2, p: Vec2) -> Vec2 {
    let ab = b - a;
    let len2 = ab.dot(ab);
    if len2 <= 0.0 {
        return a;
    }
    a + ab * ((p - a).dot(ab) / len2).clamp(0.0, 1.0)
}

impl Footprint {
    /// The point of the footprint closest to `p`. `p` itself when inside.
    pub fn closest(&self, p: Vec2) -> Vec2 {
        match *self {
            Footprint::Aabb(b) => p.clamp(b.min, b.max),
            Footprint::Circle { center, radius } => {
                let d = p - center;
                if d.length() <= radius {
                    p
                } else {
                    center + d.normalize_or_zero() * radius
                }
            }
            Footprint::Segment { a, b, radius } => Footprint::Circle {
                center: nearest_on(a, b, p),
                radius,
            }
            .closest(p),
        }
    }

    /// Distance from `p` to the footprint, 0 inside.
    pub fn distance(&self, p: Vec2) -> f32 {
        p.distance(self.closest(p))
    }

    /// The point nearest `p` that is at least `by` from the footprint:
    /// `p` itself when already that far.
    pub fn clear(&self, p: Vec2, by: f32) -> Vec2 {
        if let Footprint::Segment { a, b, radius } = *self {
            let q = nearest_on(a, b, p);
            let d = p - q;
            let dist = d.length();
            let reach = radius + by;
            if dist >= reach {
                return p;
            }
            let side = if dist > 0.0 {
                d * (1.0 / dist)
            } else {
                let t = (b - a).normalize_or_zero();
                Vec2::new(-t.y, t.x)
            };
            return q + side * reach;
        }
        let q = self.closest(p);
        let d = p - q;
        let dist = d.length();
        if dist >= by {
            return p;
        }
        if dist > 0.0 {
            return q + d * (by / dist);
        }
        match *self {
            Footprint::Aabb(b) => [
                (p.x - b.min.x, Vec2::new(b.min.x - by, p.y)),
                (b.max.x - p.x, Vec2::new(b.max.x + by, p.y)),
                (p.y - b.min.y, Vec2::new(p.x, b.min.y - by)),
                (b.max.y - p.y, Vec2::new(p.x, b.max.y + by)),
            ]
            .into_iter()
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map_or(p, |(_, out)| out),
            Footprint::Circle { center, radius } => {
                let dir = (p - center).normalize_or_zero();
                let dir = if dir == Vec2::ZERO {
                    Vec2::new(1.0, 0.0)
                } else {
                    dir
                };
                center + dir * (radius + by)
            }
            // Handled above, before `closest`.
            Footprint::Segment { .. } => p,
        }
    }

    pub fn bounds(&self) -> Aabb2 {
        match *self {
            Footprint::Aabb(b) => b,
            Footprint::Circle { center, radius } => {
                Aabb2::centered(center, Vec2::new(radius, radius))
            }
            Footprint::Segment { a, b, radius } => Aabb2 {
                min: Vec2::new(a.x.min(b.x) - radius, a.y.min(b.y) - radius),
                max: Vec2::new(a.x.max(b.x) + radius, a.y.max(b.y) + radius),
            },
        }
    }

    /// The parameter range `(enter, exit)` over which the line `p + d * t`
    /// is strictly inside the footprint, or `None` if it misses or grazes.
    pub fn line_span(&self, p: Vec2, d: Vec2) -> Option<(f32, f32)> {
        match *self {
            Footprint::Aabb(b) => {
                let all = (f32::NEG_INFINITY, f32::INFINITY);
                let span = clip(all, p.x, d.x, b.min.x, b.max.x)?;
                clip(span, p.y, d.y, b.min.y, b.max.y)
            }
            Footprint::Circle { center, radius } => {
                let m = p - center;
                let (a, b, c) = (d.dot(d), 2.0 * m.dot(d), m.dot(m) - radius * radius);
                if a == 0.0 {
                    return (c < 0.0).then_some((f32::NEG_INFINITY, f32::INFINITY));
                }
                let disc = b * b - 4.0 * a * c;
                if disc <= 0.0 {
                    return None;
                }
                let root = disc.sqrt();
                Some(((-b - root) / (2.0 * a), (-b + root) / (2.0 * a)))
            }
            // Near enough for sight lines: three circles along the capsule.
            Footprint::Segment { a, b, radius } => [a, a.lerp(b, 0.5), b]
                .into_iter()
                .filter_map(|center| Footprint::Circle { center, radius }.line_span(p, d))
                .reduce(|x, y| (x.0.min(y.0), x.1.max(y.1))),
        }
    }
}

/// Narrows `span` to where `p + d * t` lies strictly inside `lo..hi`.
pub fn clip(span: (f32, f32), p: f32, d: f32, lo: f32, hi: f32) -> Option<(f32, f32)> {
    if d == 0.0 {
        return (p > lo && p < hi).then_some(span);
    }
    let (a, b) = ((lo - p) / d, (hi - p) / d);
    let (n, f) = if a < b { (a, b) } else { (b, a) };
    let span = (span.0.max(n), span.1.min(f));
    (span.0 < span.1).then_some(span)
}

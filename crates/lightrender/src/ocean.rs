//! The open sea a game may have in place of the ground: waves, ripples,
//! foam, a hull that keeps the water out, and the shape of a fish under it.
//! What draws it is `render/ocean.rs` and `ocean.wgsl`; the waves are here
//! too, so a game can float things on the very surface that is drawn.

use std::f32::consts::TAU;

use glam::{Vec2, Vec3};

/// One train of waves, as deep water carries it: longer ones run faster.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Wave {
    /// The way it runs over the ground plane (x, z). Need not be unit.
    pub way: Vec2,
    /// Metres from crest to crest.
    pub length: f32,
    /// Metres from rest to crest.
    pub amplitude: f32,
    /// How far crests gather and sharpen, 0 for a sine. Over a whole sea,
    /// the sum of `gather * amplitude * TAU / length` must stay under 1.
    pub gather: f32,
    /// Where in its swing it begins, in radians.
    pub phase: f32,
}

/// The most waves, and the most rings, an ocean draws.
pub const MAX_WAVES: usize = 12;
pub const MAX_RINGS: usize = 4;

/// Gravity, in metres a second squared.
const G: f32 = 9.81;

/// Waves this many of their lengths from the eye lie flat, at a mesh of
/// `Detail::FINE`: past it the mesh is too coarse to carry them.
const REACH: f32 = 18.0;

impl Wave {
    /// Its direction times its wavenumber.
    pub(crate) fn k(&self) -> Vec2 {
        self.way.normalize_or(Vec2::X) * (TAU / self.length.max(0.1))
    }

    /// Its phase at `seconds`, less whole turns.
    pub(crate) fn turned(&self, seconds: f64) -> f32 {
        let w = f64::from(G * TAU / self.length.max(0.1)).sqrt();
        (f64::from(self.phase) - w * seconds).rem_euclid(std::f64::consts::TAU) as f32
    }
}

/// How finely the sea is drawn.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Detail {
    /// Vertices across the fan of sea ahead of the eye.
    pub across: u16,
    /// Rings of vertices out to the horizon.
    pub out: u16,
    /// Octaves of ripples, up to 6. Under 4, clouds are not mirrored.
    pub ripples: u8,
}

impl Detail {
    pub const FINE: Detail = Detail {
        across: 220,
        out: 260,
        ripples: 6,
    };
    /// For a television's own browser.
    pub const COARSE: Detail = Detail {
        across: 110,
        out: 130,
        ripples: 3,
    };
}

/// What keeps the water out: a boat's outline at its waterline. Its half
/// width a share `s` of the way from its middle to its bow is
/// `half.x * (1 - s^2.4)`, and to its stern `half.x * (1 - 0.12 * s^2)`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Hull {
    pub center: Vec2,
    /// The way its bow points: 0 is +Z.
    pub yaw: f32,
    /// Half its width, then half its length, in metres.
    pub half: Vec2,
}

/// A fish seen as a dark shape through the water over it.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Shade {
    pub at: Vec3,
    pub yaw: f32,
    pub length: f32,
}

/// A ring spreading from where something broke the surface.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Ring {
    pub center: Vec2,
    /// Seconds since.
    pub age: f32,
    /// 1 is a big splash.
    pub strength: f32,
}

/// A sea. Its colours are linear.
#[derive(Clone, Debug, PartialEq)]
pub struct Ocean {
    /// The first `MAX_WAVES` count.
    pub waves: Vec<Wave>,
    /// Its colour looking down into it, and of the light that comes back
    /// out through its crests.
    pub deep: [f32; 3],
    pub glow: [f32; 3],
    /// How rough its ripples are: 1 is a light breeze.
    pub ripple: f32,
    /// How readily crests turn to foam, 0 to 1.
    pub foam: f32,
    /// How much of the sky is cloud, 0 to 1.
    pub cloud: f32,
    pub detail: Detail,
    pub hull: Option<Hull>,
    pub shade: Option<Shade>,
    /// The first `MAX_RINGS` count.
    pub rings: Vec<Ring>,
    /// The clock its waves run by. `f64`, so an hour in they run as true.
    pub seconds: f64,
}

impl Ocean {
    fn drawn(&self) -> impl Iterator<Item = &Wave> {
        self.waves.iter().take(MAX_WAVES)
    }

    /// Where the point resting at `p` has been carried, from rest.
    fn moved(&self, p: Vec2) -> Vec3 {
        self.drawn().fold(Vec3::ZERO, |sum, w| {
            let k = w.k();
            let (sin, cos) = (k.dot(p) + w.turned(self.seconds)).sin_cos();
            let way = k.normalize_or_zero() * (w.gather * w.amplitude * cos);
            sum + Vec3::new(way.x, w.amplitude * sin, way.y)
        })
    }

    /// The surface's height over `p` on the ground plane, without ripples,
    /// as it is drawn near the eye: waves flatten with distance, the
    /// shortest first.
    pub fn height(&self, p: Vec2) -> f32 {
        // Which point at rest has been carried over `p`: near enough after
        // a few guesses, as crests never fold.
        let mut rest = p;
        for _ in 0..5 {
            let m = self.moved(rest);
            rest = p - Vec2::new(m.x, m.z);
        }
        self.moved(rest).y
    }

    /// Which way the surface over `p` faces, taken over `span` metres.
    pub fn normal(&self, p: Vec2, span: f32) -> Vec3 {
        let e = span.max(0.01) / 2.0;
        let dx = self.height(p + Vec2::X * e) - self.height(p - Vec2::X * e);
        let dz = self.height(p + Vec2::Y * e) - self.height(p - Vec2::Y * e);
        Vec3::new(-dx, 2.0 * e, -dz).normalize()
    }

    /// How far off wave `w` lies flat, in metres.
    pub(crate) fn reach(&self, w: &Wave) -> f32 {
        let coarse = f32::from(Detail::FINE.across) / f32::from(self.detail.across.max(2));
        w.length * REACH / coarse.max(1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sea(waves: Vec<Wave>) -> Ocean {
        Ocean {
            waves,
            deep: [0.0; 3],
            glow: [0.0; 3],
            ripple: 1.0,
            foam: 0.0,
            cloud: 0.0,
            detail: Detail::FINE,
            hull: None,
            shade: None,
            rings: Vec::new(),
            seconds: 0.0,
        }
    }

    #[test]
    fn a_long_wave_runs_the_way_it_points_at_deep_water_speed() {
        let wave = Wave {
            way: Vec2::X,
            length: 20.0,
            amplitude: 0.5,
            gather: 0.0,
            phase: 0.0,
        };
        let mut s = sea(vec![wave]);
        let before = s.height(Vec2::new(3.0, 7.0));
        s.seconds = 2.0;
        let speed = (G * 20.0 / TAU).sqrt();
        let after = s.height(Vec2::new(3.0 + 2.0 * speed, 7.0));
        assert!((before - after).abs() < 1e-3, "{before} {after}");
    }

    #[test]
    fn gathered_crests_are_sharper_than_troughs_but_no_higher() {
        let wave = Wave {
            way: Vec2::X,
            length: 10.0,
            amplitude: 0.5,
            gather: 1.5,
            phase: 0.0,
        };
        let s = sea(vec![wave]);
        let heights: Vec<f32> = (0..1000)
            .map(|i| s.height(Vec2::new(i as f32 * 0.01, 0.0)))
            .collect();
        let high = heights.iter().filter(|h| **h > 0.0).count();
        assert!(high < 450, "{high} of 1000 above rest");
        assert!(heights.iter().all(|h| h.abs() <= 0.5001));
    }
}

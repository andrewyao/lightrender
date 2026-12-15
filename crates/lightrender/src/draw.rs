//! What a frame draws, in terms that know nothing about the game.
//!
//! Y is up and the ground is the plane y = 0. A yaw is radians about +Y;
//! yaw 0 faces +Z and `facing(yaw)` gives the direction. Colours are sRGB in
//! [0, 1], the way a colour picker shows them.

use glam::{Mat4, Quat, Vec2, Vec3};

use crate::figure::Figure;
use crate::model::Placed;

/// A unit mesh centred on the origin. Every shape but the capsule fits the
/// cube [-0.5, 0.5]^3, so a model matrix scaling by `size` makes a shape
/// `size` across.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Shape {
    Box,
    /// Axis along Y, radius 0.5, height 1.
    Cylinder,
    /// Axis along Y, radius 0.5, a straight section of 1 and a hemisphere at
    /// each end: 2 tall in all.
    Capsule,
    /// Radius 0.5.
    Sphere,
    /// Axis along Y: a base of radius 0.5 at y = -0.5, the tip at 0.5.
    Cone,
    /// A ring about Y, 0.5 across and 0.3 thick: half as tall as the
    /// others, so a size scales it to `size.y * 0.3` thick.
    Torus,
    /// A thin ring about Y, 0.5 across and 0.08 thick: a hoop, a rim.
    Ring,
    /// A lumpy ball at most 0.5 from its centre: foliage, rocks, dough.
    Blob,
    /// A wedge: a flat base on y = -0.5 rising to a ridge along Z at the
    /// top. Blades, cheese, roofs.
    Prism,
    /// A box with its edges and corners rounded: cushions, toys, a
    /// cartoon sofa. Its rounding stretches with its size.
    Rounded,
}

impl Shape {
    pub const ALL: [Shape; 10] = [
        Shape::Box,
        Shape::Cylinder,
        Shape::Capsule,
        Shape::Sphere,
        Shape::Cone,
        Shape::Torus,
        Shape::Ring,
        Shape::Blob,
        Shape::Prism,
        Shape::Rounded,
    ];
}

/// The pattern a surface shows over its colour. Patterns are generated in
/// the shader at a fixed physical scale, so a wider prop shows more bricks
/// rather than bigger ones.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default)]
pub enum Material {
    #[default]
    Plain,
    Wood,
    Brick,
    Plaster,
    Concrete,
    Asphalt,
    Tile,
    Grass,
    Foliage,
    Fabric,
    Metal,
    Water,
    /// Lit from within: unshaded, casts no shadow, barely fogged.
    Glow,
    /// A tree's: fissured, running along the shape's Y.
    Bark,
    /// Mottled rock, flecked and veined.
    Stone,
    /// Dark forged metal split by cracks that glow like lava.
    Ember,
    /// The land: grass, or snow where its colour is pale, turning to rock
    /// where it is steep.
    Terrain,
}

impl Material {
    /// The id the shader switches on.
    pub(crate) fn id(self) -> f32 {
        f32::from(self as u8)
    }
}

/// The shader numbers an instance's material and its surface slot as one
/// id: the material's, plus `CUSTOM_BASE` times one more than the slot. The
/// built-in ids all lie below it.
pub(crate) const CUSTOM_BASE: u16 = 32;

/// One opaque, lit shape.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Instance {
    pub shape: Shape,
    /// Rotation, scale, and translation only: no shear. Normals rely on it.
    pub model: Mat4,
    pub color: [f32; 3],
    pub material: Material,
    /// The game's own surface that draws it, by slot: the `custom_surface`
    /// it installs (`Assets::surfaces`) colours it, and `material` gives
    /// the grain and the light over that colour. `None` draws `material`
    /// alone, as does any slot when the game installs no surfaces.
    pub surface: Option<u8>,
}

impl Instance {
    /// A plain `shape` scaled to `size`, turned by `yaw`, centred on
    /// `center`.
    pub fn new(shape: Shape, center: Vec3, size: Vec3, yaw: f32, color: [f32; 3]) -> Instance {
        Instance {
            shape,
            model: Mat4::from_scale_rotation_translation(size, Quat::from_rotation_y(yaw), center),
            color,
            material: Material::Plain,
            surface: None,
        }
    }

    pub fn with_material(self, material: Material) -> Instance {
        Instance { material, ..self }
    }

    /// Drawn by the game's surface in `slot` (see `surface`).
    pub fn with_surface(self, slot: u8) -> Instance {
        Instance {
            surface: Some(slot),
            ..self
        }
    }

    /// The id the shader switches on: its material's, and its surface's if
    /// it has one (see `CUSTOM_BASE`).
    pub(crate) fn shader_id(&self) -> f32 {
        let custom = self
            .surface
            .map_or(0, |slot| CUSTOM_BASE * (u16::from(slot) + 1));
        f32::from(u16::from(self.material as u8) + custom)
    }

    /// Whether fog hides it and its shadow, so drawing it changes nothing.
    /// Glow shows through fog, so it is never hidden.
    pub fn hidden_by_fog(&self, cut: &FogCut) -> bool {
        if self.material == Material::Glow {
            return false;
        }
        let (center, reach) = self.bound();
        cut.hides(center, reach)
    }

    /// A sphere that holds it.
    pub(crate) fn bound(&self) -> (Vec3, f32) {
        let stretch = self
            .model
            .x_axis
            .truncate()
            .length()
            .max(self.model.y_axis.truncate().length())
            .max(self.model.z_axis.truncate().length());
        (self.model.w_axis.truncate(), SHAPE_REACH * stretch)
    }
}

/// What fog hides from an eye: a thing wholly past the fog's end, where fog
/// paints a surface the sky behind it, whose shadow cannot reach back in
/// either.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FogCut {
    pub eye: Vec3,
    pub end: f32,
    /// How far a shadow stretches along the ground per metre of height.
    pub lean: f32,
}

impl FogCut {
    /// Whether everything within `reach` of `center`, and the shadow it
    /// throws, lies past the fog's end.
    pub fn hides(&self, center: Vec3, reach: f32) -> bool {
        let top = (center.y + reach).max(0.0);
        center.distance(self.eye) - reach - top * self.lean > self.end
    }
}

/// No point of a unit `Shape` lies farther than this from its origin: the
/// capsule's tips are the farthest.
pub const SHAPE_REACH: f32 = 1.0;

/// A translucent fan lying on the ground, such as a reach or a cone of sight.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Wedge {
    /// The apex. The fan lies in the horizontal plane through it.
    pub center: Vec3,
    /// The direction the fan opens toward.
    pub yaw: f32,
    /// Radians either side of `yaw`.
    pub half_angle: f32,
    pub radius: f32,
    /// sRGB with straight alpha.
    pub color: [f32; 4],
}

/// A see-through triangle of cloth or the like, both faces shown. Like a
/// wedge it keeps its colour, fogged but unlit, and hides nothing behind
/// it from the depth test.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Veil {
    pub corners: [Vec3; 3],
    /// sRGB with straight alpha.
    pub color: [f32; 4],
}

/// A look laid over a scene's light, before tone mapping: how a map is
/// colour graded. `Grade::NONE` leaves the light as it is.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Grade {
    /// Multiplies each channel: exposure and white balance.
    pub gain: [f32; 3],
    /// 1 keeps colour as it is, 0 turns it grey, above 1 deepens it.
    pub saturation: f32,
    /// Steepness about mid-grey: 1 keeps it, above 1 darkens shade and
    /// brightens light.
    pub contrast: f32,
    /// Multiplies the darkest tones, fading out by mid-grey: a tint for
    /// shade alone.
    pub shadows: [f32; 3],
    /// How far the screen's corners darken, 0 to 1.
    pub vignette: f32,
    /// Film grain, as a fraction of each pixel's brightness.
    pub grain: f32,
    /// Light round a figure's silhouette, strongest on its side away from
    /// the sun: linear colour, then strength.
    pub rim: [f32; 4],
    /// Bloom over the usual, as a share of the final image.
    pub bloom: f32,
}

impl Grade {
    pub const NONE: Grade = Grade {
        gain: [1.0; 3],
        saturation: 1.0,
        contrast: 1.0,
        shadows: [1.0; 3],
        vignette: 0.0,
        grain: 0.0,
        rim: [0.0; 4],
        bloom: 0.0,
    };

    /// A dramatic moment: warm light over teal shade, deeper contrast,
    /// darkened corners, and a cool rim cutting figures from the ground.
    pub const CINEMATIC: Grade = Grade {
        gain: [0.95, 0.88, 0.8],
        saturation: 0.85,
        contrast: 1.25,
        shadows: [0.8, 0.92, 1.05],
        vignette: 0.6,
        grain: 0.03,
        rim: [0.7, 0.85, 1.0, 1.4],
        bloom: 0.1,
    };

    /// `a` at 0, `b` at 1, so a look can fade in.
    pub fn lerp(a: &Grade, b: &Grade, t: f32) -> Grade {
        let f = |x: f32, y: f32| x + (y - x) * t;
        let f3 = |x: [f32; 3], y: [f32; 3]| [f(x[0], y[0]), f(x[1], y[1]), f(x[2], y[2])];
        Grade {
            gain: f3(a.gain, b.gain),
            saturation: f(a.saturation, b.saturation),
            contrast: f(a.contrast, b.contrast),
            shadows: f3(a.shadows, b.shadows),
            vignette: f(a.vignette, b.vignette),
            grain: f(a.grain, b.grain),
            rim: [0, 1, 2, 3].map(|i| f(a.rim[i], b.rim[i])),
            bloom: f(a.bloom, b.bloom),
        }
    }

    /// As the shaders take it: gain and saturation, the shadow tint and
    /// contrast, the rim, then vignette and grain.
    pub(crate) fn packed(&self) -> [[f32; 4]; 4] {
        let [r, g, b] = self.gain;
        let [sr, sg, sb] = self.shadows;
        [
            [r, g, b, self.saturation],
            [sr, sg, sb, self.contrast],
            self.rim,
            [self.vignette, self.grain, 0.0, 0.0],
        ]
    }
}

impl Default for Grade {
    fn default() -> Grade {
        Grade::NONE
    }
}

/// Sky, ground, sun, fog, and the grade over it all.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Environment {
    /// The clear colour and the colour fog fades toward.
    pub sky: [f32; 3],
    pub ground: [f32; 3],
    /// Toward the sun. Need not be unit length.
    pub sun: Vec3,
    /// The sun's light, linear: its hue and how much of it there is.
    pub sun_color: [f32; 3],
    /// What the sky turns toward at the horizon, linear, then how far.
    pub haze: [f32; 4],
    pub ground_material: Material,
    /// Fog starts at the first distance from the eye and is total at the
    /// second.
    pub fog: [f32; 2],
    pub grade: Grade,
    /// How many metres one world unit stands for. Material patterns are
    /// drawn at real size, so a world built at toy scale (10 units to the
    /// metre: 0.1) still shows bricks a brick across, not a pixel.
    pub metres_per_unit: f32,
}

impl Default for Environment {
    fn default() -> Environment {
        Environment {
            sky: [0.62, 0.78, 0.92],
            ground: [0.42, 0.6, 0.32],
            sun: Vec3::new(0.45, 1.0, 0.3),
            sun_color: [1.0, 0.94, 0.84],
            haze: [1.0, 0.98, 0.95, 0.25],
            ground_material: Material::Plain,
            fog: [25.0, 90.0],
            grade: Grade::NONE,
            metres_per_unit: 1.0,
        }
    }
}

impl Environment {
    /// Where fog becomes total, kept past where it starts.
    pub fn fog_end(&self) -> f32 {
        self.fog[1].max(self.fog[0] + 1e-3)
    }

    /// What fog hides from `eye`.
    pub fn fog_cut(&self, eye: Vec3) -> FogCut {
        let sun = self.sun.normalize_or(Vec3::Y);
        // A sun at or under the horizon throws shadows without end; past a
        // thousand to one, nothing far is ever left out anyway.
        let lean = Vec2::new(sun.x, sun.z).length() / sun.y.max(1e-3);
        FogCut {
            eye,
            end: self.fog_end(),
            lean,
        }
    }
}

/// Light thrown from a point, such as a forged blade's glowing cracks. It
/// casts no shadow.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PointLight {
    pub pos: Vec3,
    /// Nothing past this distance is lit.
    pub radius: f32,
    pub color: [f32; 3],
    /// Scene light at the source, as a multiple of `color`.
    pub intensity: f32,
}

/// The most point lights a frame draws: those nearest the eye.
pub const MAX_LIGHTS: usize = 4;

/// A patch of land for `Renderer::set_terrain`: `side` by `side` heights,
/// `step` metres apart, the first at `origin` on the ground plane (x, z).
/// `heights` runs row by row along z, with one more ring of samples around
/// the patch, `side + 2` to a row: the land just past its edges, so its
/// slope there matches its neighbours'. `roads` are the centrelines, end to
/// end, of the straight pieces of road `road_width` wide near enough to
/// show on it: the land paints them into itself. `litter`, 0 to 1, is how
/// thickly fallen leaves lie on it.
#[derive(Clone, Debug, PartialEq)]
pub struct Terrain {
    pub origin: Vec2,
    pub step: f32,
    pub side: usize,
    pub heights: Vec<f32>,
    pub color: [f32; 3],
    pub roads: Vec<[Vec2; 2]>,
    pub road_width: f32,
    pub litter: f32,
}

impl Terrain {
    /// The height at sample `(x, z)`, from -1 to `side` along each.
    pub(crate) fn at(&self, x: isize, z: isize) -> f32 {
        let ring = self.side as isize + 2;
        self.heights[((z + 1) * ring + x + 1) as usize]
    }

    /// The height at `p` on the ground plane, bilinear between samples, if
    /// the patch covers it.
    pub(crate) fn height(&self, p: Vec2) -> Option<f32> {
        let g = (p - self.origin) / self.step;
        let last = (self.side - 1) as f32;
        if !(0.0..=last).contains(&g.x) || !(0.0..=last).contains(&g.y) {
            return None;
        }
        let (x, z) = (g.x.floor().min(last - 1.0), g.y.floor().min(last - 1.0));
        let (fx, fz) = (g.x - x, g.y - z);
        let (x, z) = (x as isize, z as isize);
        let top = self.at(x, z) + (self.at(x + 1, z) - self.at(x, z)) * fx;
        let bot = self.at(x, z + 1) + (self.at(x + 1, z + 1) - self.at(x, z + 1)) * fx;
        Some(top + (bot - top) * fz)
    }
}

/// Everything one frame draws besides the ground plane.
#[derive(Copy, Clone, Debug)]
pub struct SceneDraw<'a> {
    pub instances: &'a [Instance],
    pub models: &'a [Placed],
    pub figures: &'a [Figure],
    pub wedges: &'a [Wedge],
    pub veils: &'a [Veil],
    pub lights: &'a [PointLight],
    pub env: Environment,
    /// A clock in seconds that water ripples by.
    pub seconds: f32,
}

/// The unit direction a yaw faces, on the ground plane.
pub fn facing(yaw: f32) -> Vec3 {
    Vec3::new(yaw.sin(), 0.0, yaw.cos())
}

/// From an avatar's feet to the top of its head.
pub const AVATAR_HEIGHT: f32 = 0.98;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn yaw_zero_faces_plus_z_and_turns_toward_plus_x() {
        assert!(facing(0.0).abs_diff_eq(Vec3::Z, 1e-6));
        assert!(facing(std::f32::consts::FRAC_PI_2).abs_diff_eq(Vec3::X, 1e-6));
    }

    #[test]
    fn fog_hides_only_what_lies_wholly_past_its_end() {
        let eye = Vec3::new(0.0, 2.0, 0.0);
        let at = |z: f32, size: Vec3, yaw: f32| {
            Instance::new(Shape::Box, Vec3::new(0.0, 2.0, z), size, yaw, [1.0; 3])
        };
        let cut = |end: f32| FogCut {
            eye,
            end,
            lean: 0.0,
        };
        assert!(at(110.0, Vec3::ONE, 0.0).hidden_by_fog(&cut(100.0)));
        assert!(!at(50.0, Vec3::ONE, 0.0).hidden_by_fog(&cut(100.0)));
        // Centred past the end, its near face 95 off.
        let wall = at(110.0, Vec3::new(4.0, 4.0, 30.0), 0.0);
        assert!(!wall.hidden_by_fog(&cut(100.0)));
        // The same wall turned end on still reaches in.
        let turned = at(
            110.0,
            Vec3::new(30.0, 4.0, 4.0),
            std::f32::consts::FRAC_PI_2,
        );
        assert!(!turned.hidden_by_fog(&cut(100.0)));
        // Lying along Z, its tip 99.6 off.
        let capsule = Instance {
            model: Mat4::from_scale_rotation_translation(
                Vec3::new(1.0, 5.0, 1.0),
                Quat::from_rotation_x(std::f32::consts::FRAC_PI_2),
                Vec3::new(0.0, 0.0, 104.6),
            ),
            ..at(0.0, Vec3::ONE, 0.0)
        };
        let at_origin = |end: f32| FogCut {
            eye: Vec3::ZERO,
            end,
            lean: 0.0,
        };
        assert!(!capsule.hidden_by_fog(&at_origin(100.0)));
        assert!(capsule.hidden_by_fog(&at_origin(99.0)));
        let glow = at(500.0, Vec3::ONE, 0.0).with_material(Material::Glow);
        assert!(!glow.hidden_by_fog(&cut(100.0)));
        // Wholly past the end, but 10 tall: its shadow, two metres per metre
        // of height, reaches back in.
        let tall = at(125.0, Vec3::new(1.0, 10.0, 1.0), 0.0);
        assert!(tall.hidden_by_fog(&cut(100.0)));
        assert!(!tall.hidden_by_fog(&FogCut {
            lean: 2.0,
            ..cut(100.0)
        }));
    }
}

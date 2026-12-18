//! The figures: two textured people sharing one skeleton, and four animals
//! each with its own, skinned by a skeleton the CPU poses from a handful of
//! animation clips. More bodies come and go in packs.
//!
//! A game bakes the files and installs them (`assets::install`). The people
//! are one LSFG file, holding the man, or the man then the woman. The
//! animals are an LSBS file: "LSBS", a u8 count, all four or none, then per
//! animal a u32 length and an LSFG file of its own skeleton,
//! clips, and one body. Every number is little-endian; a rest is f32 x 4 rotation then
//! f32 x 3 translation:
//!
//! ```text
//! "LSFG" u32 version (1 to 4)
//! u16 joints, each: u8 name length, name, u8 parent (255: none, else an
//!     earlier joint), the rest the clips were made for
//! u8 clips, each: u8 name length, name, f32 seconds per loop, f32 metres
//!     travelled per loop, u16 samples, u8 per joint (1 if its translation
//!     moves), then i16 x 4 rotation per sample per joint, then per joint
//!     f32 x 3 translation for every sample if it moves, else once
//! u8 characters, each: f32 stride scale, then per joint its own rest and
//!     f32 x 12 inverse bind matrix rows; then its meshes (version 3: u8
//!     meshes, each a u8 outfit and a mesh; the others: one mesh); u32
//!     length and a PNG base colour
//! a mesh: u32 vertices, each: f32 x 3 position, i8 x 3 normal and a u8
//!     `part` code (version 4; before, unused),
//!     u16 x 2 texture coordinate, u8 x 4 joint indices, u8 x 4 weights
//!     summing to 255; u32 indices, each u16, three per triangle
//! ```
//!
//! A version 3 outfit is its index in `Outfit::ALL`. The first mesh is
//! `Bare`, and no outfit comes twice. Each other mesh is the body with what
//! its garments cover cut away and the garments added, on the same
//! skeleton and over the same texture. Another version's one mesh is
//! `Bare`.
//!
//! How the people are painted depends on the version:
//!
//! - Version 4: skin and hair are grey in the texture, and each vertex's
//!   `part` says how the shader paints it: see `part` and `Paint`.
//! - Versions 2 and 3: the texture's alpha says how much of each texel is
//!   suit, which takes `Paint::top`, the rest keeping its own colour.
//! - Version 1: as 2 and 3, but the suit is found from the texture as it
//!   loads: dark grey of low saturation.
//!
//! The animals' textures keep their own colours.
//!
//! Clip samples are evenly spaced over the loop, the last repeating the
//! first. A character plays a clip by turning each joint as far from its
//! own rest as the clip turns it from the clips' rest, and moving it as far,
//! scaled by how long its bone is next to the clips'.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, RwLock};

use bytemuck::{Pod, Zeroable};
use glam::{Affine3A, Mat3, Quat, Vec3, Vec4};

use crate::draw::FogCut;

/// How many joints the people's skeleton has, the most any skeleton may
/// have, and so how many bones each figure uploads.
pub const JOINTS: usize = 65;

/// What a person's vertex is part of, carried in its normal's fourth byte:
/// it decides how the shader paints the vertex with the figure's `Paint`.
pub mod part {
    /// Its texture as it is: the eyes, and every animal.
    pub const AS_IS: u8 = 0;
    /// Skin, or the clothes painted over it, by height in the bind pose.
    pub const BODY: u8 = 1;
    /// Skin, or a sleeve, by reach from the body's middle in the bind pose.
    pub const ARM: u8 = 2;
    /// Hair-coloured, always.
    pub const BROWS: u8 = 3;
    /// `Paint::top` where the texture's alpha says it is suit, its own
    /// colour elsewhere: every vertex of a person from before version 4.
    pub const SUIT: u8 = 4;
    /// `HAIR + k` is hairstyle k: hair-coloured, and only there when the
    /// figure's `Paint::hairdo` is k.
    pub const HAIR: u8 = 8;
    /// How many hairstyles each person has.
    pub const HAIRDOS: u8 = 3;
}

/// Which body a figure wears.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Character {
    Man,
    Woman,
    Deer,
    Stag,
    Fox,
    Wolf,
    /// From a pack, there only while a spider cave is near.
    Spider,
}

impl Character {
    pub const ALL: [Character; 7] = [
        Character::Man,
        Character::Woman,
        Character::Deer,
        Character::Stag,
        Character::Fox,
        Character::Wolf,
        Character::Spider,
    ];
    /// The bodies that come in packs, loaded and dropped as they are needed.
    pub const PACKED: [Character; 1] = [Character::Spider];

    /// The packed body a pack names `name`.
    fn packed(name: &str) -> Option<Character> {
        Character::PACKED
            .into_iter()
            .find(|c| format!("{c:?}") == name)
    }
    /// The bodies on the people's shared skeleton.
    pub const HUMANS: [Character; 2] = [Character::Man, Character::Woman];
    /// The animals, in the LSBS file's order.
    pub const BEASTS: [Character; 4] = [
        Character::Deer,
        Character::Stag,
        Character::Fox,
        Character::Wolf,
    ];

    /// Whether it has hands to hold a weapon in.
    pub fn has_hands(self) -> bool {
        Character::HUMANS.contains(&self)
    }

    /// Which of its family's bodies it is.
    fn slot(self) -> usize {
        match self {
            Character::Woman => 1,
            _ => 0,
        }
    }
}

/// What a person wears. A body whose asset lacks the outfit is drawn in its
/// stand-in, so an animal is always `Bare`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Outfit {
    /// The body as it comes, in dyed underwear.
    Bare,
    Peasant,
    Ranger,
    Guard,
    Smith,
    /// Only the arms of `Bare`, for a person seen through their own eyes.
    /// No asset holds it: it is cut from every body that has arms.
    Arms,
}

impl Outfit {
    /// In the order a version 3 asset numbers them, then `Arms`.
    pub const ALL: [Outfit; 6] = [
        Outfit::Bare,
        Outfit::Peasant,
        Outfit::Ranger,
        Outfit::Guard,
        Outfit::Smith,
        Outfit::Arms,
    ];

    /// What a body is drawn in when its asset lacks this outfit.
    fn stand_in(self) -> Outfit {
        match self {
            Outfit::Guard | Outfit::Smith => Outfit::Peasant,
            Outfit::Bare | Outfit::Peasant | Outfit::Ranger | Outfit::Arms => Outfit::Bare,
        }
    }
}

/// One figure to draw.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Figure {
    pub character: Character,
    pub outfit: Outfit,
    /// Where the soles rest.
    pub feet: Vec3,
    /// The way it faces: 0 is +Z.
    pub yaw: f32,
    /// How a person is painted. Animals keep their own colours.
    pub paint: Paint,
    pub pose: Pose,
    /// Its size, as a multiple of the size its body was made.
    pub scale: f32,
}

/// A person's colours, clothes, hair, and build. Colours are sRGB.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Paint {
    pub skin: [f32; 3],
    pub hair: [f32; 3],
    pub top: [f32; 3],
    pub bottom: [f32; 3],
    pub shoes: [f32; 3],
    pub cut: Cut,
    /// Which of the body's `part::HAIRDOS` hairstyles it wears.
    pub hairdo: u8,
    /// How thick the torso, then the arms and legs, are next to the body as
    /// it was made: 1 as made.
    pub girth: [f32; 2],
    /// How big the head is next to the body as it was made, growing from
    /// the neck: 1 as made.
    pub head: f32,
    /// How far the shoulders stand out from the spine next to the body as
    /// it was made: 1 as made.
    pub shoulders: f32,
}

impl Default for Paint {
    fn default() -> Paint {
        Paint {
            skin: [0.85, 0.65, 0.5],
            hair: [0.3, 0.2, 0.12],
            top: [0.3, 0.45, 0.7],
            bottom: [0.25, 0.27, 0.32],
            shoes: [0.15, 0.15, 0.17],
            cut: Cut::default(),
            hairdo: 0,
            girth: [1.0; 2],
            head: 1.0,
            shoulders: 1.0,
        }
    }
}

impl Paint {
    /// Dressed in `color`: a body from before version 4 wears it as its
    /// suit, a later one as its top.
    pub fn suit(color: [f32; 3]) -> Paint {
        Paint {
            top: color,
            ..Paint::default()
        }
    }
}

/// Where a person's clothes end, painted over the body. Each is measured
/// along joints of the bind pose, so it fits every body and build.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Cut {
    /// How far down the arm the sleeves reach: 0 the shoulder joint, 1 the
    /// elbow, 2 the wrist. Below 0, bare shoulders.
    pub sleeve: f32,
    /// How far down the leg the legs reach: 0 the hip, 1 the knee, 2 the
    /// ankle.
    pub leg: f32,
    /// Where the top meets the bottoms: 0 the pelvis joint, 1 the chest.
    /// Below 0, a long top reaching down over the hips.
    pub waist: f32,
    /// How far up the neck the top reaches: 0 the neck's base, 1 the head.
    pub collar: f32,
}

impl Default for Cut {
    /// A T-shirt and long trousers.
    fn default() -> Cut {
        Cut {
            sleeve: 0.5,
            leg: 2.0,
            waist: 0.3,
            collar: 0.0,
        }
    }
}

/// Where `Cut` and the shoes fall on a body, in its bind pose: the sleeves'
/// reach from its middle, then the heights of the waist, the legs' hem, the
/// collar, and the top of the shoes.
pub(crate) type Lines = [f32; 5];

/// No part of any figure the size its body was made, in any pose, lies
/// farther than this from its feet.
pub const FIGURE_REACH: f32 = 2.5;

impl Figure {
    /// Whether fog hides it and its shadow.
    pub fn hidden_by_fog(&self, cut: &FogCut) -> bool {
        let (centre, reach) = self.bound();
        cut.hides(centre, reach)
    }

    /// A sphere that holds it in any pose.
    pub(crate) fn bound(&self) -> (Vec3, f32) {
        (self.feet, FIGURE_REACH * self.scale.max(1.0))
    }
}

/// What the figure is doing, as far as anyone watching can tell.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct Pose {
    /// Through the stride, in [0, 1). At 0 the left foot is furthest
    /// forward. Advance it by `cycles_per_metre` so feet don't slide.
    pub phase: f32,
    /// Ground speed in metres per second. Picks the gait: standing, walking,
    /// jogging, or sprinting.
    pub speed: f32,
    /// 0 on the ground, 1 in the air.
    pub air: f32,
    /// Seconds on any running clock: drives breathing at rest and the
    /// airborne loop.
    pub clock: f32,
    /// What the arms are about. The legs keep to the gait whatever it is.
    pub hands: Hands,
    /// 0 standing, 1 lying on the ground: a person on its back, an animal
    /// on its side. In between it is toppling about its feet.
    pub fallen: f32,
    /// 0 on land, 1 swimming: treading water at rest, stroking along at
    /// `phase` when moving. A body baked without swimming clips keeps to
    /// its land gait.
    pub swim: f32,
    /// 0 upright, 1 flying a wingsuit: a person lying face down in the
    /// air, arms spread wide and legs straddled. Bodies without hands
    /// ignore it.
    pub glide: f32,
    /// Something done on the spot that takes the whole body over: a dance,
    /// a gesture while talking, a hand held out. Ignored while moving.
    pub act: Option<Acting>,
}

/// Something done on the spot, and how far into it.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Acting {
    pub act: Act,
    /// Seconds since it began.
    pub seconds: f32,
    /// 0 to 1: how much it has taken over, to ease in and out.
    pub weight: f32,
}

/// A whole-body action. A body baked without `Dance`, `Talk`, and `Reach`
/// clips stands at rest instead; `Cheer` jumps on the spot.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Act {
    Dance,
    Talk,
    /// A hand held out, once: a high five.
    Reach,
    Cheer,
}

/// What a person's arms are doing.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub enum Hands {
    /// Swinging with the gait.
    #[default]
    Free,
    /// Reaching for, or putting back, what is carried at `at`: `t` 0 with
    /// the hand at its side, 1 with it there.
    Sheath { at: Sling, t: f32 },
    /// Shooting a bow held in the left hand. `raise` takes the bow arm from
    /// carried (0), through low before the belly to nock at `BOW_READY`, to
    /// straight out ahead (1); the string hand comes to the string as the
    /// bow comes up to `BOW_READY`. `pull` takes the string
    /// hand from the nocking point at the bow (0) to the cheek (1). `fetch`
    /// takes it, by its weight, over the right shoulder to the quiver.
    Bow { raise: f32, pull: f32, fetch: f32 },
    /// A blow with what the right hand holds, `t` 0 to 1 through it.
    Stroke { kind: Stroke, t: f32 },
    /// The arms and chest where the game puts them this frame: its own
    /// swings, throws, and gestures, keyed and eased by the game.
    Reach(Reach),
}

/// Where a game puts a person's arms and chest, in the figure's frame: +Z
/// ahead, +X its left. The legs keep to the gait.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Reach {
    /// Where each wrist is, in arm lengths, from where its shoulder is with
    /// the arm left to the gait (`None`). The shoulder then gives toward it,
    /// up, forward, or back, as a collarbone lets it.
    pub left: Option<Vec3>,
    pub right: Option<Vec3>,
    /// Which way each elbow points as it bends.
    pub left_elbow: Vec3,
    pub right_elbow: Vec3,
    /// Radians the chest turns about the spine, each joint of it taking a
    /// share: + brings the right shoulder forward. The head turns half as
    /// far back.
    pub twist: f32,
    /// Radians the chest leans forward from the waist. The head lifts
    /// most of the way back to look ahead.
    pub lean: f32,
    /// How far the hips sink, as a share of the legs' length: 0 standing,
    /// about 0.4 a deep crouch. The knees bend forward and the feet stay
    /// where the gait put them, flat.
    pub crouch: f32,
    /// Where each ankle goes, the left then the right: from where the gait
    /// put it, in the figure's frame, in leg lengths. The knee bends
    /// toward the way the hips face; the foot stays as it was turned, flat.
    /// `None` leaves it where the gait (and `crouch`) put it.
    pub feet: [Option<Vec3>; 2],
    /// Radians the hips turn about the vertical, + as `twist`. The chest
    /// turns with them, then `twist` further; the planted feet stay put.
    pub hips: f32,
    /// Radians the head turns from the way the figure faces, + as `twist`
    /// turns: to look somewhere other than where the chest is turned, and
    /// level, however far the chest leans. `None` leaves it half turned
    /// back from the chest, and lifted most of the way.
    pub look: Option<f32>,
    /// 0 to 1: how much it has taken over from the gait.
    pub weight: f32,
}

impl Default for Reach {
    /// Arms left to the gait, elbows bending down and out.
    fn default() -> Reach {
        Reach {
            left: None,
            right: None,
            left_elbow: Vec3::new(1.0, -0.6, -0.2),
            right_elbow: STROKE_ELBOW,
            twist: 0.0,
            lean: 0.0,
            crouch: 0.0,
            feet: [None; 2],
            hips: 0.0,
            look: None,
            weight: 1.0,
        }
    }
}

/// Where something is carried, for the hand that takes it.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Sling {
    /// Across the back, taken by the right hand over the right shoulder.
    RightShoulder,
    /// Across the back, taken by the left hand over the left shoulder.
    LeftShoulder,
    /// At the right hip.
    Hip,
}

/// A blow with a hand weapon.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Stroke {
    /// A diagonal cut from high over the right shoulder down across to the
    /// front left.
    Forehand,
    /// The return cut, from low on the left up across to the right.
    Backhand,
    /// Drawn back by the hip and driven straight ahead.
    Thrust,
    /// A backhand that turns the chest and carries the blade round through
    /// the arc behind, at something there.
    Behind,
}

/// The bow raised this far, the string hand is on the string.
pub const BOW_READY: f32 = 0.3;

/// One moment of a stroke, in the figure's frame: +Z ahead, +X its left.
#[derive(Copy, Clone, Debug, PartialEq)]
struct Key {
    /// Where the hand is from the right shoulder, in arm lengths.
    hand: Vec3,
    /// Which way the blade points from the hand.
    blade: Vec3,
    /// How far the chest is turned: negative brings the right shoulder
    /// back.
    twist: f32,
}

const fn key(hand: [f32; 3], blade: [f32; 3], twist: f32) -> Key {
    Key {
        hand: Vec3::from_array(hand),
        blade: Vec3::from_array(blade),
        twist,
    }
}

/// Which way a hand weapon points when it is only held: up, a little
/// ahead and out to the right, which from the camera behind shows its
/// length.
const CARRIED: Vec3 = Vec3::new(-0.15, 0.9, 0.35);
/// Which way the sword arm's elbow bends through a stroke: out to the right
/// and down.
const STROKE_ELBOW: Vec3 = Vec3::new(-1.0, -0.6, -0.2);
/// Where a hand reaches to take what is slung across the back, from its
/// own shoulder with +X outward, in arm lengths: up over the shoulder and
/// behind it.
const OVER_SHOULDER: Vec3 = Vec3::new(-0.1, 0.55, -0.45);
/// Where the right hand rests on the hip, from the right shoulder.
const ON_HIP: Vec3 = Vec3::new(-0.25, -0.85, 0.1);
/// Radians a collarbone turns at the most: forward for an arm straight
/// ahead, forward for one straight across the chest, back for one straight
/// behind, and up for one straight overhead.
const SHRUG_FORWARD: f32 = 0.42;
const SHRUG_ACROSS: f32 = 0.36;
const SHRUG_BACK: f32 = 0.35;
const SHRUG_UP: f32 = 0.45;
/// Which way the elbow points reaching over the shoulder, +X outward.
const UP_ELBOW: Vec3 = Vec3::new(1.0, 0.8, 0.3);

impl Stroke {
    pub const ALL: [Stroke; 4] = [
        Stroke::Forehand,
        Stroke::Backhand,
        Stroke::Thrust,
        Stroke::Behind,
    ];
    /// The stretch of `t` the blade cuts through. Before it the arm winds
    /// up from wherever the gait had it; after it, it goes back there.
    pub const CUT: [f32; 2] = [0.2, 0.8];

    /// Wound up, at the heart of the blow, and followed through.
    fn keys(self) -> [Key; 3] {
        match self {
            Stroke::Forehand => [
                key([-0.25, 0.55, -0.1], [-0.45, 0.75, -0.5], -0.35),
                key([0.05, 0.1, 0.85], [0.1, 0.15, 1.0], 0.0),
                key([0.5, -0.45, 0.6], [0.6, -0.55, 0.55], 0.4),
            ],
            Stroke::Backhand => [
                key([0.5, -0.45, 0.6], [0.6, -0.55, 0.55], 0.4),
                key([0.0, 0.15, 0.85], [0.0, 0.3, 1.0], 0.0),
                key([-0.55, 0.4, 0.35], [-0.75, 0.55, 0.2], -0.35),
            ],
            Stroke::Thrust => [
                key([-0.15, -0.35, -0.1], [0.05, 0.1, 1.0], -0.4),
                key([0.05, -0.05, 0.95], [0.05, 0.05, 1.0], 0.3),
                key([0.05, -0.1, 0.8], [0.05, 0.0, 1.0], 0.25),
            ],
            Stroke::Behind => [
                key([0.3, 0.25, 0.6], [0.3, 0.4, 0.85], 0.2),
                key([-0.7, 0.05, -0.15], [-0.9, 0.2, -0.2], -0.6),
                key([-0.45, -0.1, -0.7], [-0.2, 0.0, -1.0], -1.0),
            ],
        }
    }

    /// How fully the arm has left the gait `t` through the stroke, where
    /// the stroke has it, and which way the blade's edge leads.
    fn at(self, t: f32) -> (f32, Key, Vec3) {
        let [from, to] = Stroke::CUT;
        let weight = smooth(t / from).min(smooth((1.0 - t) / (1.0 - to)));
        let s = smooth((t - from) / (to - from));
        // The curve through all three keys, and how it turns there.
        let [a, b, c] = self.keys();
        let w = [
            (2.0 * s - 1.0) * (s - 1.0),
            4.0 * s * (1.0 - s),
            s * (2.0 * s - 1.0),
        ];
        let dw = [4.0 * s - 3.0, 4.0 - 8.0 * s, 4.0 * s - 1.0];
        let mix = |w: [f32; 3], f: fn(&Key) -> Vec3| f(&a) * w[0] + f(&b) * w[1] + f(&c) * w[2];
        let blade = mix(w, |k| k.blade).normalize();
        let turning = mix(dw, |k| k.blade).reject_from_normalized(blade);
        let edge = if turning.length() > 0.25 {
            turning.normalize()
        } else {
            Vec3::Y.reject_from_normalized(blade).normalize_or(Vec3::Z)
        };
        let k = Key {
            hand: mix(w, |k| k.hand),
            blade,
            twist: a.twist * w[0] + b.twist * w[1] + c.twist * w[2],
        };
        (weight, k, edge)
    }
}

/// Eases `x`, clamped to [0, 1], in and out.
fn smooth(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// How a hand weapon in the right hand of `figure` is turned, in the
/// world: its first column the way it points, its third the way its edge
/// leads, the second across its flats.
pub fn blade(figure: &Figure) -> Mat3 {
    let carried = CARRIED.normalize();
    // Held, the edge leads to the right, so the camera behind sees the
    // flat.
    let rightward = Vec3::NEG_X.reject_from_normalized(carried).normalize();
    let (dir, edge) = match figure.pose.hands {
        Hands::Stroke { kind, t } => {
            let (weight, k, edge) = kind.at(t.clamp(0.0, 1.0));
            (
                carried.lerp(k.blade, weight).normalize(),
                rightward.lerp(edge, weight),
            )
        }
        _ => (carried, rightward),
    };
    let edge = edge
        .reject_from_normalized(dir)
        .normalize_or(dir.any_orthonormal_vector());
    let turn = Mat3::from(toppled(figure).matrix3) * Mat3::from_rotation_y(figure.yaw);
    turn * Mat3::from_cols(dir, edge.cross(dir), edge)
}

/// A joint other code may place things at.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Joint {
    Head,
    LeftHand,
    RightHand,
    /// Only people: the upper spine, between the shoulder blades.
    Chest,
    /// Only people.
    Hips,
    /// Only people: where each arm meets the body.
    LeftShoulder,
    RightShoulder,
    /// Only people: the ankles.
    LeftFoot,
    RightFoot,
    /// Only people: where the forearm starts.
    LeftElbow,
    RightElbow,
    /// Only people: where the shin starts.
    LeftKnee,
    RightKnee,
}

/// Where `joint` of `figure` is in the world, and how it is turned, if
/// its body has one: an animal has no hands.
pub fn joint(figure: &Figure, joint: Joint) -> Option<Affine3A> {
    let f = family(figure.character)?;
    let j = match (joint, f.rig) {
        (Joint::Head, _) => f.head?,
        (Joint::LeftHand, Some(rig)) => rig.left.hand,
        (Joint::RightHand, Some(rig)) => rig.right.hand,
        (Joint::Chest, Some(rig)) => rig.chest,
        (Joint::Hips, Some(rig)) => rig.pelvis,
        (Joint::LeftShoulder, Some(rig)) => rig.left.upper,
        (Joint::RightShoulder, Some(rig)) => rig.right.upper,
        (Joint::LeftFoot, Some(rig)) => rig.legs[0].hand,
        (Joint::RightFoot, Some(rig)) => rig.legs[1].hand,
        (Joint::LeftElbow, Some(rig)) => rig.left.lower,
        (Joint::RightElbow, Some(rig)) => rig.right.lower,
        (Joint::LeftKnee, Some(rig)) => rig.legs[0].lower,
        (Joint::RightKnee, Some(rig)) => rig.legs[1].lower,
        (_, None) => return None,
    };
    f.world(figure).get(j).copied()
}

/// Takes `figure` standing upright to where its `Pose::fallen` puts it, so
/// what it carries can fall with it.
pub fn toppled(figure: &Figure) -> Affine3A {
    family(figure.character).map_or(Affine3A::IDENTITY, |f| f.toppled(figure))
}

/// A flyer pitches forward this far, short of flat so the head rides a
/// little high, about a point this far above its feet.
const GLIDE_PITCH: f32 = 1.35;
const GLIDE_HIPS: f32 = 0.5;
/// Which way a flyer's left arm and leg reach from the shoulder and hip,
/// in the standing figure's frame: +Z ahead, +X its left. The right
/// mirrors them.
const GLIDE_ARM: Vec3 = Vec3::new(1.0, 0.1, -0.1);
const GLIDE_LEG: Vec3 = Vec3::new(0.32, -1.0, -0.05);
/// How far a flyer tips its head back to look ahead.
const GLIDE_LOOK: f32 = 0.8;

/// How far the chest turns at full draw, side-on to the shot: negative
/// brings the left shoulder forward.
const DRAW_TWIST: f32 = -0.45;
/// The bow arm at full draw points this way from the shoulder, in the
/// figure's frame: +Z ahead, +X its left.
const BOW_ARM: Vec3 = Vec3::new(-0.2, 0.08, 1.0);
/// The string hand at full draw sits this far from the head joint, at the
/// right cheek.
const CHEEK: Vec3 = Vec3::new(-0.05, 0.03, 0.07);
/// Which way each elbow bends at full draw: the bow arm's out and down, the
/// string arm's out to the right and back.
const BOW_ELBOW: Vec3 = Vec3::new(1.0, -1.0, 0.0);
const STRING_ELBOW: Vec3 = Vec3::new(-1.0, 0.15, -0.8);
/// Where the bow hand holds the bow to nock, from its shoulder in arm
/// lengths: low before the belly, where the string hand reaches it.
const BOW_LOW: Vec3 = Vec3::new(-0.5, -0.55, 0.75);
/// How far behind the bow hand the string is nocked.
const BOW_NOCK: f32 = 0.054;

/// How many stride cycles cover a metre for `character` at `speed`, so the
/// planted foot keeps pace with the ground.
/// A body not loaded takes one cycle a metre.
pub fn cycles_per_metre(character: Character, speed: f32) -> f32 {
    let Some(f) = family(character) else {
        return 1.0;
    };
    let body = f.body(character);
    let w = f.ground(body, speed);
    let moving: f32 = LOCOMOTION.iter().map(|&c| w[c as usize]).sum();
    let travel = if moving > 0.0 {
        LOCOMOTION
            .iter()
            .map(|&c| w[c as usize] * f.clips[c as usize].travel)
            .sum::<f32>()
            / moving
    } else {
        // Standing still is walking's stride, slowed to nothing.
        f.clips[Clip::Walk as usize].travel
    };
    1.0 / (travel * body.stride)
}

/// How many strokes cover a metre for `character` swimming, so its pull
/// keeps pace with the water; `None` for a body with no swimming clips.
pub fn strokes_per_metre(character: Character) -> Option<f32> {
    let f = family(character)?;
    let [_, forward] = f.swim.as_ref()?;
    (forward.travel > 0.0).then(|| 1.0 / (forward.travel * f.body(character).stride))
}

/// The clips, in the order `CLIP_NAMES` names them.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Clip {
    Idle,
    Walk,
    Jog,
    Sprint,
    Jump,
}

const CLIP_NAMES: [&str; 5] = [
    "Idle_Loop",
    "Walk_Loop",
    "Jog_Fwd_Loop",
    "Sprint_Loop",
    "Jump_Loop",
];
/// An animal's clips for the same five: a gallop serves both faster gaits.
const BEAST_CLIP_NAMES: [&str; 5] = ["Idle", "Walk", "Gallop", "Gallop", "Gallop_Jump"];
/// Treading water, then swimming forward. Optional: a body baked without
/// them keeps to its land clips in the water.
const SWIM_CLIP_NAMES: [&str; 2] = ["Swim_Idle_Loop", "Swim_Fwd_Loop"];
/// Dancing, talking with the hands, and reaching out, in `Act` order.
/// Optional, like swimming.
const ACT_CLIP_NAMES: [&str; 3] = ["Dance_Loop", "Idle_Talking_Loop", "Interact"];
/// A swimmer this fast, in metres per second, strokes in full; slower, it
/// eases back to treading water.
const STROKING: f32 = 1.0;
/// Faster than this, in metres per second, nobody acts on the spot.
const ACT_STILL: f32 = 0.6;
/// From slowest to fastest; each is sampled at the shared `Pose::phase`.
const LOCOMOTION: [Clip; 3] = [Clip::Walk, Clip::Jog, Clip::Sprint];

/// A character vertex as the GPU reads it.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub(crate) struct SkinVertex {
    pub pos: [f32; 3],
    pub normal: [i8; 4],
    pub uv: [u16; 2],
    pub joints: [u8; 4],
    pub weights: [u8; 4],
}

#[derive(Clone, Debug)]
struct Track {
    /// Joints per sample.
    joints: usize,
    seconds: f32,
    /// Metres per loop at the clips' own size; 0 for clips that stay put.
    travel: f32,
    samples: usize,
    /// Per sample, per joint.
    rotations: Vec<Quat>,
    translations: Vec<Vec3>,
}

impl Track {
    /// Joint `j` at `u` through the loop, in [0, 1].
    fn at(&self, j: usize, u: f32) -> (Quat, Vec3) {
        let f = u.clamp(0.0, 1.0) * (self.samples - 1) as f32;
        let i = (f as usize).min(self.samples - 2);
        let t = f - i as f32;
        let (a, b) = (i * self.joints + j, (i + 1) * self.joints + j);
        (
            self.rotations[a].slerp(self.rotations[b], t),
            self.translations[a].lerp(self.translations[b], t),
        )
    }

    fn natural_speed(&self, stride: f32) -> f32 {
        self.travel * stride / self.seconds
    }
}

/// An RGBA8 sRGB image.
#[derive(Debug)]
pub(crate) struct Image {
    pub size: u32,
    pub pixels: Vec<u8>,
}

impl Image {
    /// This image, then each half-size reduction of it down to one texel.
    pub(crate) fn mips(&self) -> Vec<Image> {
        let mut out: Vec<Image> = Vec::new();
        let mut size = self.size;
        let mut pixels = self.pixels.clone();
        loop {
            let half = (size / 2).max(1);
            let next = (size > 1).then(|| {
                let at =
                    |x: u32, y: u32, c: u32| u32::from(pixels[((y * size + x) * 4 + c) as usize]);
                (0..half * half * 4)
                    .map(|i| {
                        let (p, c) = (i / 4, i % 4);
                        let (x, y) = (p % half * 2, p / half * 2);
                        ((at(x, y, c)
                            + at(x + 1, y, c)
                            + at(x, y + 1, c)
                            + at(x + 1, y + 1, c)
                            + 2)
                            / 4) as u8
                    })
                    .collect::<Vec<u8>>()
            });
            out.push(Image { size, pixels });
            match next {
                Some(n) => {
                    pixels = n;
                    size = half;
                }
                None => return out,
            }
        }
    }
}

/// Skinned vertices and their triangles.
#[derive(Debug)]
pub(crate) struct Mesh {
    pub vertices: Vec<SkinVertex>,
    pub indices: Vec<u16>,
}

/// How much of a vertex, of 255, must follow an arm to be cut out with it.
const ARM_WEIGHT: u32 = 230;
/// How far past the shoulder a cut sleeve runs, as a share of the upper arm.
const SLEEVE_PAST: f32 = 0.9;
/// How wide it is there, next to where it was cut, loose at the armpit.
const SLEEVE_TAPER: f32 = 0.5;

impl Mesh {
    /// Adds to `out` the part of this mesh that follows the joints `keep`
    /// marks, an arm whose first joint is `upper`. Its cut end runs on as a
    /// tube past the shoulder, `from` the bind pose's elbow `to` there, so
    /// the arm's owner never sees into it.
    fn cut_arm(&self, out: &mut Mesh, keep: &[bool], upper: usize, [from, to]: [Vec3; 2]) {
        let at = |i: u16| &self.vertices[usize::from(i)];
        let follows = |i: &u16| {
            let v = at(*i);
            let on = v.joints.iter().zip(v.weights);
            let kept = on.filter(|&(&j, _)| keep[usize::from(j)]);
            kept.map(|(_, w)| u32::from(w)).sum::<u32>() >= ARM_WEIGHT
        };
        // By place, as a seam in the texture doubles its vertices.
        let place = |i: u16| at(i).pos.map(f32::to_bits);
        let (arm, rest): (Vec<&[u16]>, Vec<&[u16]>) = self
            .indices
            .chunks_exact(3)
            .partition(|t| t.iter().all(follows));
        let edges = |t: &[u16]| [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])];
        let beyond: BTreeSet<_> = rest
            .iter()
            .flat_map(|t| edges(t))
            .map(|(a, b)| (place(b), place(a)))
            .collect();

        let back = to - from;
        let way = back.normalize_or_zero();
        let mut moved = BTreeMap::new();
        let mut put = |i: u16, past: bool| {
            *moved.entry((i, past)).or_insert_with(|| {
                let mut v = *at(i);
                if past {
                    let round = (Vec3::from(v.pos) - to).reject_from_normalized(way);
                    v.pos = (to + back * SLEEVE_PAST + round * SLEEVE_TAPER).to_array();
                    v.joints = [upper as u8, 0, 0, 0];
                    v.weights = [255, 0, 0, 0];
                }
                out.vertices.push(v);
                (out.vertices.len() - 1) as u16
            })
        };
        for t in arm {
            out.indices.extend(t.iter().map(|&i| put(i, false)));
            for (a, b) in edges(t) {
                if beyond.contains(&(place(a), place(b))) {
                    let [a, b, past_a, past_b] =
                        [put(a, false), put(b, false), put(a, true), put(b, true)];
                    out.indices.extend([b, a, past_a, b, past_a, past_b]);
                }
            }
        }
    }
}

/// One character's meshes, bind, rest, and texture.
#[derive(Debug)]
pub(crate) struct Body {
    bare: Mesh,
    /// Each outfit other than `Bare` the asset dresses it in.
    worn: Vec<(Outfit, Mesh)>,
    pub albedo: Image,
    inverse_bind: Vec<Affine3A>,
    /// Per joint: the turn from the clips' rest to this body's, this body's
    /// rest translation, and how much longer its bone is.
    retarget: Vec<(Quat, Vec3, f32)>,
    /// How much longer this body's legs are than the clips': its strides
    /// cover that much more ground.
    stride: f32,
    /// How far the airborne loop's lowest point hangs below its root: in
    /// the air the figure rises by this much, so on take-off and landing
    /// its feet don't dip into the ground.
    lift: f32,
    /// How far lying flat at rest would sink below its feet: a fallen
    /// figure rises by this much, so its back rests on the ground.
    lie: f32,
    /// Per joint, which `Paint::girth` thickens it (0 the torso, 1 the
    /// limbs) and the way its bone runs in its own frame; none for the
    /// rest, and for every animal.
    girth: Vec<Option<(usize, Vec3)>>,
}

impl Body {
    /// Marks every vertex `part::SUIT`, for a person whose asset has no
    /// parts.
    fn suit(&mut self) {
        let meshes = std::iter::once(&mut self.bare).chain(self.worn.iter_mut().map(|(_, m)| m));
        for v in meshes.flat_map(|m| &mut m.vertices) {
            v.normal[3] = part::SUIT as i8;
        }
    }

    /// Whether the asset dresses it in `outfit`. Every body wears `Bare`.
    pub(crate) fn wears(&self, outfit: Outfit) -> bool {
        outfit == Outfit::Bare || self.worn.iter().any(|(o, _)| *o == outfit)
    }

    /// The outfit it is drawn in when dressed in `outfit`: that one if the
    /// asset dresses it so, else the nearest stand-in it does.
    pub(crate) fn drawn(&self, outfit: Outfit) -> Outfit {
        let mut o = outfit;
        while !self.wears(o) {
            o = o.stand_in();
        }
        o
    }

    /// Its mesh in `outfit`, or in the outfit drawn in its place.
    pub(crate) fn mesh(&self, outfit: Outfit) -> &Mesh {
        let drawn = self.drawn(outfit);
        self.worn
            .iter()
            .find(|(o, _)| *o == drawn)
            .map_or(&self.bare, |(_, m)| m)
    }
}

/// The joints of one arm, shoulder to wrist.
#[derive(Copy, Clone, Debug)]
struct Arm {
    upper: usize,
    lower: usize,
    hand: usize,
}

/// The joints drawing a bow moves.
#[derive(Copy, Clone, Debug)]
struct Rig {
    pelvis: usize,
    chest: usize,
    neck: usize,
    head: usize,
    left: Arm,
    right: Arm,
    /// The left leg then the right, each as an arm: thigh, calf, foot.
    legs: [Arm; 2],
}

#[derive(Debug)]
pub(crate) struct Figures {
    /// Only tests look joints up by name.
    #[cfg(test)]
    names: Vec<String>,
    /// How many joints the skeleton has, at most `JOINTS`.
    joints: usize,
    /// The arms a bow is drawn with, if it has any.
    rig: Option<Rig>,
    head: Option<usize>,
    parents: Vec<Option<usize>>,
    /// The rest the clips were made for.
    reference: Vec<(Quat, Vec3)>,
    clips: Vec<Track>,
    /// Treading water and swimming forward, if the asset has them.
    swim: Option<[Track; 2]>,
    /// Dancing, talking, and reaching, if the asset has them.
    acts: Option<[Track; 3]>,
    bodies: Vec<Body>,
}

#[cfg(test)]
const ASSET: &[u8] = crate::fixture::FIGURES;
#[cfg(test)]
const BEAST_ASSET: &[u8] = crate::fixture::BEASTS;

/// The packed bodies loaded now.
static PACKED: RwLock<BTreeMap<Character, Arc<Figures>>> = RwLock::new(BTreeMap::new());

#[cfg(test)]
pub(crate) fn figures() -> &'static Figures {
    &crate::assets::loaded().figures
}

/// The skeleton, clips, and bodies `character` is one of, if it is loaded:
/// people and the embedded animals always are.
pub(crate) fn family(character: Character) -> Option<Arc<Figures>> {
    if let Some(i) = Character::BEASTS.iter().position(|&b| b == character) {
        return crate::assets::loaded().beasts.get(i).cloned();
    }
    if Character::HUMANS.contains(&character) {
        let figures = &crate::assets::loaded().figures;
        return (character.slot() < figures.bodies.len()).then(|| figures.clone());
    }
    PACKED.read().ok()?.get(&character).cloned()
}

/// Whether `character`'s body is here to draw.
pub fn loaded(character: Character) -> bool {
    family(character).is_some()
}

/// Reads a pack baked by `examples/bake_figures.rs --pack` and makes its
/// bodies drawable, returning which they are: "LSPK", a u8 count, then per
/// body its name as a `Character` spells it (u8 length, then the bytes),
/// a u32 length, and an LSFG file of its own skeleton, clips, and body.
pub(crate) fn load_pack(bytes: &[u8]) -> Result<Vec<Character>, BadAsset> {
    let mut r = Reader::new(bytes);
    if r.take(4)? != b"LSPK" {
        return Err(BadAsset::Magic);
    }
    let count = usize::from(r.u8()?);
    let mut families = Vec::with_capacity(count);
    for _ in 0..count {
        let name = r.name()?;
        let c = Character::packed(&name).ok_or(BadAsset::Unknown(name))?;
        let n = r.u32()?;
        families.push((
            c,
            Arc::new(Figures::parse_family(
                r.take(n)?,
                BEAST_CLIP_NAMES,
                &[c],
                false,
            )?),
        ));
    }
    let mut packed = PACKED.write().map_err(|_| BadAsset::Truncated)?;
    let loaded = families.iter().map(|(c, _)| *c).collect();
    packed.extend(families);
    Ok(loaded)
}

/// Forgets packed bodies, freeing what they hold.
pub(crate) fn drop_pack(characters: &[Character]) {
    if let Ok(mut packed) = PACKED.write() {
        for c in characters {
            packed.remove(c);
        }
    }
}

/// Each bone's transform from the bind pose to where `figure` puts it;
/// a body not loaded has none to move.
pub(crate) fn palette(figure: &Figure) -> [Affine3A; JOINTS] {
    family(figure.character).map_or([Affine3A::IDENTITY; JOINTS], |f| f.palette(figure))
}

/// Where `figure`'s clothes end on its body (see `Lines`).
pub(crate) fn lines(figure: &Figure) -> Lines {
    family(figure.character).map_or([0.0; 5], |f| f.lines(figure))
}

/// Why an asset could not be read.
#[derive(Debug, PartialEq)]
pub enum BadAsset {
    /// A pack names a body the game has no place for.
    Unknown(String),
    Truncated,
    Magic,
    Joints(usize),
    Parent(usize),
    Vertex(usize),
    Index(usize),
    MissingClip(&'static str),
    Clip(usize),
    Characters(usize),
    Texture,
    MissingJoint(&'static str),
    Beasts(usize),
    Outfit(usize),
    /// The model files hold this many models, not as many as their table.
    Models(usize),
    /// The model at this place is not the one the table names, or its far
    /// twin is not among them.
    Model(usize),
    /// The game's custom surfaces do not compile into the scene shader:
    /// naga's account of why.
    Surfaces(String),
}

pub(crate) struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    pub(crate) fn new(bytes: &'a [u8]) -> Reader<'a> {
        Reader { bytes, at: 0 }
    }

    /// How many bytes are still to read.
    pub(crate) fn left(&self) -> usize {
        self.bytes.len().saturating_sub(self.at)
    }

    pub(crate) fn take(&mut self, n: usize) -> Result<&'a [u8], BadAsset> {
        let end = self.at.checked_add(n).ok_or(BadAsset::Truncated)?;
        let out = self.bytes.get(self.at..end).ok_or(BadAsset::Truncated)?;
        self.at = end;
        Ok(out)
    }

    pub(crate) fn array<const N: usize>(&mut self) -> Result<[u8; N], BadAsset> {
        self.take(N)?.try_into().map_err(|_| BadAsset::Truncated)
    }

    pub(crate) fn u8(&mut self) -> Result<u8, BadAsset> {
        Ok(self.array::<1>()?[0])
    }

    pub(crate) fn u16(&mut self) -> Result<usize, BadAsset> {
        Ok(usize::from(u16::from_le_bytes(self.array()?)))
    }

    pub(crate) fn u32(&mut self) -> Result<usize, BadAsset> {
        usize::try_from(u32::from_le_bytes(self.array()?)).map_err(|_| BadAsset::Truncated)
    }

    pub(crate) fn f32(&mut self) -> Result<f32, BadAsset> {
        Ok(f32::from_le_bytes(self.array()?))
    }

    pub(crate) fn vec3(&mut self) -> Result<Vec3, BadAsset> {
        Ok(Vec3::new(self.f32()?, self.f32()?, self.f32()?))
    }

    fn vec4(&mut self) -> Result<Vec4, BadAsset> {
        Ok(Vec4::new(
            self.f32()?,
            self.f32()?,
            self.f32()?,
            self.f32()?,
        ))
    }

    fn rest(&mut self) -> Result<(Quat, Vec3), BadAsset> {
        Ok((Quat::from_vec4(self.vec4()?).normalize(), self.vec3()?))
    }

    fn name(&mut self) -> Result<String, BadAsset> {
        let n = usize::from(self.u8()?);
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
}

impl Figures {
    /// The people's asset.
    pub(crate) fn parse(bytes: &[u8]) -> Result<Figures, BadAsset> {
        Self::parse_family(bytes, CLIP_NAMES, &Character::HUMANS, true)
    }

    /// The animals' asset, one family per animal in `Character::BEASTS`
    /// order.
    pub(crate) fn parse_beasts(bytes: &[u8]) -> Result<Vec<Figures>, BadAsset> {
        let mut r = Reader { bytes, at: 0 };
        if r.take(4)? != b"LSBS" {
            return Err(BadAsset::Magic);
        }
        let count = usize::from(r.u8()?);
        if count != 0 && count != Character::BEASTS.len() {
            return Err(BadAsset::Beasts(count));
        }
        Character::BEASTS[..count]
            .iter()
            .map(|&c| {
                let n = r.u32()?;
                Self::parse_family(r.take(n)?, BEAST_CLIP_NAMES, &[c], false)
            })
            .collect()
    }

    /// An LSFG file of the first of `characters`' bodies, at least one, on
    /// one skeleton, playing `clip_names`. A `rigged` skeleton has the arms
    /// and chest a bow is drawn with, and exactly `JOINTS` joints.
    fn parse_family(
        bytes: &[u8],
        clip_names: [&'static str; 5],
        characters: &[Character],
        rigged: bool,
    ) -> Result<Figures, BadAsset> {
        let mut r = Reader { bytes, at: 0 };
        if r.take(4)? != b"LSFG" {
            return Err(BadAsset::Magic);
        }
        let version = r.u32()?;
        if !(1..=4).contains(&version) {
            return Err(BadAsset::Magic);
        }
        let (masked, dressed, parts) = (version >= 2, version == 3, version == 4);
        let joints = r.u16()?;
        if joints == 0 || joints > JOINTS || (rigged && joints != JOINTS) {
            return Err(BadAsset::Joints(joints));
        }
        let mut names: Vec<String> = Vec::with_capacity(joints);
        let mut parents = Vec::with_capacity(joints);
        let mut reference = Vec::with_capacity(joints);
        for j in 0..joints {
            names.push(r.name()?);
            let p = usize::from(r.u8()?);
            parents.push(match p {
                255 => None,
                p if p < j => Some(p),
                _ => return Err(BadAsset::Parent(j)),
            });
            reference.push(r.rest()?);
        }

        let find = |name: &'static str| {
            names
                .iter()
                .position(|n| n == name)
                .ok_or(BadAsset::MissingJoint(name))
        };
        let limb = |[upper, lower, hand]: [&'static str; 3]| -> Result<Arm, BadAsset> {
            Ok(Arm {
                upper: find(upper)?,
                lower: find(lower)?,
                hand: find(hand)?,
            })
        };
        let rig = if rigged {
            Some(Rig {
                pelvis: find("pelvis")?,
                chest: find("spine_03")?,
                neck: find("neck_01")?,
                head: find("Head")?,
                left: limb(["upperarm_l", "lowerarm_l", "hand_l"])?,
                right: limb(["upperarm_r", "lowerarm_r", "hand_r"])?,
                legs: [
                    limb(["thigh_l", "calf_l", "foot_l"])?,
                    limb(["thigh_r", "calf_r", "foot_r"])?,
                ],
            })
        } else {
            None
        };
        let head = find("Head").ok();

        let mut found: Vec<(String, Track)> = Vec::new();
        for c in 0..usize::from(r.u8()?) {
            let name = r.name()?;
            let seconds = r.f32()?;
            let travel = r.f32()?;
            let samples = r.u16()?;
            let finite = seconds.is_finite() && travel.is_finite();
            if samples < 2 || !finite || seconds <= 0.0 || travel < 0.0 {
                return Err(BadAsset::Clip(c));
            }
            let moves: Vec<bool> = r.take(joints)?.iter().map(|&m| m != 0).collect();
            let mut rotations = Vec::with_capacity(samples * joints);
            for _ in 0..samples * joints {
                let q = r.array::<8>()?;
                let c =
                    |i: usize| f32::from(i16::from_le_bytes([q[2 * i], q[2 * i + 1]])) / 32767.0;
                rotations.push(Quat::from_xyzw(c(0), c(1), c(2), c(3)).normalize());
            }
            let mut by_joint = Vec::with_capacity(joints);
            for &m in &moves {
                let n = if m { samples } else { 1 };
                let mut t = Vec::with_capacity(n);
                for _ in 0..n {
                    t.push(r.vec3()?);
                }
                by_joint.push(t);
            }
            let translations = (0..samples)
                .flat_map(|s| by_joint.iter().map(move |t| t[s.min(t.len() - 1)]))
                .collect();
            found.push((
                name,
                Track {
                    joints,
                    seconds,
                    travel,
                    samples,
                    rotations,
                    translations,
                },
            ));
        }
        let mut clips = Vec::with_capacity(clip_names.len());
        for want in clip_names {
            let track = found
                .iter()
                .find(|(n, _)| n == want)
                .ok_or(BadAsset::MissingClip(want))?;
            clips.push(track.1.clone());
        }
        let swim = match SWIM_CLIP_NAMES.map(|want| found.iter().find(|(n, _)| n == want)) {
            [Some(idle), Some(forward)] => Some([idle.1.clone(), forward.1.clone()]),
            _ => None,
        };
        let acts = match ACT_CLIP_NAMES.map(|want| found.iter().find(|(n, _)| n == want)) {
            [Some(d), Some(t), Some(r)] => Some([d.1.clone(), t.1.clone(), r.1.clone()]),
            _ => None,
        };

        let count = usize::from(r.u8()?);
        if count == 0 || count > characters.len() {
            return Err(BadAsset::Characters(count));
        }
        let characters = &characters[..count];
        let mut bodies = Vec::with_capacity(count);
        for _ in 0..count {
            let mut body = Self::parse_body(&mut r, &reference, joints, dressed)?;
            if !masked {
                mask_suit(&mut body.albedo);
            }
            if rigged && !parts {
                body.suit();
            }
            bodies.push(body);
        }
        let mut f = Figures {
            #[cfg(test)]
            names,
            joints,
            rig,
            head,
            parents,
            reference,
            clips,
            swim,
            acts,
            bodies,
        };
        if let Some(rig) = f.rig {
            let mut group = vec![None; joints];
            let mut j = rig.chest;
            group[j] = Some(0);
            while let Some(p) = f.parents[j] {
                group[p] = Some(0);
                if p == rig.pelvis {
                    break;
                }
                j = p;
            }
            for limb in [rig.left, rig.right, rig.legs[0], rig.legs[1]] {
                group[limb.upper] = Some(1);
                group[limb.lower] = Some(1);
            }
            let arms = [rig.left, rig.right].map(|arm| {
                // A joint comes after its parent.
                let mut below = vec![false; joints];
                for j in 0..joints {
                    below[j] = j == arm.upper || f.parents[j].is_some_and(|p| below[p]);
                }
                (arm, below)
            });
            for body in &mut f.bodies {
                let mut cut = Mesh {
                    vertices: Vec::new(),
                    indices: Vec::new(),
                };
                for (arm, below) in &arms {
                    let bone = [arm.lower, arm.upper]
                        .map(|j| Vec3::from(body.inverse_bind[j].inverse().translation));
                    body.bare.cut_arm(&mut cut, below, arm.upper, bone);
                }
                body.worn.push((Outfit::Arms, cut));
                body.girth = (0..joints)
                    .map(|j| {
                        let child = (0..joints).find(|&k| f.parents[k] == Some(j))?;
                        Some((group[j]?, body.retarget[child].1.normalize_or(Vec3::Y)))
                    })
                    .collect();
            }
        }
        for &c in characters {
            let lift = f.lowest_in_the_air(c);
            f.bodies[c.slot()].lift = lift;
            let lie = f.lowest_lying(c);
            f.bodies[c.slot()].lie = lie;
        }
        Ok(f)
    }

    fn parse_body(
        r: &mut Reader<'_>,
        reference: &[(Quat, Vec3)],
        joints: usize,
        dressed: bool,
    ) -> Result<Body, BadAsset> {
        let stride = r.f32()?;
        let mut retarget = Vec::with_capacity(joints);
        let mut inverse_bind = Vec::with_capacity(joints);
        for &(ref_r, ref_t) in reference {
            let (rot, t) = r.rest()?;
            let ratio = if ref_t.length() > 1e-6 {
                t.length() / ref_t.length()
            } else {
                1.0
            };
            retarget.push((ref_r.inverse() * rot, t, ratio));
            let rows = [r.vec4()?, r.vec4()?, r.vec4()?];
            inverse_bind.push(affine_from_rows(rows));
        }
        let (bare, worn) = if dressed {
            let mut meshes: Vec<(Outfit, Mesh)> = Vec::new();
            for i in 0..usize::from(r.u8()?) {
                let outfit = *Outfit::ALL
                    .get(usize::from(r.u8()?))
                    .filter(|&&o| o != Outfit::Arms)
                    .ok_or(BadAsset::Outfit(i))?;
                if (outfit == Outfit::Bare) != (i == 0) || meshes.iter().any(|m| m.0 == outfit) {
                    return Err(BadAsset::Outfit(i));
                }
                meshes.push((outfit, Self::parse_mesh(r, joints)?));
            }
            if meshes.is_empty() {
                return Err(BadAsset::Outfit(0));
            }
            let (_, bare) = meshes.remove(0);
            (bare, meshes)
        } else {
            (Self::parse_mesh(r, joints)?, Vec::new())
        };
        let png = r.u32()?;
        let albedo = decode(r.take(png)?).ok_or(BadAsset::Texture)?;
        Ok(Body {
            bare,
            worn,
            albedo,
            inverse_bind,
            retarget,
            stride,
            lift: 0.0,
            lie: 0.0,
            girth: Vec::new(),
        })
    }

    fn parse_mesh(r: &mut Reader<'_>, joints: usize) -> Result<Mesh, BadAsset> {
        let count = r.u32()?;
        let mut vertices = Vec::with_capacity(count.min(u16::MAX.into()));
        for v in 0..count {
            let pos = [r.f32()?, r.f32()?, r.f32()?];
            let normal = r.array::<4>()?.map(|b| b as i8);
            let uv = [r.u16()?, r.u16()?].map(|c| c as u16);
            let bones: [u8; 4] = r.array()?;
            let weights: [u8; 4] = r.array()?;
            let sum: u32 = weights.iter().map(|&w| u32::from(w)).sum();
            if bones.iter().any(|&j| usize::from(j) >= joints) || sum != 255 {
                return Err(BadAsset::Vertex(v));
            }
            vertices.push(SkinVertex {
                pos,
                normal,
                uv,
                joints: bones,
                weights,
            });
        }
        let count = r.u32()?;
        let mut indices = Vec::with_capacity(count.min(1 << 20));
        for i in 0..count {
            let v = r.u16()?;
            if v >= vertices.len() {
                return Err(BadAsset::Index(i));
            }
            indices.push(u16::try_from(v).map_err(|_| BadAsset::Index(i))?);
        }
        Ok(Mesh { vertices, indices })
    }

    pub(crate) fn body(&self, c: Character) -> &Body {
        &self.bodies[c.slot()]
    }

    /// The lowest any of `character`'s outfits reaches below its feet in
    /// `pose`, as a positive distance.
    fn lowest(&self, character: Character, pose: Pose) -> f32 {
        let body = self.body(character);
        let lowest = Outfit::ALL
            .into_iter()
            .filter(|&o| o != Outfit::Arms && body.wears(o))
            .flat_map(|outfit| {
                self.skin(&Figure {
                    character,
                    outfit,
                    feet: Vec3::ZERO,
                    yaw: 0.0,
                    paint: Paint::default(),
                    pose,
                    scale: 1.0,
                })
            })
            .map(|p| p.y)
            .fold(0.0, f32::min);
        -lowest
    }

    /// The lowest the airborne loop reaches below its root, as a positive
    /// distance.
    fn lowest_in_the_air(&self, character: Character) -> f32 {
        let jump = &self.clips[Clip::Jump as usize];
        (0..jump.samples)
            .map(|i| {
                let pose = Pose {
                    air: 1.0,
                    clock: jump.seconds * i as f32 / (jump.samples - 1) as f32,
                    ..Pose::default()
                };
                self.lowest(character, pose)
            })
            .fold(0.0, f32::max)
    }

    /// The lowest a figure lying at rest reaches below its feet, as a
    /// positive distance.
    fn lowest_lying(&self, character: Character) -> f32 {
        self.lowest(
            character,
            Pose {
                fallen: 1.0,
                ..Pose::default()
            },
        )
    }

    /// Takes `figure` standing upright to where its fall puts it: turned
    /// about its feet, onto its back or side, and raised to rest on the
    /// ground.
    fn toppled(&self, figure: &Figure) -> Affine3A {
        let turn = Quat::from_rotation_y(figure.yaw);
        let glide = if self.rig.is_some() {
            smooth(figure.pose.glide)
        } else {
            0.0
        };
        // A flyer pitches forward about its hips to lie along its flight.
        let hips = figure.feet + Vec3::Y * (GLIDE_HIPS * figure.scale);
        let dive = Affine3A::from_translation(hips)
            * Affine3A::from_quat(
                turn * Quat::from_rotation_x(glide * GLIDE_PITCH) * turn.inverse(),
            )
            * Affine3A::from_translation(-hips);
        let fallen = figure.pose.fallen.clamp(0.0, 1.0);
        if fallen == 0.0 {
            return dive;
        }
        let body = self.body(figure.character);
        if figure.character == Character::Spider {
            // A spider crumples where it stands, its legs splayed flat.
            let flat = Vec3::new(1.0, 1.0 - 0.7 * fallen, 1.0);
            return Affine3A::from_translation(figure.feet)
                * Affine3A::from_scale(flat)
                * Affine3A::from_translation(-figure.feet);
        }
        let angle = fallen * std::f32::consts::FRAC_PI_2;
        // +Z is ahead, +X its left: a person tips back, an animal rolls.
        let tip = if self.rig.is_some() {
            Quat::from_rotation_x(-angle)
        } else {
            Quat::from_rotation_z(angle)
        };
        Affine3A::from_translation(figure.feet + Vec3::Y * (body.lie * figure.scale * fallen))
            * Affine3A::from_quat(turn * tip * turn.inverse())
            * Affine3A::from_translation(-figure.feet)
            * dive
    }

    /// Every vertex of `figure` where the GPU puts it.
    pub(crate) fn skin<'a>(&'a self, figure: &Figure) -> impl Iterator<Item = Vec3> + use<'a> {
        let palette = self.palette(figure);
        let body = self.body(figure.character);
        body.mesh(figure.outfit).vertices.iter().map(move |v| {
            let p = Vec3::from_array(v.pos);
            v.joints
                .iter()
                .zip(v.weights)
                .map(|(&j, w)| palette[usize::from(j)].transform_point3(p) * (f32::from(w) / 255.0))
                .sum()
        })
    }

    /// The share of each clip in a figure on the ground at `speed`: rest
    /// fades into walking, walking into jogging, jogging into sprinting.
    fn ground(&self, body: &Body, speed: f32) -> [f32; 5] {
        let mut w = [0.0; 5];
        let mut below = (Clip::Idle, 0.0);
        for c in LOCOMOTION {
            let v = self.clips[c as usize].natural_speed(body.stride);
            if speed < v {
                let t = ((speed - below.1) / (v - below.1)).max(0.0);
                w[below.0 as usize] = 1.0 - t;
                w[c as usize] = t;
                return w;
            }
            below = (c, v);
        }
        w[below.0 as usize] = 1.0;
        w
    }

    /// Each joint's local rotation and translation on `body` in `pose`.
    fn locals(&self, body: &Body, pose: Pose) -> [(Quat, Vec3); JOINTS] {
        // A flyer holds still: the gait gives way to standing at rest.
        let glide = if self.rig.is_some() {
            smooth(pose.glide)
        } else {
            0.0
        };
        let swim = if self.swim.is_some() {
            pose.swim.clamp(0.0, 1.0) * (1.0 - glide)
        } else {
            0.0
        };
        let air = pose.air.clamp(0.0, 1.0) * (1.0 - swim) * (1.0 - glide);
        let mut weights = self
            .ground(body, pose.speed.max(0.0))
            .map(|w| w * (1.0 - air) * (1.0 - swim) * (1.0 - glide));
        weights[Clip::Idle as usize] += glide;
        weights[Clip::Jump as usize] = air;
        let looped = |t: &Track| (pose.clock / t.seconds).rem_euclid(1.0);
        let phase = pose.phase.rem_euclid(1.0);
        let at = [
            looped(&self.clips[Clip::Idle as usize]),
            phase,
            phase,
            phase,
            looped(&self.clips[Clip::Jump as usize]),
        ];
        let mut parts: Vec<(&Track, f32, f32)> = self
            .clips
            .iter()
            .zip(weights)
            .zip(at)
            .map(|((t, w), u)| (t, w, u))
            .collect();
        if let Some([idle, forward]) = &self.swim {
            let along = (pose.speed / STROKING).clamp(0.0, 1.0);
            parts.push((idle, swim * (1.0 - along), looped(idle)));
            parts.push((forward, swim * along, phase));
        }
        if let Some(a) = pose.act {
            // Only on the spot and on the floor: walking or a leap wins.
            let still = 1.0 - (pose.speed / ACT_STILL).clamp(0.0, 1.0);
            let w = a.weight.clamp(0.0, 1.0) * still * (1.0 - air) * (1.0 - swim) * (1.0 - glide);
            let track = match (a.act, &self.acts) {
                (Act::Cheer, _) => Some((&self.clips[Clip::Jump as usize], true)),
                (Act::Dance, Some(t)) => Some((&t[0], true)),
                (Act::Talk, Some(t)) => Some((&t[1], true)),
                (Act::Reach, Some(t)) => Some((&t[2], false)),
                _ => None,
            };
            if let Some((track, looping)) = track
                && w > 0.0
            {
                for p in &mut parts {
                    p.1 *= 1.0 - w;
                }
                let u = a.seconds.max(0.0) / track.seconds;
                let u = if looping {
                    u.rem_euclid(1.0)
                } else {
                    u.min(1.0)
                };
                parts.push((track, w, u));
            }
        }
        let mut out = [(Quat::IDENTITY, Vec3::ZERO); JOINTS];
        for (j, o) in out.iter_mut().enumerate().take(self.joints) {
            let mut q = Vec4::ZERO;
            let mut t = Vec3::ZERO;
            for &(track, w, u) in &parts {
                if w <= 0.0 {
                    continue;
                }
                let (r, p) = track.at(j, u);
                let r = Vec4::from(r);
                q += if q.dot(r) < 0.0 { -r } else { r } * w;
                t += p * w;
            }
            let (turn, rest, ratio) = body.retarget[j];
            *o = (
                Quat::from_vec4(q).normalize() * turn,
                rest + (t - self.reference[j].1) * ratio,
            );
        }
        if let Some(rig) = self.rig {
            let unit = |x: f32| x.clamp(0.0, 1.0);
            self.spread(rig, &mut out, glide);
            match pose.hands {
                Hands::Free => {}
                Hands::Sheath { at, t } => self.sheath(rig, &mut out, at, unit(t)),
                Hands::Bow { raise, pull, fetch } => {
                    self.draw_bow(rig, &mut out, unit(raise), unit(pull), unit(fetch));
                }
                Hands::Stroke { kind, t } => self.stroke(rig, &mut out, kind, unit(t)),
                Hands::Reach(reach) => self.reach_out(rig, &mut out, reach),
            }
        }
        out
    }

    /// Each joint's transform from `locals`, the skeleton set down at
    /// `place`.
    fn posed(&self, locals: &[(Quat, Vec3); JOINTS], place: Affine3A) -> [Affine3A; JOINTS] {
        let mut out = [Affine3A::IDENTITY; JOINTS];
        for (j, &(r, t)) in locals.iter().enumerate().take(self.joints) {
            let local = Affine3A::from_rotation_translation(r, t);
            out[j] = match self.parents[j] {
                Some(p) => out[p] * local,
                None => place * local,
            };
        }
        out
    }

    /// Turns joint `j` by `turn` in the figure's frame, carrying its
    /// children along.
    fn turn(&self, locals: &mut [(Quat, Vec3); JOINTS], j: usize, turn: Quat) {
        let posed = self.posed(locals, Affine3A::IDENTITY);
        let parent = self.parents[j].map_or(Quat::IDENTITY, |p| {
            Quat::from_mat3a(&posed[p].matrix3).normalize()
        });
        let r = &mut locals[j].0;
        *r = (parent.inverse() * turn * parent * *r).normalize();
    }

    /// Bends `arm` so its wrist reaches `target`, the elbow toward `pole`,
    /// as near as the arm's length allows.
    fn reach(&self, locals: &mut [(Quat, Vec3); JOINTS], arm: Arm, target: Vec3, pole: Vec3) {
        let at = |locals: &[(Quat, Vec3); JOINTS], j: usize| -> Vec3 {
            self.posed(locals, Affine3A::IDENTITY)[j].translation.into()
        };
        let (shoulder, elbow, wrist) = (
            at(locals, arm.upper),
            at(locals, arm.lower),
            at(locals, arm.hand),
        );
        let (upper, lower) = (shoulder.distance(elbow), elbow.distance(wrist));
        let to = target - shoulder;
        let reach = to.length().clamp(1e-4, (upper + lower) * 0.999);
        let dir = to.normalize_or(Vec3::Z);
        let bend = pole.reject_from_normalized(dir).normalize_or(Vec3::Y);
        let cos = ((upper * upper + reach * reach - lower * lower) / (2.0 * upper * reach))
            .clamp(-1.0, 1.0);
        let want_elbow = shoulder + (dir * cos + bend * (1.0 - cos * cos).sqrt()) * upper;
        let want_wrist = shoulder + dir * reach;
        let arc = |from: Vec3, to: Vec3| {
            Quat::from_rotation_arc(from.normalize_or(Vec3::Z), to.normalize_or(Vec3::Z))
        };
        self.turn(
            locals,
            arm.upper,
            arc(elbow - shoulder, want_elbow - shoulder),
        );
        let elbow = at(locals, arm.lower);
        let wrist = at(locals, arm.hand);
        self.turn(locals, arm.lower, arc(wrist - elbow, want_wrist - elbow));
    }

    /// Turns the chest by `turn` in the figure's frame, each joint of the
    /// spine up from the hips taking an equal share.
    fn bend(&self, rig: Rig, locals: &mut [(Quat, Vec3); JOINTS], turn: Quat) -> Vec<usize> {
        let spine: Vec<usize> = std::iter::successors(Some(rig.chest), |&j| self.parents[j])
            .take_while(|&j| j != rig.pelvis)
            .collect();
        let share = Quat::IDENTITY.slerp(turn, 1.0 / spine.len() as f32);
        for &j in &spine {
            self.turn(locals, j, share);
        }
        spine
    }

    /// Lets the collarbone `arm` hangs from give toward `target`, on a chest
    /// turned by `chest` from facing ahead. Returns the collarbone.
    fn shrug(
        &self,
        rig: Rig,
        locals: &mut [(Quat, Vec3); JOINTS],
        arm: Arm,
        target: Vec3,
        chest: Quat,
    ) -> Option<usize> {
        let collar = self.parents[arm.upper].filter(|&j| j != rig.chest)?;
        let shoulder = self.at(locals, arm.upper);
        let to = chest.inverse() * (target - shoulder) / self.length(locals, arm).max(1e-4);
        let to = to.clamp_length_max(1.0);
        let out = (chest.inverse() * (shoulder - self.at(locals, collar)))
            .x
            .signum();
        // An arm hanging or held a little off the side moves nothing.
        let forward = (SHRUG_FORWARD * (to.z - 0.15).max(0.0)
            + SHRUG_ACROSS * (-out * to.x).max(0.0)
            + SHRUG_BACK * (to.z + 0.15).min(0.0))
        .min(SHRUG_FORWARD);
        let up = SHRUG_UP * ((to.y + 0.6) / 1.6).max(0.0);
        let turn = Quat::from_rotation_y(-out * forward) * Quat::from_rotation_z(out * up);
        self.turn(locals, collar, chest * turn * chest.inverse());
        Some(collar)
    }

    /// Where joint `j` is in the figure's frame on `locals`.
    fn at(&self, locals: &[(Quat, Vec3); JOINTS], j: usize) -> Vec3 {
        self.posed(locals, Affine3A::IDENTITY)[j].translation.into()
    }

    /// How long `arm` is from shoulder to wrist on `locals`.
    fn length(&self, locals: &[(Quat, Vec3); JOINTS], arm: Arm) -> f32 {
        let posed = self.posed(locals, Affine3A::IDENTITY);
        let p = |j: usize| Vec3::from(posed[j].translation);
        p(arm.upper).distance(p(arm.lower)) + p(arm.lower).distance(p(arm.hand))
    }

    /// Turns `joints` of `locals` `by` of the way to how `to` has them.
    fn blend(
        locals: &mut [(Quat, Vec3); JOINTS],
        to: &[(Quat, Vec3); JOINTS],
        joints: &[usize],
        by: f32,
    ) {
        if by <= 0.0 {
            return;
        }
        for &j in joints {
            locals[j].0 = locals[j].0.slerp(to[j].0, by);
        }
    }

    /// Spreads the limbs `t` of the way to a wingsuit flyer's, as though
    /// standing: arms out wide and a little up, legs apart, head back to
    /// look along the flight once the body pitches forward.
    fn spread(&self, rig: Rig, locals: &mut [(Quat, Vec3); JOINTS], t: f32) {
        if t <= 0.0 {
            return;
        }
        let mut full = *locals;
        self.turn(&mut full, rig.neck, Quat::from_rotation_x(-GLIDE_LOOK));
        let limbs = [
            (rig.left, GLIDE_ARM, Vec3::NEG_Z),
            (
                rig.right,
                GLIDE_ARM * Vec3::new(-1.0, 1.0, 1.0),
                Vec3::NEG_Z,
            ),
            (rig.legs[0], GLIDE_LEG, Vec3::Z),
            (rig.legs[1], GLIDE_LEG * Vec3::new(-1.0, 1.0, 1.0), Vec3::Z),
        ];
        for (limb, way, pole) in limbs {
            let target = self.at(&full, limb.upper) + way.normalize() * self.length(&full, limb);
            self.reach(&mut full, limb, target, pole);
        }
        let [left_leg, right_leg] = rig.legs;
        let joints = [
            rig.neck,
            rig.left.upper,
            rig.left.lower,
            rig.right.upper,
            rig.right.lower,
            left_leg.upper,
            left_leg.lower,
            right_leg.upper,
            right_leg.lower,
        ];
        Self::blend(locals, &full, &joints, t);
    }

    /// Takes a hand `t` of the way from the gait to what is carried at
    /// `sling`.
    fn sheath(&self, rig: Rig, locals: &mut [(Quat, Vec3); JOINTS], sling: Sling, t: f32) {
        let right = Vec3::new(-1.0, 1.0, 1.0);
        let (arm, spot, pole) = match sling {
            Sling::RightShoulder => (rig.right, OVER_SHOULDER * right, UP_ELBOW * right),
            Sling::LeftShoulder => (rig.left, OVER_SHOULDER, UP_ELBOW),
            Sling::Hip => (rig.right, ON_HIP, STROKE_ELBOW),
        };
        let mut full = *locals;
        let target = self.at(locals, arm.upper) + spot * self.length(locals, arm);
        self.reach(&mut full, arm, target, pole);
        Self::blend(locals, &full, &[arm.upper, arm.lower], smooth(t));
    }

    /// Sets the upper body for a bow: the chest turned side-on and the bow
    /// arm out by `raise`, the string hand at the nock, the cheek, or the
    /// quiver as `pull` and `fetch` say.
    fn draw_bow(
        &self,
        rig: Rig,
        locals: &mut [(Quat, Vec3); JOINTS],
        raise: f32,
        pull: f32,
        fetch: f32,
    ) {
        let mut low = *locals;
        let length = self.length(locals, rig.left);
        self.reach(
            &mut low,
            rig.left,
            self.at(locals, rig.left.upper) + BOW_LOW * length,
            BOW_ELBOW,
        );
        let mut full = *locals;
        self.turn(&mut full, rig.chest, Quat::from_rotation_y(DRAW_TWIST));
        self.turn(&mut full, rig.neck, Quat::from_rotation_y(-DRAW_TWIST));
        let out = self.at(&full, rig.left.upper) + BOW_ARM.normalize() * length;
        self.reach(&mut full, rig.left, out, BOW_ELBOW);
        let bow_arm = [rig.chest, rig.neck, rig.left.upper, rig.left.lower];
        if raise <= BOW_READY {
            Self::blend(locals, &low, &bow_arm, raise / BOW_READY);
        } else {
            Self::blend(
                &mut low,
                &full,
                &bow_arm,
                (raise - BOW_READY) / (1.0 - BOW_READY),
            );
            Self::blend(locals, &low, &bow_arm, 1.0);
        }

        let right = Vec3::new(-1.0, 1.0, 1.0);
        let nock = self.at(locals, rig.left.hand) - Vec3::Z * BOW_NOCK;
        let cheek = self.at(locals, rig.head) + CHEEK;
        let quiver = self.at(locals, rig.right.upper)
            + OVER_SHOULDER * right * self.length(locals, rig.right);
        let mut full = *locals;
        let target = nock.lerp(cheek, pull).lerp(quiver, fetch);
        self.reach(
            &mut full,
            rig.right,
            target,
            STRING_ELBOW.lerp(UP_ELBOW * right, fetch),
        );
        let on = (raise / BOW_READY).max(fetch).min(1.0);
        Self::blend(locals, &full, &[rig.right.upper, rig.right.lower], on);
    }

    /// Sets the chest and sword arm `t` of the way through `kind`, the head
    /// kept partly toward ahead.
    fn stroke(&self, rig: Rig, locals: &mut [(Quat, Vec3); JOINTS], kind: Stroke, t: f32) {
        let (weight, k, _) = kind.at(t);
        let mut full = *locals;
        self.turn(&mut full, rig.chest, Quat::from_rotation_y(k.twist));
        self.turn(&mut full, rig.neck, Quat::from_rotation_y(-k.twist * 0.5));
        let target = self.at(&full, rig.right.upper) + k.hand * self.length(&full, rig.right);
        self.reach(&mut full, rig.right, target, STROKE_ELBOW);
        Self::blend(
            locals,
            &full,
            &[rig.chest, rig.neck, rig.right.upper, rig.right.lower],
            weight,
        );
    }

    /// Sets the chest and arms where `r` says, by its weight.
    fn reach_out(&self, rig: Rig, locals: &mut [(Quat, Vec3); JOINTS], r: Reach) {
        let weight = r.weight.clamp(0.0, 1.0);
        if weight <= 0.0 {
            return;
        }
        let lean = r.lean.clamp(-0.5, 1.2);
        let twist = r.twist.clamp(-1.6, 1.6);
        let mut full = *locals;
        let mut joints = Vec::with_capacity(12);
        let crouch = r.crouch.clamp(0.0, 0.6);
        let turn = Quat::from_rotation_y(r.hips.clamp(-1.6, 1.6));
        let feet = r.feet.map(|f| f.filter(|f| f.is_finite()));
        let mut hips = None;
        if crouch > 0.0 || turn != Quat::IDENTITY || feet.iter().any(Option::is_some) {
            let before = self.posed(&full, Affine3A::IDENTITY);
            let drop = crouch * self.length(&full, rig.legs[0]);
            // Down in the figure's frame, as the pelvis's parent has it.
            let down = self.parents[rig.pelvis].map_or(Vec3::NEG_Y * drop, |p| {
                before[p].matrix3.inverse().mul_vec3(Vec3::NEG_Y * drop)
            });
            full[rig.pelvis].1 += down;
            hips = Some(full[rig.pelvis].1);
            if turn != Quat::IDENTITY {
                self.turn(&mut full, rig.pelvis, turn);
                joints.push(rig.pelvis);
            }
            for (leg, step) in rig.legs.into_iter().zip(feet) {
                let length = self.length(&full, leg);
                let foot =
                    Vec3::from(before[leg.hand].translation) + step.unwrap_or(Vec3::ZERO) * length;
                self.reach(&mut full, leg, foot, turn * Vec3::Z);
                // The foot keeps the turn it had, flat on the ground.
                let was = Quat::from_mat3a(&before[leg.hand].matrix3).normalize();
                let now = self.posed(&full, Affine3A::IDENTITY)[leg.hand];
                let now = Quat::from_mat3a(&now.matrix3).normalize();
                self.turn(&mut full, leg.hand, (was * now.inverse()).normalize());
                joints.extend([leg.upper, leg.lower, leg.hand]);
            }
        }
        let look = r.look.filter(|a| a.is_finite()).map(|a| a.clamp(-1.7, 1.7));
        if twist != 0.0 || lean != 0.0 || look.is_some() || turn != Quat::IDENTITY {
            let chest = Quat::from_rotation_y(twist) * Quat::from_rotation_x(lean);
            joints.extend(self.bend(rig, &mut full, chest));
            // Turns are in the figure's frame: undo the chest's and the
            // hips', then look.
            let neck = look.map_or(
                Quat::from_rotation_x(-lean * 0.7) * Quat::from_rotation_y(-twist * 0.5),
                |a| Quat::from_rotation_y(a) * (chest * turn).inverse(),
            );
            self.turn(&mut full, rig.neck, neck);
            joints.push(rig.neck);
        }
        let chest = Quat::from_rotation_y(twist) * Quat::from_rotation_x(lean) * turn;
        for (arm, hand, elbow) in [
            (rig.left, r.left, r.left_elbow),
            (rig.right, r.right, r.right_elbow),
        ] {
            if let Some(hand) = hand.filter(|h| h.is_finite()) {
                let target = self.at(&full, arm.upper) + hand * self.length(&full, arm);
                joints.extend(self.shrug(rig, &mut full, arm, target, chest));
                self.reach(&mut full, arm, target, elbow);
                joints.extend([arm.upper, arm.lower]);
            }
        }
        Self::blend(locals, &full, &joints, weight);
        if let Some(hips) = hips {
            locals[rig.pelvis].1 = locals[rig.pelvis].1.lerp(hips, weight);
        }
    }

    /// Each joint's transform in the world for `figure`.
    fn world(&self, figure: &Figure) -> [Affine3A; JOINTS] {
        let body = self.body(figure.character);
        let place = self.toppled(figure)
            * Affine3A::from_scale_rotation_translation(
                Vec3::splat(figure.scale),
                Quat::from_rotation_y(figure.yaw),
                figure.feet
                    + Vec3::Y * (body.lift * figure.scale * figure.pose.air.clamp(0.0, 1.0)),
            );
        let mut locals = self.locals(body, figure.pose);
        if let Some(rig) = self.rig {
            // The collarbones shorten, bringing the arms in.
            let k = figure.paint.shoulders.clamp(0.5, 1.5);
            for arm in [rig.left, rig.right] {
                locals[arm.upper].1 *= k;
            }
        }
        self.posed(&locals, place)
    }

    /// Each bone's transform from the bind pose to where `figure` puts it in
    /// the world.
    pub(crate) fn palette(&self, figure: &Figure) -> [Affine3A; JOINTS] {
        let body = self.body(figure.character);
        let mut out = self.world(figure);
        for (j, (o, ibm)) in out.iter_mut().zip(&body.inverse_bind).enumerate() {
            if let Some(&Some((group, along))) = body.girth.get(j) {
                // Thicker across the bone, as long along it.
                let k = figure.paint.girth[group].clamp(0.5, 2.0);
                let across = Mat3::IDENTITY
                    - Mat3::from_cols(along * along.x, along * along.y, along * along.z);
                *o *= Affine3A::from_mat3(Mat3::IDENTITY + across * (k - 1.0));
            }
            if self.rig.is_some_and(|rig| rig.head == j) {
                *o *= Affine3A::from_scale(Vec3::splat(figure.paint.head.clamp(0.5, 1.5)));
            }
            *o *= *ibm;
        }
        out
    }

    /// Where `figure`'s clothes end on its body (see `Lines`).
    pub(crate) fn lines(&self, figure: &Figure) -> Lines {
        let (Some(rig), body) = (self.rig, self.body(figure.character)) else {
            return [0.0; 5];
        };
        let at = |j: usize| body.inverse_bind[j].inverse().translation;
        let along = |[a, b, c]: [f32; 3], t: f32| {
            if t < 1.0 {
                a + (b - a) * t
            } else {
                b + (c - b) * (t - 1.0)
            }
        };
        let cut = figure.paint.cut;
        let arm = rig.left;
        let leg = rig.legs[0];
        let ankle = at(leg.hand).y;
        [
            along(
                [arm.upper, arm.lower, arm.hand].map(|j| at(j).x.abs()),
                cut.sleeve.clamp(-1.0, 2.0),
            ),
            along(
                [at(rig.pelvis).y, at(rig.chest).y, at(rig.chest).y],
                cut.waist.clamp(-0.6, 1.0),
            ),
            along(
                [leg.upper, leg.lower, leg.hand].map(|j| at(j).y),
                cut.leg.clamp(0.0, 2.0),
            ),
            along(
                [at(rig.neck).y, at(rig.head).y, at(rig.head).y],
                cut.collar.clamp(0.0, 1.0),
            ),
            ankle + (at(leg.lower).y - ankle) * 0.1,
        ]
    }
}

/// Sets each texel's alpha to how much it is a version 1 body's suit: dark
/// grey of low saturation, by the same measure its shader once used.
fn mask_suit(image: &mut Image) {
    let linear = |c: u8| {
        let c = f32::from(c) / 255.0;
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    let smoothstep = |a: f32, b: f32, x: f32| {
        let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    for t in image.pixels.chunks_exact_mut(4) {
        let [r, g, b] = [t[0], t[1], t[2]].map(linear);
        let hi = r.max(g).max(b);
        let lo = r.min(g).min(b);
        let saturation = (hi - lo) / hi.max(1e-4);
        let suit = (1.0 - smoothstep(0.25, 0.4, saturation)) * (1.0 - smoothstep(0.12, 0.2, hi));
        t[3] = (suit * 255.0).round() as u8;
    }
}

/// A PNG as RGBA8, if it is square with a power-of-two side.
pub(crate) fn decode(png_bytes: &[u8]) -> Option<Image> {
    let mut decoder = png::Decoder::new(std::io::Cursor::new(png_bytes));
    decoder.set_transformations(png::Transformations::normalize_to_color8());
    let mut reader = decoder.read_info().ok()?;
    let mut buf = vec![0; reader.output_buffer_size()?];
    let info = reader.next_frame(&mut buf).ok()?;
    let (w, h) = (info.width, info.height);
    if w != h || !w.is_power_of_two() {
        return None;
    }
    let texels = (w * h) as usize;
    let pixels = match info.color_type {
        png::ColorType::Rgba => buf.get(..texels * 4)?.to_vec(),
        png::ColorType::Rgb => buf
            .get(..texels * 3)?
            .chunks_exact(3)
            .flat_map(|c| [c[0], c[1], c[2], 255])
            .collect(),
        _ => return None,
    };
    Some(Image { size: w, pixels })
}

/// The first three rows of an affine transform's 4x4 matrix.
pub(crate) fn rows(a: &Affine3A) -> [Vec4; 3] {
    let m = glam::Mat4::from(*a);
    [m.row(0), m.row(1), m.row(2)]
}

fn affine_from_rows([r0, r1, r2]: [Vec4; 3]) -> Affine3A {
    Affine3A::from_mat4(glam::Mat4::from_cols(
        Vec4::new(r0.x, r1.x, r2.x, 0.0),
        Vec4::new(r0.y, r1.y, r2.y, 0.0),
        Vec4::new(r0.z, r1.z, r2.z, 0.0),
        Vec4::new(r0.w, r1.w, r2.w, 1.0),
    ))
}

#[cfg(test)]
mod tests {
    use std::f32::consts::PI;

    use super::*;
    use crate::draw::{AVATAR_HEIGHT, facing};

    fn figure(character: Character, feet: Vec3, yaw: f32, pose: Pose) -> Figure {
        Figure {
            character,
            outfit: Outfit::Bare,
            feet,
            yaw,
            paint: Paint::default(),
            pose,
            scale: 1.0,
        }
    }

    /// Every vertex where the GPU would put it.
    fn skin(f: &Figure) -> Vec<Vec3> {
        figures().skin(f).collect()
    }

    /// The whole bodies the embedded asset dresses `c` in, `Bare` first.
    fn worn(c: Character) -> impl Iterator<Item = Outfit> {
        Outfit::ALL
            .into_iter()
            .filter(move |&o| o != Outfit::Arms && family(c).expect("embedded").body(c).wears(o))
    }

    fn joint_index(name: &str) -> usize {
        figures()
            .names
            .iter()
            .position(|n| n == name)
            .unwrap_or_else(|| panic!("no joint {name}"))
    }

    /// Where joint `name` sits in the world for `f`.
    fn joint_at(f: &Figure, name: &str) -> Vec3 {
        let m = figures();
        let j = joint_index(name);
        (m.palette(f)[j] * m.body(f.character).inverse_bind[j].inverse())
            .translation
            .into()
    }

    fn natural(character: Character, c: Clip) -> f32 {
        figures().clips[c as usize].natural_speed(figures().body(character).stride)
    }

    fn walking(phase: f32, speed: f32) -> Pose {
        Pose {
            phase,
            speed,
            ..Pose::default()
        }
    }

    fn holding(hands: Hands, pose: Pose) -> Pose {
        Pose { hands, ..pose }
    }

    /// The arms in a spread of everything they do.
    fn every_hands() -> Vec<Hands> {
        let mut out = vec![Hands::Free];
        for t in [0.3, 1.0] {
            for at in [Sling::RightShoulder, Sling::LeftShoulder, Sling::Hip] {
                out.push(Hands::Sheath { at, t });
            }
        }
        for (raise, pull, fetch) in [
            (0.0, 0.0, 0.0),
            (0.3, 0.1, 0.0),
            (1.0, 1.0, 0.0),
            (1.0, 0.0, 1.0),
            (0.5, 0.5, 0.5),
        ] {
            out.push(Hands::Bow { raise, pull, fetch });
        }
        for kind in Stroke::ALL {
            for t in [0.1, 0.25, 0.5, 0.7, 0.9] {
                out.push(Hands::Stroke { kind, t });
            }
        }
        for (left, right, twist, lean, weight) in [
            (
                Some(Vec3::new(-0.3, -0.4, 0.6)),
                Some(Vec3::new(0.3, -0.4, 0.6)),
                0.0,
                0.3,
                1.0,
            ),
            (None, Some(Vec3::new(-0.1, 0.95, 0.1)), -0.8, -0.1, 1.0),
            (Some(Vec3::new(0.2, 0.9, 0.3)), None, 0.6, 0.8, 0.5),
        ] {
            out.push(Hands::Reach(Reach {
                left,
                right,
                twist,
                lean,
                weight,
                ..Reach::default()
            }));
        }
        out
    }

    #[test]
    fn the_head_looks_where_it_is_asked_whatever_the_chest_does() {
        for c in Character::HUMANS {
            let head = |reach: Reach| {
                let f = figure(
                    c,
                    Vec3::ZERO,
                    0.0,
                    holding(Hands::Reach(reach), Pose::default()),
                );
                Quat::from_mat3a(&joint(&f, Joint::Head).unwrap().matrix3).normalize()
            };
            let rest = head(Reach::default());
            for (twist, look) in [(0.0, 1.2), (1.1, 1.5), (-0.8, 0.3), (0.6, -1.0)] {
                for lean in [0.0, 0.4] {
                    let turned = head(Reach {
                        twist,
                        lean,
                        look: Some(look),
                        ..Reach::default()
                    }) * rest.inverse();
                    let d = turned * Vec3::Z;
                    let yaw = d.x.atan2(d.z);
                    assert!(
                        (yaw - look).abs() < 0.08,
                        "{c:?} twist {twist} lean {lean} look {look}: the head turned {yaw}"
                    );
                    assert!(
                        d.y.abs() < 0.12,
                        "{c:?} lean {lean}: the gaze is level, not {}",
                        d.y
                    );
                }
            }
        }
    }

    #[test]
    fn a_crouch_lowers_the_hips_and_keeps_the_feet_planted() {
        for c in Character::HUMANS {
            let at = |crouch: f32, j: Joint| {
                let hands = Hands::Reach(Reach {
                    crouch,
                    ..Reach::default()
                });
                own(c, 0.8, Pose::default(), hands, j)
            };
            let (hips, low) = (at(0.0, Joint::Hips), at(0.35, Joint::Hips));
            assert!(
                low.y < hips.y - 0.08,
                "{c:?} the hips sink: {hips} to {low}"
            );
            for foot in [Joint::LeftFoot, Joint::RightFoot] {
                let (a, b) = (at(0.0, foot), at(0.35, foot));
                assert!(a.distance(b) < 0.01, "{c:?} {foot:?} stays put: {a} to {b}");
            }
            let head = (at(0.0, Joint::Head), at(0.35, Joint::Head));
            assert!(
                head.1.y < head.0.y - 0.08,
                "{c:?} the head comes down with it"
            );
        }
    }

    #[test]
    fn a_foot_goes_where_it_is_asked_and_the_knee_bends_forward() {
        for c in Character::HUMANS {
            let at = |r: Reach, j: Joint| own(c, 0.8, Pose::default(), Hands::Reach(r), j);
            let still = Reach::default();
            let stride = Reach {
                feet: [
                    Some(Vec3::new(0.0, 0.0, 0.5)),
                    Some(Vec3::new(0.0, 0.0, -0.2)),
                ],
                crouch: 0.15,
                ..Reach::default()
            };
            let leg = at(still, Joint::Hips).y - at(still, Joint::LeftFoot).y;
            for (foot, knee, along) in [
                (Joint::LeftFoot, Joint::LeftKnee, 0.5),
                (Joint::RightFoot, Joint::RightKnee, -0.2),
            ] {
                let (a, b) = (at(still, foot), at(stride, foot));
                let moved = (b - a) / leg;
                assert!(
                    (moved.z - along).abs() < 0.08 && moved.y.abs() < 0.05,
                    "{c:?} {foot:?} moved {moved}, not {along} ahead"
                );
                let (hips, k, f) = (at(stride, Joint::Hips), at(stride, knee), b);
                let line = hips.lerp(f, ((k.y - hips.y) / (f.y - hips.y)).clamp(0.0, 1.0));
                assert!(
                    k.z > line.z - 0.01,
                    "{c:?} {knee:?} bends forward: {k} by {line}"
                );
            }
        }
    }

    #[test]
    fn the_hips_turn_and_the_planted_feet_stay() {
        for c in Character::HUMANS {
            let at = |r: Reach, j: Joint| own(c, 0.8, Pose::default(), Hands::Reach(r), j);
            let still = Reach::default();
            let turned = Reach {
                hips: 0.6,
                ..Reach::default()
            };
            let across = |r: Reach| at(r, Joint::LeftShoulder) - at(r, Joint::RightShoulder);
            let (a, b) = (across(still), across(turned));
            let by = a.z.atan2(a.x) - b.z.atan2(b.x);
            assert!((by - 0.6).abs() < 0.12, "{c:?} the shoulders turned {by}");
            for foot in [Joint::LeftFoot, Joint::RightFoot] {
                let (a, b) = (at(still, foot), at(turned, foot));
                assert!(a.distance(b) < 0.01, "{c:?} {foot:?} stays put: {a} to {b}");
            }
        }
    }

    #[test]
    fn knees_and_elbows_sit_partway_down_each_limb() {
        for c in Character::HUMANS {
            let at = |j: Joint| {
                let hands = Hands::Reach(Reach {
                    crouch: 0.3,
                    ..Reach::default()
                });
                own(c, 0.8, Pose::default(), hands, j)
            };
            let hips = at(Joint::Hips);
            for (top, mid, end) in [
                (Joint::LeftShoulder, Joint::LeftElbow, Joint::LeftHand),
                (Joint::RightShoulder, Joint::RightElbow, Joint::RightHand),
                (Joint::Hips, Joint::LeftKnee, Joint::LeftFoot),
                (Joint::Hips, Joint::RightKnee, Joint::RightFoot),
            ] {
                let (a, m, b) = (at(top), at(mid), at(end));
                assert!(
                    m.y < a.y && m.y > b.y,
                    "{c:?} {mid:?} is between {top:?} and {end:?}: {a} {m} {b}"
                );
            }
            for (knee, foot) in [
                (Joint::LeftKnee, Joint::LeftFoot),
                (Joint::RightKnee, Joint::RightFoot),
            ] {
                let (k, f) = (at(knee), at(foot));
                assert!(
                    k.z > f.z.min(hips.z) - 0.02,
                    "{c:?} {knee:?} bends forward: {k} over {f}"
                );
            }
        }
    }

    #[test]
    fn a_reach_puts_each_hand_where_it_asks() {
        for c in Character::HUMANS {
            for gait in [Pose::default(), walking(0.3, 2.0)] {
                let at = |h: Hands, j: Joint| own(c, 0.5, gait, h, j);
                let shoulders = (
                    at(Hands::Free, Joint::LeftShoulder),
                    at(Hands::Free, Joint::RightShoulder),
                );
                let up = Hands::Reach(Reach {
                    right: Some(Vec3::new(-0.1, 0.95, 0.1)),
                    ..Reach::default()
                });
                let hand = at(up, Joint::RightHand);
                let head = at(Hands::Free, Joint::Head);
                assert!(
                    hand.y > head.y,
                    "{c:?} the right hand goes up over the head: {hand}, shoulder {}, head {head}",
                    shoulders.1
                );
                assert_eq!(
                    at(up, Joint::LeftHand),
                    at(Hands::Free, Joint::LeftHand),
                    "{c:?} the left arm keeps the gait"
                );
                let ahead = Hands::Reach(Reach {
                    left: Some(Vec3::new(-0.35, -0.3, 0.8)),
                    right: Some(Vec3::new(0.35, -0.3, 0.8)),
                    ..Reach::default()
                });
                let (l, r) = (at(ahead, Joint::LeftHand), at(ahead, Joint::RightHand));
                let arm = shoulders.1.distance(at(Hands::Free, Joint::RightHand));
                assert!(
                    l.z > shoulders.0.z + arm * 0.4 && r.z > shoulders.1.z + arm * 0.4,
                    "{c:?} both out ahead: {l} {r}, arm {arm}, shoulders {shoulders:?}"
                );
                assert!(
                    l.distance(r) < shoulders.0.distance(shoulders.1) * 0.6,
                    "{c:?} brought together, as on a handle: {l} {r}"
                );
                let none = Hands::Reach(Reach {
                    weight: 0.0,
                    ..match ahead {
                        Hands::Reach(r) => r,
                        _ => unreachable!(),
                    }
                });
                assert_eq!(
                    at(none, Joint::RightHand),
                    at(Hands::Free, Joint::RightHand),
                    "{c:?} weight 0 is the gait"
                );
            }
        }
    }

    #[test]
    fn a_shoulder_gives_toward_the_hand_and_rests_when_it_hangs() {
        for c in Character::HUMANS {
            for (hand, shoulder, out) in [
                (Joint::LeftHand, Joint::LeftShoulder, 1.0),
                (Joint::RightHand, Joint::RightShoulder, -1.0),
            ] {
                let at = |r: Reach, j: Joint| own(c, 0.8, Pose::default(), Hands::Reach(r), j);
                let to = |v: Vec3| {
                    let v = Some(v * Vec3::new(out, 1.0, 1.0));
                    let (left, right) = if out > 0.0 { (v, None) } else { (None, v) };
                    Reach {
                        left,
                        right,
                        ..Reach::default()
                    }
                };
                let rest = at(Reach::default(), shoulder);
                let elbow = match hand {
                    Joint::LeftHand => Joint::LeftElbow,
                    _ => Joint::RightElbow,
                };
                let bent = at(Reach::default(), elbow);
                let arm = rest.distance(bent) + bent.distance(at(Reach::default(), hand));
                let gives = |v: Vec3| (at(to(v), shoulder) - rest) / arm * Vec3::new(out, 1.0, 1.0);

                let hanging = gives(Vec3::NEG_Y);
                assert!(hanging.length() < 0.01, "{c:?} {hand:?} hanging: {hanging}");
                let ahead = gives(Vec3::Z * 0.9);
                assert!(ahead.z > 0.05, "{c:?} {hand:?} ahead: {ahead}");
                let across = gives(Vec3::new(-0.7, -0.2, 0.3));
                assert!(across.z > 0.05, "{c:?} {hand:?} across: {across}");
                let behind = gives(Vec3::new(0.2, -0.3, -0.7));
                assert!(behind.z < -0.02, "{c:?} {hand:?} behind: {behind}");
                let above = gives(Vec3::Y * 0.9);
                assert!(above.y > 0.05, "{c:?} {hand:?} above: {above}");

                // However the shoulder gives, the hand is where it was asked.
                for v in [Vec3::Z * 0.8, Vec3::new(-0.6, -0.3, 0.4), Vec3::Y * 0.8] {
                    let want = rest + v * Vec3::new(out, 1.0, 1.0) * arm;
                    let got = at(to(v), hand);
                    assert!(
                        got.distance(want) < 0.01 * arm,
                        "{c:?} {hand:?} at {got}, not {want}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_whole_spine_shares_a_turn() {
        for c in Character::HUMANS {
            let heading = |twist: f32, name: &str| {
                let hands = Hands::Reach(Reach {
                    twist,
                    ..Reach::default()
                });
                let f = figure(c, Vec3::ZERO, 0.0, holding(hands, Pose::default()));
                let m = figures().world(&f)[joint_index(name)].matrix3;
                Quat::from_mat3a(&m).normalize()
            };
            let mut last = 0.0;
            for (name, want) in [("spine_01", 0.3), ("spine_02", 0.6), ("spine_03", 0.9)] {
                let d = heading(0.9, name) * heading(0.0, name).inverse() * Vec3::Z;
                let by = d.x.atan2(d.z);
                assert!((by - want).abs() < 0.02, "{c:?} {name} turned {by}");
                assert!(by > last, "{c:?} {name} turns past the one below");
                last = by;
            }
        }
    }

    fn phases() -> impl Iterator<Item = f32> {
        (0..40).map(|i| i as f32 / 40.0)
    }

    fn low(points: &[Vec3]) -> f32 {
        points.iter().map(|p| p.y).fold(f32::INFINITY, f32::min)
    }

    fn high(points: &[Vec3]) -> f32 {
        points.iter().map(|p| p.y).fold(f32::NEG_INFINITY, f32::max)
    }

    #[test]
    fn every_figure_lies_within_its_reach_of_its_feet() {
        load_packs();
        let feet = Vec3::new(1.0, 2.0, -3.0);
        let mut farthest: f32 = 0.0;
        for c in Character::ALL {
            let poses = phases()
                .flat_map(|p| [walking(p, 1.4), walking(p, 4.0), walking(p, 7.0)])
                .chain([0.0, 0.5, 1.0].map(|t| Pose {
                    air: t,
                    fallen: t,
                    ..Pose::default()
                }))
                .chain(
                    every_hands()
                        .into_iter()
                        .map(|h| holding(h, walking(0.2, 3.0))),
                );
            for pose in poses {
                for yaw in [0.0, 1.0, -2.5] {
                    for outfit in worn(c) {
                        let f = Figure {
                            outfit,
                            ..figure(c, feet, yaw, pose)
                        };
                        for p in family(c).expect("embedded").skin(&f) {
                            farthest = farthest.max(p.distance(feet));
                        }
                    }
                }
            }
        }
        assert!(farthest <= FIGURE_REACH, "{farthest}");
        assert!(farthest > 0.6 * FIGURE_REACH, "{farthest}: reach is loose");
    }

    #[test]
    fn fog_hides_a_figure_only_wholly_past_its_end() {
        let f = |z: f32| figure(Character::Man, Vec3::new(0.0, 0.0, z), 0.0, Pose::default());
        let cut = FogCut {
            eye: Vec3::ZERO,
            end: 100.0,
            lean: 0.0,
        };
        assert!(f(103.0).hidden_by_fog(&cut));
        assert!(!f(102.0).hidden_by_fog(&cut));
    }

    #[test]
    fn the_embedded_figures_parse() {
        let m = Figures::parse(ASSET).unwrap();
        assert_eq!(m.names.len(), JOINTS);
        assert_eq!(m.clips.len(), CLIP_NAMES.len());
        for c in Character::HUMANS {
            let b = m.body(c);
            for outfit in worn(c) {
                let mesh = b.mesh(outfit);
                assert!(mesh.vertices.len() > 1000 && mesh.indices.len().is_multiple_of(3));
                assert!(
                    mesh.vertices.iter().all(|v| v
                        .weights
                        .iter()
                        .map(|&w| u32::from(w))
                        .sum::<u32>()
                        == 255)
                );
                // The body without its hairstyles, which rise above it.
                let (hair, bind): (Vec<&SkinVertex>, Vec<&SkinVertex>) = mesh
                    .vertices
                    .iter()
                    .partition(|v| v.normal[3] as u8 >= part::HAIR);
                let bind: Vec<Vec3> = bind.iter().map(|v| Vec3::from_array(v.pos)).collect();
                let hair: Vec<Vec3> = hair.iter().map(|v| Vec3::from_array(v.pos)).collect();
                assert!(
                    hair.is_empty() || high(&hair) < AVATAR_HEIGHT + 0.1,
                    "{c:?} hair {}",
                    high(&hair)
                );
                assert!(low(&bind).abs() < 0.01, "{c:?} {outfit:?} {}", low(&bind));
                let top = high(&bind);
                if outfit == Outfit::Bare {
                    assert!((top - AVATAR_HEIGHT).abs() < 1e-3, "{c:?} {top}");
                } else {
                    assert!(top <= AVATAR_HEIGHT + 0.05, "{c:?} {outfit:?} {top}");
                }
            }
            assert_eq!(
                b.albedo.pixels.len(),
                (b.albedo.size * b.albedo.size * 4) as usize
            );
        }
        for c in LOCOMOTION {
            assert!(m.clips[c as usize].travel > 0.0, "{c:?} travels");
        }
    }

    #[test]
    fn truncated_or_foreign_bytes_are_refused() {
        let bytes = ASSET;
        assert_eq!(
            Figures::parse(&bytes[..bytes.len() - 1]).unwrap_err(),
            BadAsset::Truncated
        );
        assert_eq!(
            Figures::parse(b"GLTF\x01\0\0\0").unwrap_err(),
            BadAsset::Magic
        );
        assert_eq!(Figures::parse(&[]).unwrap_err(), BadAsset::Truncated);
    }

    #[test]
    fn a_version_one_suit_is_masked_for_dye_and_skin_is_not() {
        let mut image = Image {
            size: 2,
            pixels: [
                [40, 40, 44, 255],    // dark grey suit
                [200, 140, 100, 255], // skin
                [97, 66, 31, 255],    // saturated brown
                [230, 230, 230, 255], // pale grey
            ]
            .concat(),
        };
        mask_suit(&mut image);
        let alpha: Vec<u8> = image.pixels.iter().skip(3).step_by(4).copied().collect();
        assert_eq!(alpha, [255, 0, 0, 0]);
    }

    #[test]
    fn an_unknown_version_is_refused() {
        let mut bytes = ASSET.to_vec();
        bytes[4] = 5;
        assert_eq!(Figures::parse(&bytes).unwrap_err(), BadAsset::Magic);
    }

    /// A person from before version 4 is painted as one suit; one from
    /// version 4 by the parts its asset gives; an animal keeps its own.
    #[test]
    fn people_without_parts_wear_a_suit_and_animals_keep_their_colours() {
        let parts = |f: &Figures, c: Character| -> std::collections::BTreeSet<u8> {
            f.body(c)
                .bare
                .vertices
                .iter()
                .map(|v| v.normal[3] as u8)
                .collect()
        };
        let old = Figures::parse(crate::fixture::FIGURES_V1).unwrap();
        for c in Character::HUMANS {
            assert_eq!(parts(&old, c), [part::SUIT].into(), "{c:?}");
        }
        let new = figures();
        for c in Character::HUMANS {
            let found = parts(new, c);
            assert!(
                found.contains(&part::BODY) && !found.contains(&part::SUIT),
                "{c:?}: {found:?}"
            );
        }
        for (c, beasts) in Character::BEASTS
            .iter()
            .zip(&crate::assets::loaded().beasts)
        {
            assert_eq!(parts(beasts, *c), [part::AS_IS].into(), "{c:?}");
        }
    }

    /// The embedded people's asset as version 3, each body's `Bare` mesh
    /// stored once per entry of `outfits` under that outfit's index.
    fn dressed_as(outfits: &[u8]) -> Vec<u8> {
        let mut r = Reader::new(ASSET);
        r.take(4).unwrap();
        let version = r.u32().unwrap();
        let joints = r.u16().unwrap();
        for _ in 0..joints {
            r.name().unwrap();
            r.take(1 + 28).unwrap();
        }
        for _ in 0..r.u8().unwrap() {
            r.name().unwrap();
            r.take(8).unwrap();
            let samples = r.u16().unwrap();
            let moving = r.take(joints).unwrap().iter().filter(|&&m| m != 0).count();
            r.take(samples * joints * 8 + (moving * samples + joints - moving) * 12)
                .unwrap();
        }
        let mut out = b"LSFG".to_vec();
        out.extend(3u32.to_le_bytes());
        out.extend(&ASSET[8..r.at]);
        let characters = r.u8().unwrap();
        out.push(characters);
        let mesh = |r: &mut Reader<'_>| {
            let start = r.at;
            let n = r.u32().unwrap();
            r.take(n * 28).unwrap();
            let n = r.u32().unwrap();
            r.take(n * 2).unwrap();
            ASSET[start..r.at].to_vec()
        };
        for _ in 0..characters {
            let start = r.at;
            r.take(4 + joints * (28 + 48)).unwrap();
            out.extend(&ASSET[start..r.at]);
            let bare = if version == 3 {
                let meshes: Vec<Vec<u8>> = (0..r.u8().unwrap())
                    .map(|_| {
                        r.u8().unwrap();
                        mesh(&mut r)
                    })
                    .collect();
                meshes[0].clone()
            } else {
                mesh(&mut r)
            };
            out.push(outfits.len() as u8);
            for &o in outfits {
                out.push(o);
                out.extend(&bare);
            }
            let start = r.at;
            let png = r.u32().unwrap();
            r.take(png).unwrap();
            out.extend(&ASSET[start..r.at]);
        }
        out
    }

    #[test]
    fn a_body_without_an_outfit_wears_bare_in_its_place() {
        let peasant = Outfit::Peasant as u8;
        let m = Figures::parse(&dressed_as(&[0, peasant])).unwrap();
        for c in Character::HUMANS {
            let b = m.body(c);
            assert!(b.wears(Outfit::Peasant) && !b.wears(Outfit::Ranger));
            assert!(std::ptr::eq(b.mesh(Outfit::Ranger), b.mesh(Outfit::Bare)));
            assert!(!std::ptr::eq(b.mesh(Outfit::Peasant), b.mesh(Outfit::Bare)));
            for o in [Outfit::Guard, Outfit::Smith] {
                assert!(std::ptr::eq(b.mesh(o), b.mesh(Outfit::Peasant)), "{o:?}");
            }
        }
        let bare = Figures::parse(&dressed_as(&[0])).unwrap();
        for c in Character::HUMANS {
            let b = bare.body(c);
            assert!(std::ptr::eq(b.mesh(Outfit::Guard), b.mesh(Outfit::Bare)));
        }
        for c in Character::BEASTS {
            let f = family(c).expect("embedded");
            let b = f.body(c);
            assert!(!b.wears(Outfit::Peasant));
            assert!(std::ptr::eq(b.mesh(Outfit::Peasant), b.mesh(Outfit::Bare)));
        }
    }

    #[test]
    fn arms_are_worn_alone_and_run_on_past_the_shoulder() {
        for c in Character::HUMANS {
            let f = family(c).expect("embedded");
            let (rig, b) = (f.rig.unwrap(), f.body(c));
            let (arms, bare) = (b.mesh(Outfit::Arms), b.mesh(Outfit::Bare));
            assert!(arms.indices.len() * 2 < bare.indices.len(), "{c:?}");
            for arm in [rig.left, rig.right] {
                let at = |j: usize| Vec3::from(b.inverse_bind[j].inverse().translation);
                let (shoulder, elbow) = (at(arm.upper), at(arm.lower));
                let along = |v: &SkinVertex| {
                    (Vec3::from(v.pos) - shoulder).dot(elbow - shoulder)
                        / shoulder.distance_squared(elbow)
                };
                let of = |v: &&SkinVertex| usize::from(v.joints[0]) == arm.upper;
                let ends: Vec<f32> = arms.vertices.iter().filter(of).map(along).collect();
                let past = ends.iter().filter(|&&t| (t + SLEEVE_PAST).abs() < 1e-3);
                assert!(past.count() > 5, "{c:?} has no tube past its shoulder");
                assert!(ends.iter().any(|&t| t > 0.5), "{c:?} has no upper arm");
            }
            let on_arm = |j: usize| {
                let mut j = Some(j);
                std::iter::from_fn(|| {
                    let now = j?;
                    j = f.parents[now];
                    Some(now)
                })
                .any(|j| j == rig.left.upper || j == rig.right.upper)
            };
            for v in &arms.vertices {
                let on = v.joints.iter().zip(v.weights);
                let off = on.filter(|&(&j, _)| !on_arm(j.into()));
                let off: u32 = off.map(|(_, w)| u32::from(w)).sum();
                assert!(off <= 255 - ARM_WEIGHT, "{c:?} shows its trunk");
            }
        }
    }

    #[test]
    fn a_body_must_start_bare_and_wear_each_outfit_once() {
        let (peasant, ranger) = (Outfit::Peasant as u8, Outfit::Ranger as u8);
        assert!(Figures::parse(&dressed_as(&[0, ranger, peasant])).is_ok());
        for (outfits, at) in [
            (&[peasant][..], 0),
            (&[0, 0][..], 1),
            (&[0, ranger, ranger][..], 2),
            (&[0, Outfit::ALL.len() as u8][..], 1),
            (&[][..], 0),
        ] {
            assert_eq!(
                Figures::parse(&dressed_as(outfits)).unwrap_err(),
                BadAsset::Outfit(at),
                "{outfits:?}"
            );
        }
    }

    #[test]
    fn every_outfit_stands_on_its_feet_and_leaves_the_ground_in_the_air() {
        for c in Character::HUMANS {
            for outfit in worn(c) {
                let feet = Vec3::new(1.0, 2.0, -3.0);
                let at = |pose: Pose| {
                    skin(&Figure {
                        outfit,
                        ..figure(c, feet, 0.4, pose)
                    })
                };
                let rest = low(&at(Pose::default())) - feet.y;
                assert!(rest.abs() < 0.02, "{c:?} {outfit:?} at rest: {rest}");
                for clock in [0.0, 0.6, 1.3] {
                    let air = low(&at(Pose {
                        air: 1.0,
                        clock,
                        ..Pose::default()
                    })) - feet.y;
                    assert!(air > -0.02, "{c:?} {outfit:?} in the air: {air}");
                }
            }
        }
    }

    /// With swimming clips a swimmer lies flat at the surface, its head
    /// barely over its chest, and strokes as it moves; without them the
    /// water changes nothing.
    #[test]
    fn a_swimmer_lies_flat_and_strokes_if_its_body_can_swim() {
        for c in Character::HUMANS {
            let at = |pose: Pose| {
                let f = figure(c, Vec3::ZERO, 0.0, pose);
                (joint_at(&f, "Head"), joint_at(&f, "hand_l"))
            };
            let swimming = |phase: f32, speed: f32| Pose {
                swim: 1.0,
                ..walking(phase, speed)
            };
            if figures().swim.is_none() {
                assert_eq!(at(swimming(0.3, 2.5)), at(walking(0.3, 2.5)), "{c:?}");
                continue;
            }
            let (standing, _) = at(Pose::default());
            let (head, hand) = at(swimming(0.0, 2.5));
            assert!(
                head.y < standing.y * 0.4,
                "{c:?} lies flat: head at {} of {}",
                head.y,
                standing.y
            );
            let (_, later) = at(swimming(0.5, 2.5));
            assert!(
                hand.distance(later) > 0.1,
                "{c:?} strokes: {hand} then {later}"
            );
            assert!(strokes_per_metre(c).is_some_and(|n| n > 0.0));
        }
    }

    /// A dancer's hands move with the music, a reach ends with a hand out
    /// ahead, and walking off overrides either.
    #[test]
    fn an_act_takes_over_a_body_at_rest_but_not_a_walking_one() {
        assert!(figures().acts.is_some(), "the baked figures carry acts");
        for c in Character::HUMANS {
            let hands = |pose: Pose| {
                let f = figure(c, Vec3::ZERO, 0.0, pose);
                (joint_at(&f, "hand_l"), joint_at(&f, "hand_r"))
            };
            let acting = |act, seconds, speed| Pose {
                act: Some(Acting {
                    act,
                    seconds,
                    weight: 1.0,
                }),
                ..walking(0.3, speed)
            };
            let rest = hands(Pose::default());
            let swing = (0..20)
                .map(|i| {
                    let (l, r) = hands(acting(Act::Dance, i as f32 * 0.1, 0.0));
                    l.distance(rest.0).max(r.distance(rest.1))
                })
                .fold(0.0, f32::max);
            assert!(swing > 0.1, "{c:?} dances, hands swinging {swing} m");
            let reach = (0..30)
                .map(|i| {
                    let (l, r) = hands(acting(Act::Reach, i as f32 * 0.1, 0.0));
                    l.distance(rest.0).max(r.distance(rest.1))
                })
                .fold(0.0, f32::max);
            assert!(reach > 0.15, "{c:?} reaches out {reach} m");
            assert_eq!(
                hands(acting(Act::Dance, 0.2, 3.0)),
                hands(walking(0.3, 3.0)),
                "{c:?} walks off"
            );
        }
    }

    #[test]
    fn each_mip_halves_the_last_and_keeps_its_average() {
        let mips = figures().body(Character::Man).albedo.mips();
        let side = figures().body(Character::Man).albedo.size;
        assert_eq!(mips.len(), side.trailing_zeros() as usize + 1);
        let mean = |i: &Image| {
            i.pixels
                .iter()
                .step_by(4)
                .map(|&r| f32::from(r))
                .sum::<f32>()
                / (i.size * i.size) as f32
        };
        for (i, m) in mips.iter().enumerate() {
            assert_eq!(m.size, side >> i);
            assert!((mean(m) - mean(&mips[0])).abs() < 2.0, "mip {i}");
        }
    }

    #[test]
    fn at_rest_a_figure_stands_on_its_feet_about_as_tall_as_the_body() {
        for c in Character::HUMANS {
            let feet = Vec3::new(1.0, 2.0, -3.0);
            let points = skin(&figure(c, feet, 0.4, Pose::default()));
            assert!(
                (low(&points) - feet.y).abs() < 0.02,
                "{c:?} {}",
                low(&points)
            );
            let tall = high(&points) - feet.y;
            assert!(
                (0.9 * AVATAR_HEIGHT..=AVATAR_HEIGHT * 1.02).contains(&tall),
                "{c:?} {tall}"
            );
            let hips = joint_at(&figure(c, feet, 0.4, Pose::default()), "pelvis");
            assert!(Vec3::new(hips.x - feet.x, 0.0, hips.z - feet.z).length() < 0.05);
        }
    }

    #[test]
    fn a_figure_faces_its_yaw() {
        for c in Character::HUMANS {
            for yaw in [0.0, 1.0, -2.5, PI] {
                for pose in [Pose::default(), walking(0.3, 2.0)] {
                    let f = figure(c, Vec3::new(3.0, 0.0, -1.0), yaw, pose);
                    // At rest one foot turns out, so take both together.
                    let toes: Vec3 = ["l", "r"]
                        .iter()
                        .map(|side| {
                            joint_at(&f, &format!("ball_{side}"))
                                - joint_at(&f, &format!("foot_{side}"))
                        })
                        .sum();
                    let flat = Vec3::new(toes.x, 0.0, toes.z).normalize();
                    assert!(
                        flat.dot(facing(yaw)) > 0.85,
                        "{c:?} yaw {yaw}: toes point {flat}"
                    );
                }
            }
        }
    }

    #[test]
    fn every_stride_touches_the_ground_without_sinking_into_it() {
        // Jogging and sprinting have a moment with both feet up, and blends
        // between clips push a toe a little through the floor.
        for c in Character::HUMANS {
            for speed in [
                0.3,
                natural(c, Clip::Walk),
                2.0,
                natural(c, Clip::Jog),
                4.0,
                6.0,
            ] {
                let lows: Vec<f32> = phases()
                    .map(|phase| low(&skin(&figure(c, Vec3::ZERO, 0.7, walking(phase, speed)))))
                    .collect();
                let deepest = lows.iter().copied().fold(f32::INFINITY, f32::min);
                let highest = lows.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                assert!(
                    deepest > -0.07 && deepest < 0.01,
                    "{c:?} speed {speed}: lowest {deepest}"
                );
                assert!(highest < 0.2, "{c:?} speed {speed}: floats {highest} up");
            }
        }
    }

    #[test]
    fn at_phase_zero_the_left_foot_leads_at_every_gait() {
        for c in Character::HUMANS {
            for speed in [
                natural(c, Clip::Walk),
                1.5,
                natural(c, Clip::Jog),
                natural(c, Clip::Sprint),
            ] {
                for yaw in [0.0, 2.0] {
                    let f = figure(c, Vec3::ZERO, yaw, walking(0.0, speed));
                    let lead = (joint_at(&f, "foot_l") - joint_at(&f, "foot_r")).dot(facing(yaw));
                    assert!(lead > 0.1, "{c:?} speed {speed}: left foot {lead} ahead");
                    let half = figure(c, Vec3::ZERO, yaw, walking(0.5, speed));
                    let lead =
                        (joint_at(&half, "foot_l") - joint_at(&half, "foot_r")).dot(facing(yaw));
                    assert!(
                        lead < -0.1,
                        "{c:?} speed {speed}: half a cycle on, the right leads"
                    );
                }
            }
        }
    }

    #[test]
    fn a_moving_figure_strides_and_a_standing_one_does_not() {
        let c = Character::Woman;
        let stand = skin(&figure(c, Vec3::ZERO, 0.0, Pose::default()));
        let later = skin(&figure(
            c,
            Vec3::ZERO,
            0.0,
            Pose {
                phase: 0.5,
                ..Pose::default()
            },
        ));
        let apart = |a: &[Vec3], b: &[Vec3]| {
            a.iter()
                .zip(b)
                .map(|(p, q)| p.distance(*q))
                .fold(0.0, f32::max)
        };
        assert!(apart(&stand, &later) < 1e-5, "phase means nothing at rest");
        let run = skin(&figure(c, Vec3::ZERO, 0.0, walking(0.25, 4.0)));
        assert!(apart(&stand, &run) > 0.15, "{}", apart(&stand, &run));
    }

    #[test]
    fn the_loop_closes_so_the_stride_never_hitches() {
        let c = Character::Man;
        for speed in [natural(c, Clip::Walk), 2.0, 4.0] {
            let a = skin(&figure(c, Vec3::ZERO, 0.0, walking(0.0, speed)));
            let b = skin(&figure(c, Vec3::ZERO, 0.0, walking(0.9999, speed)));
            let gap = a
                .iter()
                .zip(&b)
                .map(|(p, q)| p.distance(*q))
                .fold(0.0, f32::max);
            assert!(gap < 0.01, "speed {speed}: {gap}");
        }
    }

    #[test]
    fn in_the_air_the_knees_come_up_and_nothing_dips_below_the_feet() {
        for c in Character::HUMANS {
            let rest = figure(c, Vec3::ZERO, 0.0, Pose::default());
            for air in [0.2, 0.5, 1.0] {
                for clock in [0.0, 0.6, 1.3, 2.2] {
                    let f = figure(
                        c,
                        Vec3::ZERO,
                        0.0,
                        Pose {
                            air,
                            clock,
                            ..Pose::default()
                        },
                    );
                    let l = low(&skin(&f));
                    assert!(l > -0.02, "{c:?} air {air} at {clock}: {l}");
                    if air == 1.0 {
                        let knee = joint_at(&f, "calf_l").y;
                        assert!(
                            knee > joint_at(&rest, "calf_l").y + 0.05,
                            "{c:?} at {clock}: knee at {knee}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn the_skeleton_stays_whole_in_every_blend() {
        // Bones keep their own length however clips mix: a broken blend, a
        // bad retarget, or a mis-ordered skeleton tears the mesh apart.
        let m = figures();
        for c in Character::HUMANS {
            let bone = |f: &Figure, j: usize| {
                let p = m.parents[j].expect("not a root");
                let at =
                    |k: usize| (m.palette(f)[k] * m.body(c).inverse_bind[k].inverse()).translation;
                at(j).distance(at(p))
            };
            let bind = |j: usize| {
                let p = m.parents[j].expect("not a root");
                let at = |k: usize| m.body(c).inverse_bind[k].inverse().translation;
                at(j).distance(at(p))
            };
            let poses = [
                Pose::default(),
                walking(0.3, 1.5),
                walking(0.7, 3.6),
                Pose {
                    air: 0.5,
                    speed: 4.0,
                    ..Pose::default()
                },
            ]
            .into_iter()
            .chain(
                every_hands()
                    .into_iter()
                    .map(|h| holding(h, walking(0.4, 2.0))),
            );
            for pose in poses {
                let f = figure(c, Vec3::ZERO, 1.0, pose);
                // A root's children move freely: the pelvis bobs.
                let held = |j: usize| m.parents[j].is_some_and(|p| m.parents[p].is_some());
                for j in (0..JOINTS).filter(|&j| held(j)) {
                    assert!(
                        (bone(&f, j) - bind(j)).abs() < 0.01,
                        "{c:?} {} in {pose:?}",
                        m.names[j]
                    );
                }
            }
        }
    }

    #[test]
    fn at_each_clips_own_speed_a_loop_covers_its_own_ground() {
        for character in Character::HUMANS {
            for c in LOCOMOTION {
                let t = &figures().clips[c as usize];
                let v = natural(character, c);
                let per_second = cycles_per_metre(character, v) * v;
                assert!((per_second * t.seconds - 1.0).abs() < 1e-3, "{c:?}");
            }
            assert!(cycles_per_metre(character, 0.0).is_finite());
            assert!(cycles_per_metre(character, 0.0) > 0.0);
            assert!(cycles_per_metre(character, 10.0) > 0.0);
        }
    }

    fn bow(raise: f32, pull: f32, fetch: f32) -> Hands {
        Hands::Bow { raise, pull, fetch }
    }

    /// Where `j` of a `c` facing `yaw` is, with its arms at `hands` over
    /// `gait`, in its own frame: +Z ahead, +X its left.
    fn own(c: Character, yaw: f32, gait: Pose, hands: Hands, j: Joint) -> Vec3 {
        let feet = Vec3::new(1.0, 0.0, -2.0);
        let f = figure(c, feet, yaw, holding(hands, gait));
        let p = Vec3::from(joint(&f, j).unwrap().translation) - feet;
        Quat::from_rotation_y(-yaw) * p
    }

    #[test]
    fn at_full_draw_the_bow_hand_is_out_ahead_and_the_string_hand_at_the_face() {
        for c in Character::HUMANS {
            for yaw in [0.0, 2.0] {
                for gait in [Pose::default(), walking(0.3, 2.0)] {
                    let at = |h: Hands, j: Joint| own(c, yaw, gait, h, j);
                    let (rest, drawn) = (
                        at(Hands::Free, Joint::LeftHand),
                        at(bow(1.0, 1.0, 0.0), Joint::LeftHand),
                    );
                    assert!(
                        drawn.z > rest.z + 0.12 && drawn.z > 0.18,
                        "{c:?} bow hand {} ahead, was {}",
                        drawn.z,
                        rest.z
                    );
                    let head = at(bow(1.0, 1.0, 0.0), Joint::Head).y;
                    assert!(
                        drawn.y > rest.y + 0.15 && drawn.y < head,
                        "{c:?} bow hand raised to {} from {}, under the head at {head}",
                        drawn.y,
                        rest.y
                    );
                    let face = |h: Hands| at(h, Joint::RightHand).distance(at(h, Joint::Head));
                    assert!(
                        face(bow(1.0, 1.0, 0.0)) < 0.12
                            && face(bow(1.0, 1.0, 0.0)) < face(Hands::Free) - 0.1,
                        "{c:?} string hand {} from the head, was {}",
                        face(bow(1.0, 1.0, 0.0)),
                        face(Hands::Free)
                    );
                    let ready = bow(BOW_READY, 0.0, 0.0);
                    let nocked = at(ready, Joint::RightHand).distance(at(ready, Joint::LeftHand));
                    assert!(
                        nocked < 0.1,
                        "{c:?} the string hand nocks at the bow, {nocked} off"
                    );
                }
            }
        }
    }

    #[test]
    fn fetching_an_arrow_takes_the_string_hand_up_behind_the_right_shoulder() {
        for c in Character::HUMANS {
            let at = |h: Hands, j: Joint| own(c, 0.7, walking(0.3, 2.0), h, j);
            let hand = at(bow(1.0, 1.0, 1.0), Joint::RightHand);
            let chest = at(Hands::Free, Joint::Chest);
            let head = at(Hands::Free, Joint::Head);
            assert!(
                hand.x < chest.x,
                "{c:?} on the right: {hand} by the chest at {chest}"
            );
            assert!(
                hand.z < chest.z,
                "{c:?} behind: {hand} by the chest at {chest}"
            );
            assert!(
                hand.y > (chest.y + head.y) / 2.0,
                "{c:?} over the shoulder: {hand}, the head at {head}"
            );
        }
    }

    #[test]
    fn taking_a_slung_weapon_reaches_over_the_shoulder_on_its_side() {
        for c in Character::HUMANS {
            let at = |h: Hands, j: Joint| own(c, -1.0, Pose::default(), h, j);
            let chest = at(Hands::Free, Joint::Chest);
            for (sling, hand, side) in [
                (Sling::RightShoulder, Joint::RightHand, -1.0),
                (Sling::LeftShoulder, Joint::LeftHand, 1.0),
            ] {
                let p = at(Hands::Sheath { at: sling, t: 1.0 }, hand);
                assert!(
                    p.y > chest.y && p.z < chest.z && (p.x - chest.x) * side > 0.0,
                    "{c:?} {sling:?} hand at {p}"
                );
            }
            let hip = at(
                Hands::Sheath {
                    at: Sling::Hip,
                    t: 1.0,
                },
                Joint::RightHand,
            );
            assert!(
                hip.y < at(Hands::Free, Joint::Hips).y + 0.1 && hip.x < 0.0,
                "{c:?} hand on the hip at {hip}"
            );
        }
    }

    #[test]
    fn strokes_start_and_end_in_the_gait_and_a_lowered_bow_leaves_the_hands_free() {
        let m = figures();
        for c in Character::HUMANS {
            let gait = walking(0.6, 2.5);
            let still = m.palette(&figure(c, Vec3::ZERO, 0.8, gait));
            let with = |h: Hands| m.palette(&figure(c, Vec3::ZERO, 0.8, holding(h, gait)));
            for kind in Stroke::ALL {
                for t in [0.0, 1.0] {
                    assert_eq!(
                        still,
                        with(Hands::Stroke { kind, t }),
                        "{c:?} {kind:?} at {t}"
                    );
                }
            }
            assert_eq!(still, with(bow(0.0, 0.0, 0.0)), "{c:?} bow carried");
            assert_eq!(
                still,
                with(Hands::Sheath {
                    at: Sling::Hip,
                    t: 0.0
                }),
                "{c:?} not yet reaching"
            );
        }
    }

    #[test]
    fn the_arms_move_only_the_upper_body() {
        let m = figures();
        for c in Character::HUMANS {
            let gait = walking(0.6, 2.5);
            let still = m.palette(&figure(c, Vec3::ZERO, 0.8, gait));
            for h in every_hands().into_iter().filter(|&h| h != Hands::Free) {
                let moved = m.palette(&figure(c, Vec3::ZERO, 0.8, holding(h, gait)));
                for leg in ["thigh_l", "calf_r", "foot_l", "ball_r", "pelvis"] {
                    let j = joint_index(leg);
                    assert_eq!(still[j], moved[j], "{c:?} {leg} keeps the gait in {h:?}");
                }
            }
        }
    }

    #[test]
    fn each_stroke_carries_the_hand_its_own_way() {
        for c in Character::HUMANS {
            for gait in [Pose::default(), walking(0.3, 3.0)] {
                let hand = |kind: Stroke, t: f32| {
                    own(c, 2.0, gait, Hands::Stroke { kind, t }, Joint::RightHand)
                };
                let [wound, done] = Stroke::CUT;
                let (f0, f1) = (hand(Stroke::Forehand, wound), hand(Stroke::Forehand, done));
                assert!(
                    f0.y > f1.y + 0.15 && f0.x < f1.x,
                    "{c:?} forehand high right {f0} to low left {f1}"
                );
                let (b0, b1) = (hand(Stroke::Backhand, wound), hand(Stroke::Backhand, done));
                assert!(
                    b0.y + 0.15 < b1.y && b0.x > b1.x,
                    "{c:?} backhand low left {b0} to high right {b1}"
                );
                let (t0, t1) = (hand(Stroke::Thrust, wound), hand(Stroke::Thrust, 0.5));
                assert!(
                    t1.z > t0.z + 0.2,
                    "{c:?} thrust drives from {t0} out to {t1}"
                );
                let chest = own(
                    c,
                    2.0,
                    gait,
                    Hands::Stroke {
                        kind: Stroke::Behind,
                        t: 0.5,
                    },
                    Joint::Chest,
                );
                let mid = hand(Stroke::Behind, 0.5);
                assert!(
                    mid.z < chest.z,
                    "{c:?} cutting behind, the hand {mid} is behind the chest {chest}"
                );
            }
        }
    }

    #[test]
    fn a_blade_is_turned_by_a_true_frame_and_points_behind_for_a_cut_behind() {
        for kind in Stroke::ALL {
            for t in [0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0] {
                let f = figure(
                    Character::Man,
                    Vec3::ZERO,
                    1.3,
                    holding(Hands::Stroke { kind, t }, Pose::default()),
                );
                let m = blade(&f);
                assert!((m.determinant() - 1.0).abs() < 1e-3, "{kind:?} at {t}: {m}");
                assert!(
                    (m.transpose() * m).abs_diff_eq(Mat3::IDENTITY, 1e-3),
                    "{kind:?} at {t}: {m}"
                );
            }
        }
        let behind = blade(&figure(
            Character::Woman,
            Vec3::ZERO,
            1.3,
            holding(
                Hands::Stroke {
                    kind: Stroke::Behind,
                    t: 0.7,
                },
                Pose::default(),
            ),
        ));
        assert!(behind.x_axis.dot(facing(1.3)) < -0.3, "{behind}");
    }

    /// Every vertex of an animal where the GPU would put it.
    fn beast_skin(f: &Figure) -> Vec<Vec3> {
        family(f.character).expect("embedded").skin(f).collect()
    }

    /// How tall each animal is baked to stand, in metres.
    fn beast_height(c: Character) -> f32 {
        match c {
            Character::Deer => 1.35,
            Character::Stag => 1.6,
            Character::Fox => 0.6,
            _ => 0.95,
        }
    }

    #[test]
    fn the_embedded_animals_parse_each_on_its_own_skeleton() {
        let beasts = Figures::parse_beasts(BEAST_ASSET).unwrap();
        assert_eq!(beasts.len(), Character::BEASTS.len());
        for (f, c) in beasts.iter().zip(Character::BEASTS) {
            assert!(
                f.joints < JOINTS && f.rig.is_none() && f.head.is_some(),
                "{c:?}"
            );
            assert_eq!(f.clips.len(), BEAST_CLIP_NAMES.len());
            assert!(!f.body(c).mesh(Outfit::Bare).vertices.is_empty());
        }
        assert!(!Character::Fox.has_hands() && Character::Man.has_hands());
        let foreign = Figures::parse_beasts(&BEAST_ASSET[..BEAST_ASSET.len() - 1]);
        assert_eq!(foreign.unwrap_err(), BadAsset::Truncated);
    }

    #[test]
    fn a_game_may_install_no_animals_and_only_the_man_but_not_some_animals() {
        assert!(Figures::parse_beasts(b"LSBS\0").unwrap().is_empty());
        let mut two = BEAST_ASSET.to_vec();
        two[4] = 2;
        assert_eq!(
            Figures::parse_beasts(&two).unwrap_err(),
            BadAsset::Beasts(2)
        );

        let man = Figures::parse(crate::fixture::FIGURES_MAN).unwrap();
        assert_eq!(man.bodies.len(), 1);
        assert_eq!(man.clips.len(), CLIP_NAMES.len());
        assert!(man.swim.is_none() && man.acts.is_none());
    }

    /// Every pack in the fixtures, so the bodies in them are tested
    /// with the rest. Nothing in these tests drops one.
    fn load_packs() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixture/packs");
        let mut packed = Vec::new();
        for entry in std::fs::read_dir(dir).unwrap() {
            packed.extend(load_pack(&std::fs::read(entry.unwrap().path()).unwrap()).unwrap());
        }
        packed.sort();
        assert_eq!(packed, Character::PACKED, "every packed body has a pack");
    }

    #[test]
    fn a_flyer_lies_face_down_along_its_flight_with_its_limbs_spread() {
        for c in Character::HUMANS {
            for yaw in [0.0, 1.0, -2.5] {
                let feet = Vec3::new(1.0, 2.0, -3.0);
                let pose = Pose {
                    glide: 1.0,
                    air: 1.0,
                    speed: 12.0,
                    ..Pose::default()
                };
                let f = figure(c, feet, yaw, pose);
                let (ahead, left) = (facing(yaw), Vec3::Y.cross(facing(yaw)));
                let at = |j| Vec3::from(joint(&f, j).unwrap().translation);
                let hips = at(Joint::Hips);
                // Along the flight, across it, and up, from the hips.
                let rel = |j| {
                    let d = at(j) - hips;
                    Vec3::new(d.dot(ahead), d.dot(left), d.y)
                };
                let (head, chest) = (rel(Joint::Head), rel(Joint::Chest));
                let [lh, rh, ls, rs, lf, rf] = [
                    Joint::LeftHand,
                    Joint::RightHand,
                    Joint::LeftShoulder,
                    Joint::RightShoulder,
                    Joint::LeftFoot,
                    Joint::RightFoot,
                ]
                .map(rel);
                let say = format!("{c:?} yaw {yaw}: head {head} hands {lh} {rh} feet {lf} {rf}");
                assert!(head.x > 0.2 && chest.x > 0.1, "head first: {say}");
                assert!(lf.x < -0.3 && rf.x < -0.3, "feet trail: {say}");
                for p in [head, lh, rh, lf, rf] {
                    assert!(p.z.abs() < 0.2, "lying level: {say}");
                }
                assert!(
                    lh.y - ls.y > 0.25 && rs.y - rh.y > 0.25,
                    "arms out wide: {say}"
                );
                assert!(lf.y - rf.y > 0.25, "legs apart: {say}");
                // Face down: the back is up.
                let back = Vec3::from(joint(&f, Joint::Chest).unwrap().matrix3.z_axis);
                let standing = figure(c, feet, yaw, Pose::default());
                let front = Vec3::from(joint(&standing, Joint::Chest).unwrap().matrix3.z_axis);
                assert!(
                    front.dot(ahead).abs() > 0.5 && back.dot(Vec3::Y).abs() > 0.5,
                    "{say}"
                );
            }
        }
    }

    #[test]
    fn a_fallen_figure_lies_on_the_ground_by_its_feet() {
        load_packs();
        let feet = Vec3::new(1.0, 2.0, -3.0);
        for c in Character::ALL {
            for yaw in [0.0, 1.0, -2.5] {
                let standing = figure(c, feet, yaw, Pose::default());
                let lying = figure(
                    c,
                    feet,
                    yaw,
                    Pose {
                        fallen: 1.0,
                        ..Pose::default()
                    },
                );
                let points = beast_skin(&lying);
                let (lo, hi) = (low(&points), high(&points));
                assert!((lo - feet.y).abs() < 0.02, "{c:?} yaw {yaw}: rests at {lo}");
                let tall = high(&beast_skin(&standing)) - feet.y;
                assert!(
                    hi - feet.y < 0.6 * tall,
                    "{c:?} yaw {yaw}: {} of {tall} up",
                    hi - feet.y
                );
                let head = Vec3::from(joint(&lying, Joint::Head).unwrap().translation) - feet;
                let flat = Vec3::new(head.x, 0.0, head.z);
                let back = flat.dot(facing(yaw));
                let side = flat.dot(Vec3::Y.cross(facing(yaw)));
                if c == Character::Spider {
                    assert!(
                        flat.length() < 0.3,
                        "{c:?} yaw {yaw}: crumples where it stood, not {flat}"
                    );
                } else if c.has_hands() {
                    assert!(
                        back < -0.5 * tall,
                        "{c:?} yaw {yaw}: head {back} ahead, on its back"
                    );
                } else {
                    assert!(
                        side < -0.3 * tall,
                        "{c:?} yaw {yaw}: head {side} left, on its side"
                    );
                }
            }
        }
    }

    #[test]
    fn an_animal_stands_on_its_feet_at_its_height_facing_its_yaw() {
        for c in Character::BEASTS {
            let feet = Vec3::new(1.0, 2.0, -3.0);
            let points = beast_skin(&figure(c, feet, 0.0, Pose::default()));
            let (lo, hi) = (low(&points), high(&points));
            assert!((lo - feet.y).abs() < 0.06, "{c:?} feet at {lo}");
            let tall = hi - feet.y;
            assert!(
                (0.85 * beast_height(c)..1.1 * beast_height(c)).contains(&tall),
                "{c:?} {tall}"
            );
            for yaw in [0.0, 1.0, -2.5] {
                let f = figure(c, feet, yaw, Pose::default());
                let head = joint(&f, Joint::Head).unwrap().translation;
                let ahead = Vec3::from(head) - feet;
                let flat = Vec3::new(ahead.x, 0.0, ahead.z).normalize();
                assert!(flat.dot(facing(yaw)) > 0.8, "{c:?} yaw {yaw}: head {flat}");
                assert!(joint(&f, Joint::RightHand).is_none());
            }
        }
    }

    #[test]
    fn an_animal_walks_and_gallops_on_the_ground_and_covers_it() {
        for c in Character::BEASTS {
            let f = family(c).expect("embedded");
            for (clip, speed) in [(Clip::Walk, 1.0), (Clip::Sprint, 4.0)] {
                let lows: Vec<f32> = phases()
                    .map(|phase| {
                        low(&beast_skin(&figure(
                            c,
                            Vec3::ZERO,
                            0.7,
                            walking(phase, speed),
                        )))
                    })
                    .collect();
                let deepest = lows.iter().copied().fold(f32::INFINITY, f32::min);
                assert!(
                    deepest > -0.1 && deepest < 0.06,
                    "{c:?} {clip:?}: lowest {deepest}"
                );
                let natural = f.clips[clip as usize].natural_speed(f.body(c).stride);
                assert!(
                    (0.3..6.0).contains(&natural),
                    "{c:?} {clip:?} goes {natural} m/s"
                );
            }
            let still = beast_skin(&figure(c, Vec3::ZERO, 0.0, Pose::default()));
            let striding = beast_skin(&figure(c, Vec3::ZERO, 0.0, walking(0.25, 2.0)));
            let moved = still
                .iter()
                .zip(&striding)
                .map(|(a, b)| a.distance(*b))
                .fold(0.0, f32::max);
            assert!(
                moved > 0.05 * beast_height(c),
                "{c:?} barely moves: {moved}"
            );
        }
    }
}

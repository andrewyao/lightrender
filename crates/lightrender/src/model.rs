//! Static textured models: whatever a game places whole in the world, such
//! as trees, rocks, ground cover, and the weapons its people hold. Each is a
//! mesh over a layer of one shared texture array, leaves cut out of their
//! texture's alpha.
//!
//! A game bakes its models into one or more files of this layout, every
//! number little-endian, and installs them with a `ModelInfo` for each
//! (`assets::install`):
//!
//! ```text
//! "LSPR" u32 version (1)
//! u16 layer side, u8 layers, each: u32 length and a PNG of that side,
//!     square, its alpha the cutout
//! u8 models, each: u8 name length, name;
//!     u32 vertices, each: f32 x 3 position in metres from the model's
//!     origin, i8 x 4 normal (w unused), f32 x 2 texture coordinate (it
//!     may repeat), u8 layer, u8 shade (255: unshaded), u8 `Material` id
//!     (0: plain), u8 1 on an edge (metal a forged model draws as
//!     embers) else 0;
//!     u32 indices, each u16, three per triangle
//! ```

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Quat, Vec3};

use crate::draw::{FogCut, Material};
use crate::figure::{BadAsset, Image, Reader, decode};

/// A model: its place among every model the installed files hold, in
/// their order. A game names its models with an enum of its own that
/// converts into this.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ModelId(pub u16);

/// What the renderer must know of a model that its mesh does not say.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ModelInfo {
    /// Its name in the file, which installing checks: a table out of step
    /// with its files is refused.
    pub name: &'static str,
    /// What draws in its place far from the eye and in the wider shadow
    /// maps: its outline in a fraction of the triangles.
    pub far: Option<ModelId>,
    /// Whether it is small ground cover, whose shadow is lost at a
    /// distance: it casts only into the finest shadow map.
    pub underfoot: bool,
}

impl ModelInfo {
    /// Itself at every distance, casting into every shadow map.
    pub const fn plain(name: &'static str) -> ModelInfo {
        ModelInfo {
            name,
            far: None,
            underfoot: false,
        }
    }
}

impl ModelId {
    /// The model the installed files name `name`.
    pub fn named(name: &str) -> Option<ModelId> {
        let at = library().models.iter().position(|m| m.info.name == name)?;
        u16::try_from(at).ok().map(ModelId)
    }

    pub(crate) fn index(self) -> usize {
        usize::from(self.0)
    }

    /// Its mesh; one the files do not hold has no size and draws nothing.
    fn mesh(self) -> &'static Mesh {
        library().models.get(self.index()).unwrap_or(&Mesh::NONE)
    }

    /// How tall it stands, at scale 1, in metres.
    pub fn height(self) -> f32 {
        self.mesh().height
    }

    /// No point of it lies farther than this from its origin, at scale 1.
    pub fn reach(self) -> f32 {
        self.mesh().reach
    }

    /// The box its leaves fill, at scale 1, or the whole model's if it has
    /// none: least corner, then greatest.
    pub fn crown(self) -> (Vec3, Vec3) {
        self.mesh().crown
    }

    /// The box the whole model fills, at scale 1: least corner, then
    /// greatest.
    pub fn bounds(self) -> (Vec3, Vec3) {
        self.mesh().bounds
    }

    /// How many triangles it draws.
    pub fn triangles(self) -> u32 {
        self.mesh().count / 3
    }
}

/// The farthest the shader's wind moves a leaf: its reach, 0.35 m, at
/// 1.3 times a tree's height squared, plus flutter.
const WIND_REACH: f32 = 0.7;

/// One model placed in the world.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Placed {
    pub model: ModelId,
    /// Where its origin goes: a tree's base, a weapon's grip.
    pub at: Vec3,
    pub turn: Quat,
    /// Along its own axes, before `turn`: 1 is the size it was modelled at.
    pub scale: Vec3,
    /// Multiplies its leaves' and grass's texture, the rest keeping its
    /// own colours: 1 keeps the model's own.
    pub tint: [f32; 3],
    /// Its edges forged dark and split by glowing cracks, as
    /// `Material::Ember` draws.
    pub forged: bool,
}

impl Placed {
    /// Standing at `at`, turned `yaw` about the vertical.
    pub fn new(model: impl Into<ModelId>, at: Vec3, yaw: f32, scale: Vec3) -> Placed {
        Placed {
            model: model.into(),
            at,
            turn: Quat::from_rotation_y(yaw),
            scale,
            tint: [1.0; 3],
            forged: false,
        }
    }

    /// `model`, modelled with its grip at its origin, gripped at `at`,
    /// turned `turn` from its own frame.
    pub fn held(model: impl Into<ModelId>, at: Vec3, turn: Quat) -> Placed {
        Placed {
            model: model.into(),
            at,
            turn,
            scale: Vec3::ONE,
            tint: [1.0; 3],
            forged: false,
        }
    }

    pub(crate) fn matrix(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.turn, self.at)
    }

    /// Whether fog hides it and its shadow.
    pub fn hidden_by_fog(&self, cut: &FogCut) -> bool {
        let (centre, reach) = self.bound();
        cut.hides(centre, reach)
    }

    /// A sphere that holds it, however far the wind leans its leaves.
    pub(crate) fn bound(&self) -> (Vec3, f32) {
        let (lo, hi) = self.model.bounds();
        let centre = self.matrix().transform_point3((lo + hi) / 2.0);
        (
            centre,
            (hi - lo).length() / 2.0 * self.scale.abs().max_element() + WIND_REACH,
        )
    }
}

/// One vertex as the GPU reads it.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub(crate) struct ModelVertex {
    pub position: [f32; 3],
    pub normal: [i8; 4],
    pub uv: [f32; 2],
    /// Texture layer, shade, `Material` id, 1 on an edge a forged weapon
    /// draws as embers.
    pub extra: [u8; 4],
}

#[derive(Debug)]
pub(crate) struct Mesh {
    pub info: ModelInfo,
    /// Its run of `Library::indices`.
    pub first: u32,
    pub count: u32,
    height: f32,
    reach: f32,
    crown: (Vec3, Vec3),
    bounds: (Vec3, Vec3),
}

impl Mesh {
    const NONE: Mesh = Mesh {
        info: ModelInfo::plain(""),
        first: 0,
        count: 0,
        height: 0.0,
        reach: 0.0,
        crown: (Vec3::ZERO, Vec3::ZERO),
        bounds: (Vec3::ZERO, Vec3::ZERO),
    };
}

/// Every model in one vertex and index buffer, over one texture array.
#[derive(Debug)]
pub(crate) struct Library {
    pub vertices: Vec<ModelVertex>,
    /// Into `vertices` as a whole: WebGL2 has no base vertex.
    pub indices: Vec<u32>,
    pub models: Vec<Mesh>,
    pub layers: Vec<Image>,
}

pub(crate) fn library() -> &'static Library {
    &crate::assets::loaded().library
}

/// Most layers and vertices any props file may hold, so a bad length can't
/// ask for unbounded memory.
const MAX_LAYERS: usize = 32;
const MAX_LAYER_SIDE: usize = 2048;

impl Library {
    /// Every model of `files`, in order, each described by its place in
    /// `info`, which must name them all.
    pub(crate) fn load(files: &[&[u8]], info: &[ModelInfo]) -> Result<Library, BadAsset> {
        let mut lib = Library {
            vertices: Vec::new(),
            indices: Vec::new(),
            models: Vec::new(),
            layers: Vec::new(),
        };
        for file in files {
            let at = lib.models.len();
            lib.append(Library::parse(file, info.get(at..).unwrap_or(&[]))?)?;
        }
        if lib.models.len() != info.len() {
            return Err(BadAsset::Models(lib.models.len()));
        }
        if let Some(bad) = info
            .iter()
            .position(|i| i.far.is_some_and(|f| f.index() >= info.len()))
        {
            return Err(BadAsset::Model(bad));
        }
        Ok(lib)
    }

    /// `more`'s models after these, over the same texture array.
    fn append(&mut self, more: Library) -> Result<(), BadAsset> {
        let side = self.layers.first().or(more.layers.first()).map(|l| l.size);
        if more.layers.iter().any(|l| Some(l.size) != side)
            || self.layers.len() + more.layers.len() > MAX_LAYERS
        {
            return Err(BadAsset::Texture);
        }
        let layers = u8::try_from(self.layers.len()).map_err(|_| BadAsset::Texture)?;
        let vertices = u32::try_from(self.vertices.len()).map_err(|_| BadAsset::Truncated)?;
        let indices = u32::try_from(self.indices.len()).map_err(|_| BadAsset::Truncated)?;
        self.vertices.extend(more.vertices.into_iter().map(|mut v| {
            v.extra[0] += layers;
            v
        }));
        self.indices
            .extend(more.indices.into_iter().map(|i| i + vertices));
        self.models.extend(more.models.into_iter().map(|m| Mesh {
            first: m.first + indices,
            ..m
        }));
        self.layers.extend(more.layers);
        Ok(())
    }

    /// A library of the models `info` starts with, named as it names them.
    fn parse(bytes: &[u8], info: &[ModelInfo]) -> Result<Library, BadAsset> {
        let mut r = Reader::new(bytes);
        if r.take(4)? != b"LSPR" || r.u32()? != 1 {
            return Err(BadAsset::Magic);
        }
        let side = r.u16()?;
        if side == 0 || side > MAX_LAYER_SIDE {
            return Err(BadAsset::Texture);
        }
        let count = usize::from(r.u8()?);
        if count == 0 || count > MAX_LAYERS {
            return Err(BadAsset::Texture);
        }
        let mut layers = Vec::with_capacity(count);
        for _ in 0..count {
            let len = r.u32()?;
            let image = decode(r.take(len)?).ok_or(BadAsset::Texture)?;
            if image.size as usize != side {
                return Err(BadAsset::Texture);
            }
            layers.push(image);
        }
        // A layer is a cutout if any of it is clear.
        let cutouts: Vec<bool> = layers
            .iter()
            .map(|l| l.pixels.chunks_exact(4).any(|t| t[3] < 128))
            .collect();
        let models = usize::from(r.u8()?);
        if models > info.len() {
            return Err(BadAsset::Models(models));
        }
        let mut out = Library {
            vertices: Vec::new(),
            indices: Vec::new(),
            models: Vec::with_capacity(models),
            layers,
        };
        for info in &info[..models] {
            let name = usize::from(r.u8()?);
            if r.take(name)? != info.name.as_bytes() {
                return Err(BadAsset::Model(out.models.len()));
            }
            let base = out.vertices.len();
            let n = r.u32()?;
            // 28 bytes each: the rest of the file must hold them.
            if n > r.left() / 28 {
                return Err(BadAsset::Truncated);
            }
            let (mut height, mut reach) = (0.0f32, 0.0f32);
            let mut whole = (Vec3::INFINITY, Vec3::NEG_INFINITY);
            let mut leaves = whole;
            for v in 0..n {
                let p = r.vec3()?;
                let normal = r.array::<4>()?.map(|b| b as i8);
                let uv = [r.f32()?, r.f32()?];
                let extra = r.array::<4>()?;
                if usize::from(extra[0]) >= count
                    || extra[2] > Material::Stone as u8
                    || !p.is_finite()
                    || !uv.iter().all(|c| c.is_finite())
                {
                    return Err(BadAsset::Vertex(base + v));
                }
                height = height.max(p.y);
                reach = reach.max(p.length());
                whole = (whole.0.min(p), whole.1.max(p));
                if cutouts[usize::from(extra[0])] {
                    leaves = (leaves.0.min(p), leaves.1.max(p));
                }
                out.vertices.push(ModelVertex {
                    position: p.to_array(),
                    normal,
                    uv,
                    extra,
                });
            }
            let first = out.indices.len();
            let k = r.u32()?;
            if k % 3 != 0 || k > r.left() / 2 {
                return Err(BadAsset::Index(first));
            }
            for i in 0..k {
                let at = r.u16()?;
                if at >= n {
                    return Err(BadAsset::Index(first + i));
                }
                let whole = u32::try_from(base + at).map_err(|_| BadAsset::Index(first + i))?;
                out.indices.push(whole);
            }
            out.models.push(Mesh {
                info: *info,
                first: u32::try_from(first).map_err(|_| BadAsset::Index(first))?,
                count: u32::try_from(k).map_err(|_| BadAsset::Index(first))?,
                height,
                reach,
                crown: if leaves.0.x <= leaves.1.x {
                    leaves
                } else {
                    whole
                },
                bounds: whole,
            });
        }
        Ok(out)
    }

    /// The layers, each with its mips. Plain averaging keeps as much of a
    /// leaf as the full layer down to 16 texels a side, past where a leaf
    /// card covers a pixel.
    pub(crate) fn mips(&self) -> Vec<Vec<Image>> {
        self.layers.iter().map(Image::mips).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture::{GRASS, MODELS, PROPS, ROCK, SPRUCE, trees};

    #[test]
    fn installed_models_answer_by_id_and_by_name() {
        let lib = library();
        assert_eq!(lib.models.len(), MODELS.len());
        for (n, info) in MODELS.iter().enumerate() {
            let id = ModelId::named(info.name).unwrap();
            assert_eq!(id, ModelId(n as u16), "{}", info.name);
            assert!(id.height() > 0.05, "{} stands {}", info.name, id.height());
            assert!(id.reach() >= id.height());
        }
        assert_eq!(ModelId::named("spruce-1"), Some(SPRUCE));
        assert_eq!(ModelId::named("no such model"), None);
        // A rock is all crown.
        assert!(ROCK.height() < 3.0 && ROCK.crown().0.y < 0.0);
        assert!(GRASS.height() < 1.0);
    }

    /// The renderer swaps a far twin in for its model, so it must stand
    /// where its model does, in a fraction of the triangles.
    #[test]
    fn a_far_twin_stands_as_its_model_does_in_a_fraction_of_the_triangles() {
        for (near, far) in trees() {
            assert_eq!(library().models[near.index()].info.far, Some(far));
            assert!((far.height() - near.height()).abs() < 1.0, "{far:?}");
            let (a, b) = (near.bounds(), far.bounds());
            assert!(
                a.0.distance(b.0) < 1.5 && a.1.distance(b.1) < 1.5,
                "{far:?}"
            );
            assert!(far.triangles() * 3 < near.triangles(), "{far:?}");
        }
    }

    #[test]
    fn an_unknown_model_has_no_size() {
        let past = ModelId(MODELS.len() as u16);
        assert_eq!(past.height(), 0.0);
        assert_eq!(past.triangles(), 0);
    }

    #[test]
    fn a_table_out_of_step_with_its_files_is_refused() {
        assert!(Library::load(&[PROPS], &MODELS).is_ok());
        assert_eq!(
            Library::load(&[PROPS], &MODELS[..29]).unwrap_err(),
            BadAsset::Models(30)
        );
        let mut longer = MODELS.to_vec();
        longer.push(ModelInfo::plain("extra"));
        assert_eq!(
            Library::load(&[PROPS], &longer).unwrap_err(),
            BadAsset::Models(30)
        );
        let mut renamed = MODELS;
        renamed[3] = ModelInfo::plain("oak");
        assert_eq!(
            Library::load(&[PROPS], &renamed).unwrap_err(),
            BadAsset::Model(3)
        );
        let mut far = MODELS;
        far[0].far = Some(ModelId(30));
        assert_eq!(
            Library::load(&[PROPS], &far).unwrap_err(),
            BadAsset::Model(0)
        );
    }

    /// Two files number their models on from each other, over one texture
    /// array.
    #[test]
    fn a_second_file_continues_the_first() {
        let twice: Vec<ModelInfo> = MODELS.iter().chain(&MODELS).copied().collect();
        let lib = Library::load(&[PROPS, PROPS], &twice).unwrap();
        let one = Library::load(&[PROPS], &MODELS).unwrap();
        assert_eq!(lib.models.len(), 60);
        assert_eq!(lib.layers.len(), 2 * one.layers.len());
        let (a, b) = (&lib.models[5], &lib.models[35]);
        assert_eq!(a.count, b.count);
        let layer =
            |m: &Mesh, lib: &Library| lib.vertices[lib.indices[m.first as usize] as usize].extra[0];
        assert_eq!(
            usize::from(layer(b, &lib)),
            usize::from(layer(a, &lib)) + one.layers.len()
        );
    }

    #[test]
    fn a_truncated_or_corrupt_asset_is_an_error_not_a_panic() {
        for cut in [0, 3, 8, 11, 100, PROPS.len() / 2, PROPS.len() - 1] {
            assert!(
                Library::parse(&PROPS[..cut], &MODELS).is_err(),
                "cut at {cut}"
            );
        }
        let mut bad = PROPS.to_vec();
        bad[0] = b'X';
        assert_eq!(Library::parse(&bad, &MODELS).unwrap_err(), BadAsset::Magic);
    }
}

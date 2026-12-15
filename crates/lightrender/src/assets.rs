//! The people, animals, and models every scene draws. A game hands its own
//! to `install` once, before it makes a `Gpu` or an `Offscreen`: a native
//! build from bytes it embeds, a web build once it has fetched them.

use std::sync::{Arc, OnceLock};

use crate::figure::{BadAsset, Figures};
use crate::model::{Library, ModelInfo};
use crate::render;

/// A game's assets.
#[derive(Clone, Copy, Debug)]
pub struct Assets<'a> {
    /// The people: an LSFG file (see `figure`).
    pub figures: &'a [u8],
    /// The animals: an LSBS file of LSFG families.
    pub beasts: &'a [u8],
    /// LSPR files (see `model`), their models numbered in order across
    /// them all.
    pub models: &'a [&'a [u8]],
    /// What the renderer must know of each of those models, in the same
    /// order.
    pub info: &'a [ModelInfo],
    /// WGSL defining `fn custom_surface(s: CustomIn) -> CustomOut`, which
    /// colours every instance with a surface (`Instance::surface`);
    /// `custom.wgsl` is the contract it is written against. `None` draws
    /// each as its material alone. `install` compiles it into the scene
    /// shader, as WebGL2 would too, and refuses it with
    /// `BadAsset::Surfaces` if it fails.
    pub surfaces: Option<&'a str>,
}

pub(crate) struct Loaded {
    pub figures: Arc<Figures>,
    pub beasts: Vec<Arc<Figures>>,
    pub library: Library,
    /// The game's `custom_surface`, checked.
    pub surfaces: Option<String>,
}

static LOADED: OnceLock<Loaded> = OnceLock::new();

/// Proof the assets are installed, which a `Gpu` needs.
#[derive(Clone, Copy, Debug)]
pub struct Installed(());

/// Parses the assets and keeps them for every scene. Once they are in,
/// installing again changes nothing.
pub fn install(assets: Assets<'_>) -> Result<Installed, BadAsset> {
    if LOADED.get().is_none() {
        let _ = LOADED.set(parse(assets)?);
    }
    Ok(Installed(()))
}

fn parse(assets: Assets<'_>) -> Result<Loaded, BadAsset> {
    Ok(Loaded {
        figures: Arc::new(Figures::parse(assets.figures)?),
        beasts: Figures::parse_beasts(assets.beasts)?
            .into_iter()
            .map(Arc::new)
            .collect(),
        library: Library::load(assets.models, assets.info)?,
        surfaces: assets.surfaces.map(surfaces).transpose()?,
    })
}

/// The game's surfaces, if the scene shader compiles with them.
fn surfaces(source: &str) -> Result<String, BadAsset> {
    render::translate_to_glsl_es_300(&render::scene_wgsl(Some(source)))
        .map_err(BadAsset::Surfaces)?;
    Ok(source.to_owned())
}

#[cfg(not(test))]
pub(crate) fn loaded() -> &'static Loaded {
    LOADED.get().expect(
        "assets are installed first: a `Gpu` or `Offscreen` takes `Installed`, \
         and a game installs before it asks after a model or a figure",
    )
}

/// The unit tests draw the fixtures.
#[cfg(test)]
pub(crate) fn loaded() -> &'static Loaded {
    crate::fixture::install();
    LOADED.get().expect("just installed")
}

#[cfg(test)]
mod tests {
    use super::surfaces;
    use crate::figure::BadAsset;

    #[test]
    fn surfaces_that_compile_are_kept() {
        let source = crate::fixture::SURFACES;
        assert_eq!(surfaces(source), Ok(source.to_owned()));
    }

    #[test]
    fn surfaces_that_do_not_compile_are_a_bad_asset() {
        for source in [
            "fn custom_surface(s: CustomIn) -> CustomOut { return; ",
            // No `custom_surface` for the scene to call.
            "fn custom_other(s: CustomIn) -> CustomOut { return CustomOut(s.base, s.n, 0.0); }",
            // The wrong type back.
            "fn custom_surface(s: CustomIn) -> vec3<f32> { return s.base; }",
            // A name the scene shader already holds.
            "fn hash(p: vec2<i32>) -> f32 { return 0.0; }\n\
             fn custom_surface(s: CustomIn) -> CustomOut {\n\
                 return CustomOut(s.base, vec3<f32>(0.0), 0.0);\n\
             }",
        ] {
            let got = surfaces(source);
            assert!(
                matches!(&got, Err(BadAsset::Surfaces(why)) if !why.is_empty()),
                "{source}: {got:?}"
            );
        }
    }
}

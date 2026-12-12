//! The people, animals, and models every scene draws. A game hands its own
//! to `install` once, before it makes a `Gpu` or an `Offscreen`: a native
//! build from bytes it embeds, a web build once it has fetched them.

use std::sync::{Arc, OnceLock};

use crate::figure::{BadAsset, Figures};
use crate::model::{Library, ModelInfo};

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
}

pub(crate) struct Loaded {
    pub figures: Arc<Figures>,
    pub beasts: Vec<Arc<Figures>>,
    pub library: Library,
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
    })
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

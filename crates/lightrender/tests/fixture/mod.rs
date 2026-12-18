//! The assets the tests and examples draw: lightlifesim's people (format
//! version 4, painted by part; lightlifesim baked it as version 2), the
//! animals, and the scenery props, all CC0 work of Quaternius or grown by
//! its bake. `figures-v1.bin` is lightandexplore's people, an older format
//! whose suits are dyed by their texture's alpha.
//!
//! Included by path from the crate's unit tests, its integration tests,
//! and its examples, so it names what it uses through `super`.

#![allow(dead_code, reason = "each includer uses its own part")]

use super::{ModelId, ModelInfo, assets};

pub const FIGURES: &[u8] = include_bytes!("figures.bin");
pub const FIGURES_V1: &[u8] = include_bytes!("figures-v1.bin");
/// `figures.bin` cut to the man, the five clips every family plays, and a
/// 1024² texture, by `examples/trim_figures.rs`.
pub const FIGURES_MAN: &[u8] = include_bytes!("figures-man.bin");
pub const BEASTS: &[u8] = include_bytes!("beasts.bin");
pub const PROPS: &[u8] = include_bytes!("props.bin");
/// Custom surfaces, as a game installs them (`Assets::surfaces`).
pub const SURFACES: &str = include_str!("surfaces.wgsl");

/// Three variants of each of three trees, then each's far twin.
const TREES: usize = 9;
const FAR_TREES: u16 = 21;

const fn tree(name: &'static str, n: u16) -> ModelInfo {
    ModelInfo {
        name,
        far: Some(ModelId(FAR_TREES + n)),
        underfoot: false,
    }
}

const fn underfoot(name: &'static str) -> ModelInfo {
    ModelInfo {
        name,
        far: None,
        underfoot: true,
    }
}

/// `props.bin`'s models, in its order.
pub const MODELS: [ModelInfo; 30] = [
    tree("birch-0", 0),
    tree("birch-1", 1),
    tree("birch-2", 2),
    tree("broadleaf-0", 3),
    tree("broadleaf-1", 4),
    tree("broadleaf-2", 5),
    tree("spruce-0", 6),
    tree("spruce-1", 7),
    tree("spruce-2", 8),
    ModelInfo::plain("bush"),
    ModelInfo::plain("flowerbush"),
    ModelInfo::plain("rock1"),
    ModelInfo::plain("rock2"),
    ModelInfo::plain("rock3"),
    underfoot("grass"),
    underfoot("mushroom"),
    underfoot("fern"),
    underfoot("clover"),
    underfoot("plant"),
    ModelInfo::plain("stump"),
    ModelInfo::plain("log"),
    ModelInfo::plain("birch-0-far"),
    ModelInfo::plain("birch-1-far"),
    ModelInfo::plain("birch-2-far"),
    ModelInfo::plain("broadleaf-0-far"),
    ModelInfo::plain("broadleaf-1-far"),
    ModelInfo::plain("broadleaf-2-far"),
    ModelInfo::plain("spruce-0-far"),
    ModelInfo::plain("spruce-1-far"),
    ModelInfo::plain("spruce-2-far"),
];

pub const SPRUCE: ModelId = ModelId(7);
pub const ROCK: ModelId = ModelId(11);
pub const GRASS: ModelId = ModelId(14);

/// The tree models, each with its far twin.
pub fn trees() -> impl Iterator<Item = (ModelId, ModelId)> {
    (0..TREES as u16).map(|n| (ModelId(n), ModelId(FAR_TREES + n)))
}

pub fn install() -> assets::Installed {
    install_with(FIGURES)
}

/// The fixtures, with `figures` for the people. The first install in a
/// process holds for the rest of it.
pub fn install_with(figures: &[u8]) -> assets::Installed {
    assets::install(assets::Assets {
        figures,
        beasts: BEASTS,
        models: &[PROPS],
        info: &MODELS,
        surfaces: None,
    })
    .expect("the fixtures parse")
}

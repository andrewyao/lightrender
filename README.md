# lightrender

The wgpu renderer shared by lightandseek, lightandexplore, and lightlifesim.
It builds for wasm32 (WebGPU, else WebGL2) and natively, where it also
renders headless PNGs.

It knows nothing about any game. A game describes each frame as shapes,
models, figures, wedges, veils, and lights seen through a `View`
(`SceneDraw`), and installs its own assets once at startup:

```rust
let installed = lightrender::assets::install(lightrender::assets::Assets {
    figures: FIGURES,          // LSFG: the people
    beasts: BEASTS,            // LSBS: the animals
    models: &[PROPS, WEAPONS], // LSPR files, numbered on across them
    info: &MODEL_INFO,         // a ModelInfo per model: name, far twin, ground cover
})?;
let gpu = lightrender::Gpu::from_canvas(canvas, installed).await?;
```

A game keeps its own model enum and converts it into `ModelId`.

## Per frame

`render::cull` decides what each pass draws. The scene pass and each of the
three shadow cascades test every instance and model against their frustum,
drop what the fog wholly hides, swap trees for their far twins past 35 m
and in the wider cascades, and sort what's left by kind, so each kind
draws as one instanced run.

## Depending on it

```toml
lightrender = { git = "https://github.com/andrewyao/lightrender", rev = "…" }
```

To work against a local checkout, override it in the game's
`.cargo/config.toml` (keep that out of version control):

```toml
[patch."https://github.com/andrewyao/lightrender"]
lightrender = { path = "../lightrender/crates/lightrender" }
```

## Commands

```sh
just check   # tests, clippy -D warnings (native and wasm32), wasm32 check
just scene   # the sample scene and figure close-ups to PNGs
```

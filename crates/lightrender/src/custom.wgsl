// A game's own surfaces: the contract its `custom_surface` is written
// against. A game installs WGSL (`Assets::surfaces`) that defines
//
//     fn custom_surface(s: CustomIn) -> CustomOut
//
// and the scene shader calls it for every instance drawn with a surface
// (`Instance::with_surface(slot)`). What it returns lies under the
// instance's material, which gives the grain and the light, and is then
// shadowed, fogged, and tone mapped as any instance is. Only instances
// carry a surface: the ground, land, models, and figures never call it.
//
// Public, for the game to use: `CustomIn`, `CustomOut`, `custom_hash`, and
// the built-in material ids (`PLAIN` .. `TERRAIN`) to compare
// `CustomIn::material` with. Every other name in the scene shader is
// private and may change or go without notice: a game must not use it.
// Name whatever the game defines `custom_...`, so it cannot clash with
// the shader's own names; a clash fails `install` with
// `BadAsset::Surfaces`.

// One point of an instance with a surface.
struct CustomIn {
    // The `slot` of `Instance::with_surface(slot)`.
    slot: u32,
    // The instance's material, which lies over what this returns.
    material: u32,
    // The instance's colour, linear.
    base: vec3<f32>,
    // The point in the instance's own frame, in metres, centred on it.
    p: vec3<f32>,
    // The surface's normal in the instance's own frame, unit length.
    n: vec3<f32>,
    // The instance's size along its own axes, in metres: its scale.
    size: vec3<f32>,
    // How much surface one pixel covers, in metres, for filtering edges.
    fw: f32,
    // 1 near, fading to 0 where a pattern a couple of centimetres across
    // can no longer show.
    detail: f32,
    // The instance's centre, in world units, to tell instances apart. It
    // carries interpolation error: floor or round it before hashing.
    seed: vec3<f32>,
};

// What the surface shows at that point.
struct CustomOut {
    // The surface's colour, linear, before the material's grain and the
    // light.
    albedo: vec3<f32>,
    // Linear light the surface gives off, added after lighting, before fog.
    emit: vec3<f32>,
    // How much of the sky it mirrors, 0..1, added after lighting: about
    // 0.25 for a window pane.
    mirror: f32,
};

// The renderer's: an instance's id is its material's plus this times one
// more than its surface's slot.
const CUSTOM_BASE: u32 = 32u;

// A stable hash of a lattice point, uniform in [0, 1).
fn custom_hash(p: vec2<i32>) -> f32 {
    return hash(p);
}

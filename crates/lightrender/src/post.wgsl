// The post pass: the HDR scene with its bloom, tone mapped, onto the
// output, with the markings that must keep their exact colour laid over it.

@group(0) @binding(0) var scene: texture_2d<f32>;
// Linear display colour, premultiplied.
@group(0) @binding(1) var overlay: texture_2d<f32>;
// The top of the bloom chain: every level added up, at half size.
@group(0) @binding(2) var glow: texture_2d<f32>;
@group(0) @binding(3) var linear: sampler;
struct Params {
    // Bloom strength, one over how many levels `glow` adds up, and the
    // clock in seconds.
    bloom: vec4<f32>,
    // The map's colour grade, as `grade` in tone.wgsl takes it, the rim
    // (the scene's alone), then vignette and grain.
    grade: array<vec4<f32>, 4>,
};
@group(0) @binding(4) var<uniform> params: Params;

// One triangle over the whole screen.
@vertex
fn vs_post(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let xy = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
    return vec4<f32>(xy, 0.0, 1.0);
}

// Under half a step of 8-bit noise, so the sky's long gradients don't band.
fn dither(p: vec2<f32>) -> f32 {
    let n = fract(sin(dot(p, vec2<f32>(12.9898, 78.233))) * 43758.5453);
    return (n - 0.5) / 255.0;
}

// Film grain in [-0.5, 0.5], a fresh pattern 24 times a second.
fn grain(p: vec2<f32>) -> f32 {
    let frame = u32(params.bloom.z * 24.0);
    var h = (u32(p.x) * 0x8da6b343u) ^ (u32(p.y) * 0xd8163841u) ^ (frame * 0x9e3779b9u);
    h = (h ^ (h >> 15u)) * 0x2c1b3c6du;
    h = (h ^ (h >> 12u)) * 0x297a2d39u;
    h = h ^ (h >> 15u);
    return f32(h >> 8u) / 16777216.0 - 0.5;
}

// The tone-mapped scene under the overlay, in sRGB encoding, dithered.
fn display(p: vec4<f32>) -> vec3<f32> {
    let at = vec2<i32>(p.xy);
    let uv = p.xy / vec2<f32>(textureDimensions(scene));
    let spread = textureSampleLevel(glow, linear, uv, 0.0).rgb * params.bloom.y;
    // Bloom only brightens: blending toward the blur outright would smear a
    // dark figure's shade over the bright ground around it, a dark halo.
    let here = textureLoad(scene, at, 0).rgb;
    let light = here + max(spread - here, vec3<f32>(0.0)) * params.bloom.x;
    let look = params.grade[3];
    let corner = 1.0 - smoothstep(0.3, 1.2, length(uv - 0.5) * 1.6);
    // Grain scales with brightness, so black stays black.
    let film = mix(1.0, corner, look.x) * (1.0 + 2.0 * look.y * grain(p.xy));
    let lit = tonemap(grade(light, params.grade[0], params.grade[1])) * film;
    let over = textureLoad(overlay, at, 0);
    let c = over.rgb + lit * (1.0 - over.a);
    return clamp(encode(c) + dither(p.xy), vec3<f32>(0.0), vec3<f32>(1.0));
}

// For an output that stores sRGB itself.
@fragment
fn fs_post(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
    return vec4<f32>(decode(display(p)), 1.0);
}

// For an output that stores what it is given.
@fragment
fn fs_post_encode(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
    return vec4<f32>(display(p), 1.0);
}

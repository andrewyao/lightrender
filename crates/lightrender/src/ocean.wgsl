// The open sea, drawn in place of the ground and the sky while a game has
// one (`Renderer::set_ocean`). A module of its own, after the scene shader,
// so a game without a sea compiles none of it. `Ocean::height` in ocean.rs
// says where `swell` puts the surface: keep the two in step.

struct Sea {
    // Each wave's direction times its wavenumber, amplitude, and how far
    // it gathers its crests sideways.
    waves: array<vec4<f32>, 12>,
    // Each wave's phase now, how far off its mesh can still show it, its
    // length, unused.
    phases: array<vec4<f32>, 12>,
    // Each ring's centre, age in seconds, and strength.
    rings: array<vec4<f32>, 4>,
    // Colour looking down into it, then how many waves there are.
    deep: vec4<f32>,
    // Colour of light coming back out of it, then how many ripple octaves.
    glow: vec4<f32>,
    // How rough the ripples are, how much foam, how much cloud, how many
    // rings there are.
    look: vec4<f32>,
    // The hull: its centre, then the sine and cosine of its heading.
    hull: vec4<f32>,
    // Its half length and half width at the waterline, 0 with no hull; then
    // which way the mesh fans out, and half how wide.
    hull_size: vec4<f32>,
    // The fish: where it is, then its length, 0 with none.
    fish: vec4<f32>,
    // The sine and cosine of its heading.
    fish_way: vec4<f32>,
};
@group(2) @binding(5) var<uniform> sea: Sea;


// How far the waves carry the point resting at `p`, `d` from the eye.
fn swell(p: vec2<f32>, d: f32) -> vec3<f32> {
    var out = vec3<f32>(0.0);
    for (var i = 0; i < i32(sea.deep.w); i++) {
        let w = sea.waves[i];
        let ph = sea.phases[i];
        let a = w.z * (1.0 - smoothstep(0.5, 1.0, d / ph.y));
        let phi = dot(w.xy, p) + ph.x;
        let way = w.xy * ph.z / 6.2831853;
        out += vec3<f32>(way.x * w.w * a * cos(phi), a * sin(phi), way.y * w.w * a * cos(phi));
    }
    return out;
}

struct Water {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    // Where the point rests with no waves.
    @location(1) rest: vec2<f32>,
};

// `at` is (share across the fan, -1 to 1; metres from the eye).
@vertex
fn vs_ocean(@location(0) at: vec2<f32>) -> Water {
    let a = sea.hull_size.z + at.x * sea.hull_size.w;
    let rest = g.eye.xz + vec2<f32>(sin(a), cos(a)) * at.y;
    let moved = swell(rest, at.y);
    var out: Water;
    out.world = vec3<f32>(rest.x, 0.0, rest.y) + moved;
    out.rest = rest;
    out.clip = g.view_proj * vec4<f32>(out.world, 1.0);
    return out;
}

// Smooth noise in 0..1 and its slope: (value, d/dx, d/dy).
fn sloped(p: vec2<f32>) -> vec3<f32> {
    let i = vec2<i32>(floor(p));
    let f = fract(p);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
    let a = hash(i);
    let b = hash(i + vec2<i32>(1, 0));
    let c = hash(i + vec2<i32>(0, 1));
    let d = hash(i + vec2<i32>(1, 1));
    let k = a - b - c + d;
    return vec3<f32>(
        a + (b - a) * u.x + (c - a) * u.y + k * u.x * u.y,
        du.x * ((b - a) + k * u.y),
        du.y * ((c - a) + k * u.x),
    );
}

// Cloud over `dir`: how thick, and how much of it faces the sun.
fn cloud(dir: vec3<f32>, octaves: i32) -> vec2<f32> {
    let up = max(dir.y, 0.0);
    let drift = vec2<f32>(0.004, 0.0016) * g.clock.x;
    // Flattened toward the horizon, as a layer seen edge on.
    let p = dir.xz / (up + 0.09) * vec2<f32>(0.62, 0.95) + drift;
    let warp = sloped(p * 0.7 + 11.0).yz * 0.35;
    var q = (p + warp) * 1.15;
    var amp = 0.5;
    var sum = 0.0;
    var lit = 0.0;
    let toward = normalize(g.sun.xz + vec2<f32>(1e-4, 0.0));
    for (var i = 0; i < octaves; i++) {
        let s = sloped(q);
        sum += amp * s.x;
        lit += amp * dot(s.yz, toward);
        q = vec2<f32>(q.x * 1.6 - q.y * 1.2, q.x * 1.2 + q.y * 1.6) + 7.3;
        amp *= 0.5;
    }
    sum /= 1.0 - amp * 2.0 + 1e-4;
    let bar = mix(0.68, 0.34, sea.look.z);
    let thick = smoothstep(bar, bar + 0.2, sum) * smoothstep(0.02, 0.12, up);
    return vec2<f32>(thick, clamp(0.5 - lit * 0.55, 0.0, 1.0));
}

// The sky at sea: the scene's own, a band of low light round the sun, and
// clouds lit from the side.
fn sea_sky(dir: vec3<f32>, disc: f32, octaves: i32) -> vec3<f32> {
    let s = max(dot(dir, g.sun.xyz), 0.0);
    let up = max(dir.y, 0.0);
    let side = 0.5 + 0.5 * dot(normalize(dir.xz + vec2<f32>(1e-5, 0.0)), normalize(g.sun.xz + vec2<f32>(1e-4, 0.0)));
    var c = sky_along(dir, 0.0);
    c = mix(c, g.sun_color.rgb * vec3<f32>(0.92, 0.62, 0.34), (0.25 + 0.6 * side * side) * exp(-up * 5.5) * 0.85);
    c += g.sun_color.rgb * (0.22 * pow(s, 60.0) + 0.6 * pow(s, 900.0));
    if octaves > 0 {
        let k = cloud(dir, octaves);
        let edge = 1.0 - k.x;
        let shade = mix(g.sky.rgb, g.haze.rgb, 0.5) * 0.5;
        let bright = g.sun_color.rgb * (0.62 + 1.9 * pow(s, 8.0)) * vec3<f32>(1.0, 0.86, 0.72);
        let body = mix(shade, bright, clamp(k.y * 0.75 + edge * 0.45 * (0.3 + pow(s, 4.0)), 0.0, 1.0));
        c = mix(c, body, k.x * 0.88);
        c += g.sun_color.rgb * disc * 38.0 * smoothstep(0.99972, 0.99984, s) * edge * edge;
    } else {
        c += g.sun_color.rgb * disc * 38.0 * smoothstep(0.99972, 0.99984, s);
    }
    return c;
}

@fragment
fn fs_ocean_sky(in: Sky) -> @location(0) vec4<f32> {
    let p = g.inv_view_proj * vec4<f32>(in.ndc, 0.5, 1.0);
    let dir = normalize(p.xyz / p.w - g.eye.xyz);
    return vec4<f32>(output(sea_sky(dir, 1.0, 5)), 1.0);
}

// How far outside the hull's waterline `p` is, in metres: less than 0 in it.
fn off_hull(p: vec2<f32>) -> f32 {
    let half = sea.hull_size.xy;
    if half.x <= 0.0 {
        return 1e3;
    }
    let d = p - sea.hull.xy;
    let z = dot(d, sea.hull.zw);
    let x = abs(d.x * sea.hull.w - d.y * sea.hull.z);
    let s = z / half.x;
    let bow = pow(max(s, 0.0), 2.4);
    let stern = 0.12 * min(s, 0.0) * min(s, 0.0);
    let across = x - half.y * (1.0 - bow - stern);
    return max(across * 0.85, abs(z) - half.x);
}

@fragment
fn fs_ocean(in: Water) -> @location(0) vec4<f32> {
    let p = in.rest;
    let to_eye = g.eye.xyz - in.world;
    let dist = length(to_eye);
    let v = to_eye / dist;
    let across = max(length(dpdx(p)), 1e-5);
    let along = max(length(dpdy(p)), 1e-5);
    // How much sea a pixel covers. Long and thin toward the horizon, where
    // the short way still shows some of what the long way blurs.
    let cover = max(across, along) * 0.45 + min(across, along) * 0.55;
    let hull = off_hull(in.world.xz);
    if hull < -0.05 {
        discard;
    }

    // Slope of the surface, and what is too fine to draw, as roughness.
    var slope = vec2<f32>(0.0);
    var fine = 0.0006;
    var pinch = 0.0;
    for (var i = 0; i < i32(sea.deep.w); i++) {
        let w = sea.waves[i];
        let ph = sea.phases[i];
        let phi = dot(w.xy, p) + ph.x;
        let kept = 1.0 - smoothstep(0.12, 0.5, cover / ph.z);
        let steep = w.xy * w.z;
        slope += steep * cos(phi) * kept;
        fine += 0.5 * dot(steep, steep) * (1.0 - kept * kept);
        pinch += w.w * w.z * length(w.xy) * sin(phi) * kept;
    }
    slope /= max(1.0 - pinch, 0.35);

    // Ripples, stretched across the wind, stronger where a gust touches.
    let gust = 0.5 + 0.95 * smoothstep(0.25, 0.8, noise(p * 0.035 + g.clock.x * vec2<f32>(0.02, 0.012)));
    var freq = 0.75;
    var turn = vec2<f32>(0.92, 0.39);
    var weight = 0.1 * sea.look.x * gust;
    for (var i = 0; i < 6; i++) {
        let kept = select(0.0, 1.0 - smoothstep(0.18, 0.6, cover * freq), i < i32(sea.glow.w));
        if kept > 0.0 {
            let q = vec2<f32>(dot(p, turn), dot(p, vec2<f32>(-turn.y, turn.x)) * 0.78) * freq;
            let run = g.clock.x * sqrt(freq) * vec2<f32>(0.62, 0.17);
            // Two sheets passing through each other: neither is seen to slide.
            let s = sloped(q - run).yz + sloped(q * 1.13 + run * 0.7 + 19.7).yz;
            slope += (turn * s.x + vec2<f32>(-turn.y, turn.x) * s.y * 0.78) * weight * kept;
        }
        fine += weight * weight * 0.55 * (1.0 - kept * kept);
        freq *= 2.37;
        weight *= 0.86;
        turn = vec2<f32>(turn.x * 0.76 - turn.y * 0.65, turn.x * 0.65 + turn.y * 0.76);
    }

    // Rings spreading from where something broke the surface.
    var churn = 0.0;
    for (var i = 0; i < i32(sea.look.w); i++) {
        let r = sea.rings[i];
        let d = in.world.xz - r.xy;
        let far = max(length(d), 0.02);
        let front = 0.25 + r.z * 1.15;
        let x = (far - front) * 5.5;
        let fade = r.w * exp(-r.z * 0.75) * exp(-x * x * 0.09);
        slope += d / far * cos(x * 1.6) * fade * 0.55;
        churn += r.w * exp(-r.z * 1.3) * (1.0 - smoothstep(0.0, 0.5 + r.z * 0.7, far));
    }

    var n = normalize(vec3<f32>(-slope.x, 1.0, -slope.y));
    // A face turned away from the eye would be hidden behind the next crest.
    let facing_eye = dot(n, v);
    if facing_eye < 0.03 {
        n = normalize(n + v * (0.03 - facing_eye));
    }
    let nv = max(dot(n, v), 0.03);
    let sigma = sqrt(fine);
    let fresnel = 0.02 + 0.98 * pow(1.0 - nv, 5.0 * exp(-2.69 * sigma)) / (1.0 + 22.7 * pow(sigma, 1.5));

    // What it mirrors. Rough water leans the reflection up off the horizon.
    var r = reflect(-v, n);
    r = normalize(vec3<f32>(r.x, abs(r.y) + sigma * 0.55, r.z));
    var mirror = sea_sky(r, 0.0, select(0, 3, sea.glow.w > 3.5));

    let sun = g.sun.xyz;
    let lit = sunlight(in.world, vec3<f32>(0.0, 1.0, 0.0));
    let h = normalize(v + sun);
    let nh = max(dot(n, h), 1e-3);
    let tan2 = (1.0 - nh * nh) / (nh * nh);
    let spread = fine + 0.0012;
    let facets = exp(-tan2 / (2.0 * spread)) / (6.2831853 * spread * nh * nh * nh * nh);
    let hf = 0.02 + 0.98 * pow(1.0 - max(dot(v, h), 0.0), 5.0);
    var glitter = min(hf * facets / (4.0 * max(nv, 0.12)) * 0.42, 26.0) * lit * g.sun_color.rgb;

    // Light that went in and came out again: most through the thin crests,
    // looking toward the sun.
    let crest = clamp(in.world.y * 1.1 + 0.42, 0.0, 1.6);
    let through = pow(max(dot(-v, normalize(vec3<f32>(sun.x, 0.12, sun.z))), 0.0), 3.0);
    let lean = max(dot(n, normalize(vec3<f32>(v.x, 0.35, v.z))), 0.0);
    let above = sea_sky(vec3<f32>(0.0, 1.0, 0.0), 0.0, 0);
    var body = sea.deep.rgb * above;
    body += sea.glow.rgb * above * (0.22 + 0.3 * crest * lean);
    body += sea.glow.rgb * g.sun_color.rgb * lit * (0.16 * max(sun.y, 0.1) + 0.55 * through * crest * lean);

    // The fish, seen down through the surface.
    if sea.fish.w > 0.0 {
        let down = refract(-v, normalize(mix(vec3<f32>(0.0, 1.0, 0.0), n, 0.25)), 0.75);
        let deep = max(in.world.y - sea.fish.y, 0.0);
        let at = in.world.xz + down.xz * deep / max(-down.y, 0.2) - sea.fish.xz;
        let way = sea.fish_way.xy;
        let l = dot(at, way) / (sea.fish.w * 0.5);
        let side = dot(at, vec2<f32>(way.y, -way.x));
        let wag = sin(l * 2.6 - g.clock.x * 7.0) * 0.05 * (1.0 - l) * sea.fish.w;
        // Widest behind the head, thin at the tail, then the fork of it.
        let girth = sea.fish.w * (0.15 * sqrt(max(1.0 - l * l, 0.0)) * (0.75 + 0.35 * l) + 0.09 * smoothstep(0.72, 1.0, -l) * smoothstep(1.12, 1.0, -l));
        let blur = 0.03 + deep * 0.04;
        let dark = (1.0 - smoothstep(-blur, blur, abs(side - wag) - girth)) * exp(-deep * 0.16)
            * (1.0 - smoothstep(1.0, 1.12, abs(l)));
        body *= 1.0 - 0.88 * dark;
        // More than a shadow would take from a mirror, or it is lost at a
        // low angle.
        mirror *= 1.0 - 0.84 * dark;
        glitter *= 1.0 - 0.8 * dark;
    }

    // The hull darkens the water it stands in.
    let by_hull = exp(-max(hull, 0.0) * 2.6);
    mirror = mix(mirror, mirror * vec3<f32>(0.34, 0.3, 0.27), by_hull * 0.8);

    var c = mix(body, mirror, clamp(fresnel, 0.0, 1.0)) + glitter * (1.0 - 0.7 * by_hull);

    // Foam: on crests folding over, along the hull, and where it is churned.
    let lace = noise(p * 5.1 + slope * 1.5) * 0.6 + noise(p * 13.0 - slope * 2.0) * 0.4;
    let folding = smoothstep(0.42, 0.8, pinch + 0.22 * noise(p * 0.6)) * sea.look.y;
    let lapping = exp(-max(hull, 0.0) * 16.0) * (0.42 + 0.3 * sin(g.clock.x * 1.3 + p.y * 2.1 + p.x));
    let cover_foam = clamp(folding + lapping + churn * 0.9, 0.0, 1.0);
    let foam = smoothstep(1.0 - cover_foam, 1.35 - cover_foam, lace + 0.12) * (1.0 - smoothstep(60.0, 260.0, dist));
    let white = vec3<f32>(0.82, 0.85, 0.86) * (above * 0.75 + g.sun_color.rgb * lit * (0.35 + 0.6 * max(sun.y, 0.0)));
    c = mix(c, white, foam * 0.8);

    let f = smoothstep(g.fog.x, g.fog.y, dist);
    let away = normalize(vec3<f32>(-v.x, 0.004, -v.z));
    return vec4<f32>(output(mix(c, sea_sky(away, 0.0, 0), f)), 1.0);
}

// The tests' custom surfaces. Slot 0 glows magenta all over. Slot 1 is
// lit green above the line a quarter of its height over its centre. Slot
// 2 glows blue if its material is metal. Any other slot is its colour,
// flecked by its seed.

const CUSTOM_MAGENTA: vec3<f32> = vec3<f32>(4.0, 0.0, 4.0);

fn custom_surface(s: CustomIn) -> CustomOut {
    if s.slot == 0u {
        return CustomOut(vec3<f32>(0.0), CUSTOM_MAGENTA, 0.0);
    }
    if s.slot == 1u {
        let lit = select(0.0, 1.0, s.p.y > s.size.y * 0.25);
        return CustomOut(s.base, vec3<f32>(0.0, 3.0, 0.0) * lit, 0.25);
    }
    if s.slot == 2u {
        let metal = select(0.0, 1.0, s.material == METAL);
        return CustomOut(vec3<f32>(0.0), vec3<f32>(0.0, 0.0, 4.0) * metal, 0.0);
    }
    let fleck = custom_hash(vec2<i32>(floor(s.seed.xz + s.p.xz * 10.0)));
    return CustomOut(s.base * (0.9 + 0.1 * fleck), vec3<f32>(0.0), 0.0);
}

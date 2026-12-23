// 爆発の火の玉と煙。 1 個 = 1 枚の板で、 もくもくした塊の中を奥へ進みながら光と影を貯める。
// 凹凸は billow.wgsl が作った表を読む。

const STEPS: i32 = 30;
/// 塊が膨らんでも収まる広さ (半径を 1 として)。
const REACH: f32 = 1.28;
/// 濃さ (大きいほど中が見えない)。
const THICK: f32 = 7.5;
/// 一番熱い所の光。
const FIRE_LIGHT: f32 = 17.0;
/// 煙の色: 出たての煤と、 薄まった後。
const SOOT: vec3<f32> = vec3<f32>(0.030, 0.027, 0.026);
const HAZE: vec3<f32> = vec3<f32>(0.22, 0.21, 0.21);

struct Varying {
    @builtin(position) clip: vec4<f32>,
    @location(0) p: vec2<f32>,
    // x = 熱さ, y = 崩れ具合, z = 濃さ, w = 湧き上がりの進み
    @location(1) @interpolate(flat) state: vec4<f32>,
    @location(2) @interpolate(flat) seed: f32,
};

@vertex
fn vs_main(
    @builtin(vertex_index) vi: u32,
    @location(0) at: vec4<f32>,
    @location(1) state: vec4<f32>,
    @location(2) seed: f32,
) -> Varying {
    var out: Varying;
    out.clip = nowhere();
    let center = to_screen(at.xyz);
    let r = at.w * center.z;
    if center.z <= 0.0 || r < 0.5 || state.z <= 0.0 { return out; }
    out.p = corner(vi) * REACH;
    out.clip = clip_at(center.xy + out.p * r);
    out.state = state;
    out.seed = seed;
    return out;
}

@group(1) @binding(0) var billow: texture_3d<f32>;
@group(1) @binding(1) var samp: sampler;

/// 凹凸の表の一辺に並ぶこぶの数。
const CELLS: f32 = 8.0;
/// 細かい凹凸は、 向きを変えて縮めた同じ表を重ねる。
const FINER: f32 = 4.3;
const FINER_AMP: f32 = 0.27;
const TWIST: mat3x3<f32> = mat3x3<f32>(0.00, 0.80, 0.60, -0.80, 0.36, -0.48, -0.60, -0.48, 0.64);

fn table(q: vec3<f32>) -> vec2<f32> {
    return textureSampleLevel(billow, samp, q / CELLS, 0.0).xy;
}

/// 塊の縁の位置。 外なら `dense` が 0。
fn density(edge: f32, r: f32, worn: f32) -> f32 {
    return smoothstep(0.0, 0.24 + 0.60 * worn, edge - r);
}

/// 熱さ (0..1) から、 燃えるガスの光。
fn fire(h: f32) -> vec3<f32> {
    let hue = mix(
        mix(vec3<f32>(1.0, 0.10, 0.012), vec3<f32>(1.0, 0.36, 0.055), smoothstep(0.10, 0.42, h)),
        vec3<f32>(1.0, 0.76, 0.40), smoothstep(0.45, 1.0, h));
    return hue * FIRE_LIGHT * h * h * h;
}

@fragment
fn fs_main(in: Varying) -> @location(0) vec4<f32> {
    let flat2 = dot(in.p, in.p);
    if flat2 >= REACH * REACH { discard; }
    let half_depth = sqrt(REACH * REACH - flat2);
    let dz = 2.0 * half_depth / f32(STEPS);
    let heat = in.state.x;
    let sun = normalize(vec3<f32>(-0.45, 0.80, 0.40)) * 0.22;
    let worn = in.state.y;
    // 外へ膨らむのに付いていきながら、 内側から湧き上がる。
    let drift = vec3<f32>(in.seed, in.seed * 0.37 - in.state.w, in.seed * 0.71);
    let tear_drift = vec3<f32>(in.seed * 1.3, -in.state.w * 0.6, 5.0);

    // 刻みの縞を散らす。
    let grain = fract(52.9829189 * fract(dot(floor(in.clip.xy), vec2<f32>(0.06711056, 0.00583715))));
    var light = vec3<f32>(0.0);
    var clear = 1.0;
    for (var i = 0; i < STEPS; i++) {
        let z = half_depth - (f32(i) + grain) * dz;
        let p = vec3<f32>(in.p, z);
        let r = length(p);
        let q = p * 1.55 + drift;
        let broad = table(q).x;
        // 古くなった煙は、 薄い所から破れて千切れる。
        var edge = 0.50 + 0.75 * broad;
        if worn > 0.0 { edge -= worn * (0.75 + 1.10 * (table(p * 2.1 + tear_drift).y * 2.0 - 1.0)); }
        // 細かい凹凸を足しても届かない所は、 そこで打ち切る。
        if edge + 0.75 * FINER_AMP <= r { continue; }
        let fine = table(TWIST * q * FINER).x;
        let dense = density(edge + 0.75 * FINER_AMP * fine, r, worn);
        if dense <= 0.0 { continue; }
        let caught = 1.0 - exp(-dense * in.state.z * THICK * dz);

        // こぶの先から冷えて煤になり、 谷の奥ほど熱く光る。
        let bump = 0.94 * (broad + FINER_AMP * fine);
        let h = clamp(heat * (1.42 - 1.50 * bump) - 0.45 * (1.0 - heat) * r, 0.0, 1.0);
        // 光の来る側に、 どれだけ煙があるか。
        let toward = table(q + sun * 1.55).x;
        let shade = density(edge + 0.75 * (toward - broad + FINER_AMP * 0.3), length(p + sun), worn);
        let lit = mix(1.0, 0.22, shade * in.state.z) * (0.65 + 0.35 * p.y);
        let smoke = mix(SOOT, HAZE, worn) * lit * 1.6 + vec3<f32>(0.55, 0.14, 0.02) * heat * heat * 0.35;
        light += clear * caught * (fire(h) + smoke);
        clear *= 1.0 - caught;
        if clear < 0.02 { break; }
    }
    let solid = 1.0 - clear;
    if solid <= 0.002 { discard; }
    return vec4<f32>(light, solid);
}

struct Screen {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_composite(@builtin(vertex_index) vi: u32) -> Screen {
    let uv = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    return Screen(vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0), uv);
}

@group(1) @binding(2) var small: texture_2d<f32>;

/// 小さく描いた絵を、 なめらかに引き伸ばして重ねる。
@fragment
fn fs_composite(in: Screen) -> @location(0) vec4<f32> {
    let c = textureSampleLevel(small, samp, in.uv, 0.0);
    if c.a <= 0.0 { discard; }
    return c;
}

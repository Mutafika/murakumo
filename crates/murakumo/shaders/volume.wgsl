// 煙や炎を、 中を進みながら描くシェーダ (blast・twister・vapor・flame) の共通部品。
// billow.wgsl が作った凹凸の表の読み方と、 小さく描いた絵の重ね方。

@group(1) @binding(0) var billow: texture_3d<f32>;
@group(1) @binding(1) var samp: sampler;
@group(1) @binding(2) var small: texture_2d<f32>;

const TAU: f32 = 6.2831853;
/// 凹凸の表の一辺に並ぶこぶの数。
const CELLS: f32 = 8.0;
/// 細かい凹凸は、 向きを変えて縮めた同じ表を重ねる。
const FINER: f32 = 4.3;
const TWIST: mat3x3<f32> = mat3x3<f32>(0.00, 0.80, 0.60, -0.80, 0.36, -0.48, -0.60, -0.48, 0.64);
/// 立っている物を見下ろす角度の (sin, cos)。 ★twister.rs の `LEAN` と同じ値にする。
const LEAN: vec2<f32> = vec2<f32>(0.2588, 0.9659);

/// x = 丸いこぶと鋭い谷 (0..1)、 y = なめらかな凹凸 (0..1)。 `CELLS` ごとに繰り返す。
fn table(q: vec3<f32>) -> vec2<f32> {
    return textureSampleLevel(billow, samp, q / CELLS, 0.0).xy;
}

/// 刻みの縞を散らす、 画素ごとの半端 (0..1)。
fn grain_at(px: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(floor(px), vec2<f32>(0.06711056, 0.00583715))));
}

/// 画面の上の位置 `p` の、 手前へ `d` の所。 x = 右、 y = 地面からの高さ、 z = 地面の上の手前。
fn standing(p: vec2<f32>, d: f32) -> vec3<f32> {
    return vec3<f32>(p.x, p.y * LEAN.y + d * LEAN.x, d * LEAN.y - p.y * LEAN.x);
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

/// 小さく描いた絵を、 光を貯める面へなめらかに引き伸ばして重ねる。
@fragment
fn fs_onto_light(in: Screen) -> @location(0) vec4<f32> {
    let c = textureSampleLevel(small, samp, in.uv, 0.0);
    if c.a <= 0.0 && max(c.r, max(c.g, c.b)) <= 0.0 { discard; }
    return c;
}

/// linear の色と濃さを、 描画先の形式に合わせる。
fn over(color: vec3<f32>, opacity: f32) -> vec4<f32> {
    // 透明ウィンドウの合成は画面の値 (sRGB) のまま行われるので、 掛けるのは換算した後。
    let shown = to_srgb(clamp(color, vec3<f32>(0.0), vec3<f32>(1.0))) * opacity;
    return vec4<f32>(select(shown, from_srgb(shown), cam.screen.w > 0.5), opacity);
}

/// 小さく描いた絵を、 画面へ直に重ねる。
@fragment
fn fs_onto_screen(in: Screen) -> @location(0) vec4<f32> {
    let c = textureSampleLevel(small, samp, in.uv, 0.0);
    if c.a <= 0.002 { discard; }
    return over(c.rgb / c.a, c.a);
}


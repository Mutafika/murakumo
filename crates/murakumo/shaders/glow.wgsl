// 上限の無い光を貯めた絵を、 にじませて、 画面に出せる明るさへ現像する。

struct Params {
    // x = にじみの強さ, y = 露出, z = 下を隠す量, w = 描画先が sRGB 形式なら 1
    v: vec4<f32>,
    // x = 強い光が白へ寄る度合い (0..1)
    w: vec4<f32>,
};

@group(0) @binding(0) var samp: sampler;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(1) @binding(0) var bloom: texture_2d<f32>;
@group(1) @binding(1) var<uniform> params: Params;

/// 1 段ごとに、 広い方のにじみをどれだけ残すか。
const SPREAD: f32 = 0.82;
/// これより明るい所から、 色を失って白へ寄る。
const WHITEN_FROM: f32 = 3.0;
const WHITEN_FULL: f32 = 24.0;
/// 白へ寄る度合いが 1 の時に、 成分ごとに頭打ちにする (= 明るいほど白へ寄る) 割合と、
/// とても強い光をさらに白で塗る割合。 残りは元の色合いを保つ。
const CHANNEL_CLIP: f32 = 0.45;
const WHITE_OUT: f32 = 0.75;

struct Screen {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> Screen {
    let uv = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    return Screen(vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0), uv);
}

fn at(uv: vec2<f32>) -> vec3<f32> {
    return textureSampleLevel(src, samp, uv, 0.0).rgb;
}

/// 半分の大きさへ縮める。
@fragment
fn fs_down(in: Screen) -> @location(0) vec4<f32> {
    let px = 1.0 / vec2<f32>(textureDimensions(src));
    var sum = at(in.uv) * 4.0;
    for (var i = 0u; i < 4u; i++) {
        let corner = vec2<f32>(f32(i & 1u), f32(i >> 1u)) * 2.0 - 1.0;
        sum += at(in.uv + corner * px);
    }
    return vec4<f32>(sum / 8.0, 0.0);
}

/// 倍の大きさへ、 ぼかしながら戻す (1 つ細かい段に足し込む)。
@fragment
fn fs_up(in: Screen) -> @location(0) vec4<f32> {
    let h = 0.5 / vec2<f32>(textureDimensions(src));
    var sum = vec3<f32>(0.0);
    for (var i = 0u; i < 4u; i++) {
        let corner = vec2<f32>(f32(i & 1u), f32(i >> 1u)) * 2.0 - 1.0;
        sum += at(in.uv + corner * h) * 2.0;
        let edge = select(vec2<f32>(0.0, corner.x), vec2<f32>(corner.x, 0.0), i < 2u);
        sum += at(in.uv + edge * h * 2.0);
    }
    return vec4<f32>(sum / 12.0 * SPREAD, 0.0);
}

fn max3(c: vec3<f32>) -> f32 {
    return max(c.r, max(c.g, c.b));
}

@fragment
fn fs_composite(in: Screen) -> @location(0) vec4<f32> {
    let light = (at(in.uv) + textureSampleLevel(bloom, samp, in.uv, 0.0).rgb * params.v.x) * params.v.y;
    // フィルムのように、 明るい所ほどゆるやかに頭打ちにし、 強い光は白へ寄せる。
    let peak = max3(light);
    let level = 1.0 - exp(-peak);
    let whiten = params.w.x;
    var c = mix(light * (level / max(peak, 1e-6)), vec3<f32>(1.0) - exp(-light), CHANNEL_CLIP * whiten);
    c = mix(c, vec3<f32>(level), WHITE_OUT * whiten * smoothstep(WHITEN_FROM, WHITEN_FULL, peak));

    // 広いにじみが 8bit の段々 (輪) にならないよう、 半階調だけ散らす。
    let n = fract(52.9829189 * fract(dot(floor(in.clip.xy), vec2<f32>(0.06711056, 0.00583715))));
    var shown = to_srgb(c);
    // 煙の薄い縁は、 色はそのままで透ける。 (光だけの所は solid = 0 で何も変わらない)
    let solid = textureSampleLevel(src, samp, in.uv, 0.0).a;
    if solid > 0.0 {
        let through = to_srgb(min(c / solid, vec3<f32>(1.0))) * solid;
        shown = mix(shown, through, solid / (solid + 4.0 * max3(c)));
    }
    shown = max(shown + (n - 0.5) / 255.0, vec3<f32>(0.0)) * step(0.5 / 255.0, max3(shown));
    shown = min(shown, vec3<f32>(1.0));

    // 透明ウィンドウの合成は画面の値 (sRGB) のまま行われるので、 隠す量もそれで決める。
    let alpha = max(max3(shown) * params.v.z, solid);
    let stored = select(shown, from_srgb(shown), params.v.w > 0.5);
    return vec4<f32>(stored, alpha);
}

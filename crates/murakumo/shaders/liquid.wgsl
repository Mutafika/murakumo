// 水しぶき。 粒ごとの「水がある度合い」を足し込み、 後から 1 枚の水面として陰影を付ける。
// 近い粒は自然につながって、 膜や糸になる。

/// 粒どうしのつながりやすさ (小さいほど離れていてもつながる)。
const GRIP: f32 = 3.4;
/// 粒の影響が届く広さ (粒の大きさを 1 として)。
const REACH: f32 = 1.5;
/// これより細くは描かず、 その分だけ薄くする (px)。
const MIN_RADIUS_PX: f32 = 0.9;
const WATER_F0: f32 = 0.02;
/// 伸びた粒の端が、 真ん中よりどれだけ細いか。
const TAPER: f32 = 0.62;

struct Varying {
    @builtin(position) clip: vec4<f32>,
    // 中心からの位置 (伸びた向き、 横。 太さを 1 として)
    @location(0) p: vec2<f32>,
    @location(1) @interpolate(flat) axis: vec2<f32>,
    // x = 伸びた長さの半分 (px), y = 太さ (px), z = 細すぎる分の薄さ, w = 濃さ
    @location(2) @interpolate(flat) size: vec4<f32>,
    @location(3) @interpolate(flat) tint: vec3<f32>,
};

struct Field {
    // x = 水がある度合い w, yz = w × 面の向き, w = w × 濃さ
    @location(0) body: vec4<f32>,
    // rgb = w × 色, a = 波紋の傾き
    @location(1) tint: vec4<f32>,
};

@vertex
fn vs_drop(
    @builtin(vertex_index) vi: u32,
    @location(0) at: vec4<f32>,
    @location(1) smear: vec3<f32>,
    @location(2) tint: vec4<f32>,
) -> Varying {
    var out: Varying;
    out.clip = nowhere();
    let center = to_screen(at.xyz);
    let tail = to_screen(at.xyz - smear);
    let real = at.w * center.z;
    if center.z <= 0.0 || tail.z <= 0.0 || real <= 0.05 || tint.a <= 0.0 { return out; }

    let along = center.xy - tail.xy;
    let len = length(along);
    out.axis = select(vec2<f32>(1.0, 0.0), along / max(len, 1e-6), len > 1e-3);
    let drawn = max(real, MIN_RADIUS_PX);
    out.size = vec4<f32>(0.5 * len, drawn, real / drawn, tint.a);
    out.tint = tint.rgb;
    out.p = corner(vi) * vec2<f32>(REACH + 0.5 * len / drawn, REACH);
    let local = out.p * drawn;
    let across = vec2<f32>(-out.axis.y, out.axis.x);
    out.clip = clip_at(center.xy + out.axis * local.x + across * local.y);
    return out;
}

@fragment
fn fs_drop(in: Varying) -> Field {
    // 両端が丸い棒: 棒の芯からの距離で測る。
    let core = in.size.x / in.size.y;
    // 端へ行くほど細い。 (太さが揃うと棒に見える)
    let s = in.p.x / (core + 1.0);
    let off = vec2<f32>(in.p.x - clamp(in.p.x, -core, core), in.p.y / (1.0 - TAPER * min(s * s, 1.0) * core / (core + 1.0)));
    let d2 = dot(off, off);
    if d2 >= REACH * REACH { discard; }
    let fade = smoothstep(REACH * REACH, REACH, d2);
    let w = exp(GRIP * (1.0 - d2)) * in.size.z * in.size.z * fade;
    // 面の向き。 輪郭の外は、 輪郭での向きのまま。
    let n = off * min(1.0, 0.999 / max(sqrt(d2), 1e-6));
    let slope = in.axis * n.x + vec2<f32>(-in.axis.y, in.axis.x) * n.y;
    return Field(vec4<f32>(w, w * slope, w * in.size.w), vec4<f32>(in.tint * w, 0.0));
}

struct RippleVarying {
    @builtin(position) clip: vec4<f32>,
    // 中心からの位置 (輪の半径と同じ単位、 水面の上で測る)
    @location(0) p: vec2<f32>,
    // x = 輪の半径, y = 波の長さ, z = 強さ
    @location(1) @interpolate(flat) wave: vec3<f32>,
};

@vertex
fn vs_ripple(
    @builtin(vertex_index) vi: u32,
    @location(0) at: vec4<f32>,
    @location(1) wave: vec3<f32>,
) -> RippleVarying {
    var out: RippleVarying;
    out.clip = nowhere();
    let center = to_screen(at.xyz);
    if center.z <= 0.0 || wave.y <= 0.0 { return out; }
    let reach = at.w + 1.5 * wave.x;
    out.p = corner(vi) * reach;
    out.wave = vec3<f32>(at.w, wave.x, wave.y);
    out.clip = clip_at(center.xy + out.p * vec2<f32>(1.0, wave.z) * center.z);
    return out;
}

@fragment
fn fs_ripple(in: RippleVarying) -> Field {
    let r = length(in.p);
    let off = (r - in.wave.x) / in.wave.y;
    if abs(off) >= 1.5 { discard; }
    let hump = cos(off * 1.0471976);
    let slope = sin(off * 6.2831853) * hump * hump;
    // 左上からの光を受ける側が強く光る。
    let facing = dot(in.p / max(r, 1e-6), normalize(vec2<f32>(-0.45, 0.89)));
    return Field(vec4<f32>(0.0), vec4<f32>(vec3<f32>(0.0), slope * (0.60 + 0.40 * facing) * in.wave.z));
}

@group(1) @binding(0) var body_map: texture_2d<f32>;
@group(1) @binding(1) var tint_map: texture_2d<f32>;

@vertex
fn vs_composite(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    return vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs_composite(@builtin(position) clip: vec4<f32>) -> @location(0) vec4<f32> {
    let px = vec2<i32>(clip.xy);
    let body = textureLoad(body_map, px, 0);
    let extra = textureLoad(tint_map, px, 0);
    let level = log(max(body.x, 1e-4)) / GRIP;
    let edge = max(fwidth(level), 1e-4);
    let inside = clamp(level / edge + 0.5, 0.0, 1.0);

    // 波紋: 光を受ける斜面は明るく、 反対の斜面は暗い。
    let slope = clamp(extra.a, -1.0, 1.0);
    let crest = max(slope, 0.0);
    var shown = vec3<f32>(0.80, 0.92, 1.0) * crest * 0.75;
    var hidden = max(crest * 0.75, -slope * 0.38);
    shown += vec3<f32>(0.02, 0.07, 0.12) * max(-slope, 0.0);

    if inside > 0.0 {
        var n = vec3<f32>(body.yz / body.x, 0.0);
        let flat2 = min(dot(n, n), 0.998);
        n.z = sqrt(1.0 - flat2);
        let tint = extra.rgb / body.x;
        let strength = body.w / body.x;

        let graze = 1.0 - n.z;
        let mirror = WATER_F0 + (1.0 - WATER_F0) * graze * graze * graze * graze * graze;
        let bounced = surroundings(2.0 * n.z * n - vec3<f32>(0.0, 0.0, 1.0));
        // 水の玉は向こうの景色を上下逆に集める: 上が暗く、 下の縁が明るい。
        let gathered = smoothstep(0.15, 0.95, dot(n, normalize(vec3<f32>(0.35, -0.90, 0.12))));
        let through = tint * (0.065 + 1.75 * gathered * gathered);
        let light = bounced * mirror + through * (1.0 - mirror);
        let water = to_srgb(vec3<f32>(1.0) - exp(-light * 1.25)) * strength;
        // 真ん中は透けて、 縁は濃い。
        let solid = strength * mix(0.10, 0.80, smoothstep(0.35, 0.97, sqrt(flat2)));
        let cover = clamp(max(solid, max(water.r, max(water.g, water.b))), 0.0, 1.0);
        shown = mix(shown, water, inside * strength);
        hidden = mix(hidden, cover, inside * strength);
    }
    if hidden <= 0.002 { discard; }
    return vec4<f32>(select(shown, from_srgb(shown), cam.screen.w > 0.5), hidden);
}

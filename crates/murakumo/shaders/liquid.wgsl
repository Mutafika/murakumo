// 水しぶき。 粒ごとの「水がある度合い」を足し込み、 後から 1 枚の水面として陰影を付ける。
// 近い粒は自然につながって、 膜や糸になる。

/// 粒どうしのつながりやすさ (小さいほど離れていてもつながる)。
const GRIP: f32 = 3.4;
/// 粒の影響が届く広さ (粒の大きさを 1 として)。
const REACH: f32 = 1.5;
/// これより細くは描かず、 その分だけ薄くする (px)。
const MIN_RADIUS_PX: f32 = 0.9;
const WATER_F0: f32 = 0.02;
/// 濃い液体の面で跳ね返る割合と、 映り込みの明るさの上限。
const THICK_F0: f32 = 0.035;
const THICK_SHINE: f32 = 16.0;
/// 濃い液体の縁で、 映り込みが強まる度合い (水のままだと寒天に見える)。
const THICK_RIM: f32 = 0.35;
/// 濃い液体の縁の盛り上がりが、 平らになり始める所となり終わる所 (度合いの対数)。
const THICK_BEVEL: vec2<f32> = vec2<f32>(0.10, 0.80);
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

/// 足し込んだ度合いから取り出した、 1 画素ぶんの液面。
struct Surface {
    // どれだけ液の内側か (0..1)
    inside: f32,
    // 縁からの深さ (縁で 0、 粒 1 つの真ん中で 1)
    level: f32,
    normal: vec3<f32>,
    tint: vec3<f32>,
    strength: f32,
};

fn surface_at(body: vec4<f32>, tint: vec3<f32>) -> Surface {
    let level = log(max(body.x, 1e-4)) / GRIP;
    let edge = max(fwidth(level), 1e-4);
    var out: Surface;
    out.level = level;
    out.inside = clamp(level / edge + 0.5, 0.0, 1.0);
    if out.inside <= 0.0 { return out; }
    var n = vec3<f32>(body.yz / body.x, 0.0);
    n.z = sqrt(1.0 - min(dot(n, n), 0.998));
    out.normal = n;
    out.tint = tint / body.x;
    out.strength = body.w / body.x;
    return out;
}

/// 面で跳ね返る割合。
fn mirror_at(n: vec3<f32>, f0: f32) -> f32 {
    let graze = 1.0 - n.z;
    return f0 + (1.0 - f0) * graze * graze * graze * graze * graze;
}

fn reflected(n: vec3<f32>) -> vec3<f32> {
    return surroundings(2.0 * n.z * n - vec3<f32>(0.0, 0.0, 1.0));
}

@fragment
fn fs_composite(@builtin(position) clip: vec4<f32>) -> @location(0) vec4<f32> {
    let px = vec2<i32>(clip.xy);
    let body = textureLoad(body_map, px, 0);
    let extra = textureLoad(tint_map, px, 0);
    let face = surface_at(body, extra.rgb);
    let inside = face.inside;

    // 波紋: 光を受ける斜面は明るく、 反対の斜面は暗い。
    let slope = clamp(extra.a, -1.0, 1.0);
    let crest = max(slope, 0.0);
    var shown = vec3<f32>(0.80, 0.92, 1.0) * crest * 0.75;
    var hidden = max(crest * 0.75, -slope * 0.38);
    shown += vec3<f32>(0.02, 0.07, 0.12) * max(-slope, 0.0);

    if inside > 0.0 {
        let n = face.normal;
        let strength = face.strength;
        let mirror = mirror_at(n, WATER_F0);
        let bounced = reflected(n);
        // 水の玉は向こうの景色を上下逆に集める: 上が暗く、 下の縁が明るい。
        let gathered = smoothstep(0.15, 0.95, dot(n, normalize(vec3<f32>(0.35, -0.90, 0.12))));
        let through = face.tint * (0.065 + 1.75 * gathered * gathered);
        let light = bounced * mirror + through * (1.0 - mirror);
        let water = to_srgb(vec3<f32>(1.0) - exp(-light * 1.25)) * strength;
        // 真ん中は透けて、 縁は濃い。
        let solid = strength * mix(0.10, 0.80, smoothstep(0.35, 0.97, length(n.xy)));
        let cover = clamp(max(solid, max(water.r, max(water.g, water.b))), 0.0, 1.0);
        shown = mix(shown, water, inside * strength);
        hidden = mix(hidden, cover, inside * strength);
    }
    if hidden <= 0.002 { discard; }
    return vec4<f32>(select(shown, from_srgb(shown), cam.screen.w > 0.5), hidden);
}

/// 濃い液体。 向こうは透けず、 厚い真ん中ほど暗く沈み、 縁に光が回る。
@fragment
fn fs_composite_thick(@builtin(position) clip: vec4<f32>) -> @location(0) vec4<f32> {
    let px = vec2<i32>(clip.xy);
    let face = surface_at(textureLoad(body_map, px, 0), textureLoad(tint_map, px, 0).rgb);
    let cover = face.inside * face.strength;
    if cover <= 0.002 { discard; }
    // 厚く溜まった所は平らで、 縁だけが盛り上がる。
    let pool = smoothstep(THICK_BEVEL.x, THICK_BEVEL.y, face.level);
    let n = normalize(vec3<f32>(face.normal.xy * (1.0 - 0.88 * pool), face.normal.z));
    let mirror = mix(THICK_F0, mirror_at(n, THICK_F0), THICK_RIM);
    let facing = max(dot(n, normalize(vec3<f32>(-0.45, 0.70, 0.55))), 0.0);
    let body = face.tint * (0.30 + 0.95 * facing) * mix(1.0, 0.72, pool);
    let light = body * (1.0 - mirror) + min(reflected(n), vec3<f32>(THICK_SHINE)) * mirror;
    let shown = to_srgb(vec3<f32>(1.0) - exp(-light * 1.25)) * cover;
    return vec4<f32>(select(shown, from_srgb(shown), cam.screen.w > 0.5), cover);
}

// 竜巻。 漏斗は 1 個 = 1 枚の板で、 中を奥へ進みながら土煙の濃さと影を貯める。
// 長さは高さを 1 とした比で考える (x = 右、 y = 上、 z = 手前)。

/// 進む回数: 漏斗だけの所と、 足元の砂ぼこりも通る所。
const STEPS: i32 = 40;
const STEPS_LOW: i32 = 72;
/// 砂ぼこりの広さを進む時も、 真ん中の細い柱を飛び越さないよう、 中ほどを細かく刻む割合。
const EVEN: f32 = 0.45;
/// 濃さ (大きいほど中が見えない)。
const THICK: f32 = 5.0;
/// 光の来る向き。
const SUN: vec3<f32> = vec3<f32>(-0.62, 0.52, 0.59);
/// 縞が 1 周の間に昇る割合と、 縦に並ぶこぶの数。
const CLIMB: f32 = 1.6;
const BANDS: f32 = 9.0;
/// 縞の傾き (高さ 1 の間に、 表の何個ぶん回り込むか)。
const SCREW: f32 = 11.0;
/// 足元の砂ぼこりの高さと、 広がり (漏斗の上の半径を 1 として)。
const SKIRT_TALL: f32 = 0.085;
const SKIRT_WIDE: f32 = 0.95;

struct Funnel {
    @builtin(position) clip: vec4<f32>,
    // 板の上の位置 (高さを 1 として)
    @location(0) p: vec2<f32>,
    // 上の端の半径, 伸び, ほどけ, 濃さ
    @location(1) @interpolate(flat) state: vec4<f32>,
    // 回った数, うねり, 種
    @location(2) @interpolate(flat) spin: vec3<f32>,
    @location(3) @interpolate(flat) dust: vec3<f32>,
    @location(4) @interpolate(flat) smoke: vec3<f32>,
};

@vertex
fn vs_main(
    @builtin(vertex_index) vi: u32,
    @location(0) at: vec4<f32>,
    @location(1) state: vec4<f32>,
    @location(2) spin: vec3<f32>,
    @location(3) dust: vec3<f32>,
    @location(4) smoke: vec3<f32>,
) -> Funnel {
    var out: Funnel;
    out.clip = nowhere();
    let base = to_screen(at.xyz);
    let tall = at.w * base.z;
    if base.z <= 0.0 || tall < 1.0 || state.y <= 0.0 || state.w <= 0.0 { return out; }
    let radius = state.x / at.w;
    let c = corner(vi);
    let half_wide = radius * 1.5 + 0.26;
    out.p = vec2<f32>(c.x * half_wide, mix(-0.16 - radius * 0.35, 1.12 + radius * 0.35, c.y * 0.5 + 0.5));
    out.clip = clip_at(base.xy + out.p * tall);
    out.state = vec4<f32>(radius, state.yzw);
    out.spin = spin;
    out.dust = dust;
    out.smoke = smoke;
    return out;
}

/// 漏斗の半径。 ★twister.rs の `width` と同じ式。
fn width(h: f32, radius: f32, worn: f32) -> f32 {
    return radius * (0.11 + 0.89 * pow(max(h, 0.0), 1.7)) * (1.0 - 0.45 * worn);
}

/// 幹のずれ (右、 手前)。 ★twister.rs の `axis` と同じ式。
fn axis(h: f32, spin: vec3<f32>, worn: f32) -> vec2<f32> {
    let bend = 0.11 * h * (0.45 + 0.55 * h) * (1.0 + 1.2 * worn);
    return bend * vec2<f32>(sin(h * 3.4 - spin.y + spin.z), cos(h * 2.7 - spin.y * 0.8 + spin.z * 1.7));
}

@fragment
fn fs_main(in: Funnel) -> @location(0) vec4<f32> {
    let radius = in.state.x;
    let grown = in.state.y * 1.25;
    let worn = in.state.z;
    let turns = in.spin.x;
    // 目に見える高さはほぼ板の縦の位置。 その前後で一番太い所まで届く奥行きだけを進む。
    let level = clamp(in.p.y / LEAN.y, 0.0, 1.0);
    let ahead = width(min(level + radius * 0.35, 1.0), radius, worn);
    let skirt_reach = radius * SKIRT_WIDE * 1.5 * (1.0 - smoothstep(0.10, 0.32, level));
    let reach = max(ahead * 1.35 + 0.02, skirt_reach);
    let middle = axis(level, in.spin, worn);
    let depth = middle.y * LEAN.y + level * LEAN.x;
    if abs(in.p.x - middle.x) > reach + 0.03 { discard; }
    let low = skirt_reach > ahead * 1.35 + 0.02;
    let steps = select(STEPS, STEPS_LOW, low);
    let even = select(1.0, EVEN, low);
    let grain = grain_at(in.clip.xy);

    var light = vec3<f32>(0.0);
    var clear = 1.0;
    for (var i = 0; i < steps; i++) {
        let t = 1.0 - 2.0 * (f32(i) + grain) / f32(steps);
        let ds = 2.0 * reach * (even + 3.0 * (1.0 - even) * t * t) / f32(steps);
        // 視線は少し下を向いているので、 手前ほど高い所を通る。
        let d = depth + reach * t * (even + (1.0 - even) * t * t);
        let at = standing(in.p, d);
        let h = at.y;
        if h < 0.0 || h > 1.08 { continue; }
        let off = at.xz - axis(h, in.spin, worn);
        let r = length(off);
        let wide = width(h, radius, worn);
        let around = atan2(off.y, off.x) / TAU;
        let climb = h * BANDS - turns * CLIMB;

        // 回る向きに伸びた縞。 細かい方は少し速く回って、 奥行きが出る。
        let spun = around * CELLS - turns * CELLS + h * SCREW;
        let deep = r / wide;
        let broad = table(vec3<f32>(spun, climb, deep * 1.1 + in.spin.z)).x;
        let fine = table(vec3<f32>(spun * 3.0 - turns * CELLS, climb * 2.6 + in.spin.z, deep * 2.4)).x;

        // 漏斗: 壁が濃く、 真ん中はからっぽに近い。
        let edge = 0.74 + 0.42 * broad + 0.20 * fine - 0.35 * worn;
        var body = smoothstep(edge + 0.02, edge - 0.26, deep);
        body *= mix(0.22, 1.0, smoothstep(0.30, 0.90, deep / max(edge, 0.1)));
        body *= mix(0.16, 1.0, smoothstep(0.12, 0.62, broad * 0.7 + fine * 0.3));
        let ragged = h + 0.20 * (broad - 0.4);
        body *= 1.0 - smoothstep(0.74, 1.0, ragged);
        body *= 1.0 - smoothstep(grown - 0.16, grown, ragged);
        // 地面際は砂ぼこりに紛れる。
        body *= mix(0.12, 1.0, smoothstep(0.0, 0.07, h));
        // ほどける時は、 地面から離れて上へ消えていく。
        body *= smoothstep(worn * 1.25 - 0.22, worn * 1.25, ragged + 0.02);

        // 足元の砂ぼこり: 低く広がる輪。
        var skirt = 0.0;
        if h < SKIRT_TALL * 3.0 {
            // 渦が伸びるのに合わせて、 外へ広がる。
            let ring = r / (radius * SKIRT_WIDE * mix(0.35, 1.0, in.state.y));
            let puff = table(vec3<f32>(around * CELLS * 2.0 - turns * CELLS, h * 26.0 - turns * 2.0, ring * 5.0 + in.spin.z)).x;
            let top = h / (SKIRT_TALL * (0.45 + 1.1 * puff) * (0.5 + ring));
            skirt = exp(-top * top) * smoothstep(1.05, 0.45, ring + 0.5 * (0.45 - puff)) * (0.25 + 0.9 * puff);
            skirt *= smoothstep(0.0, 0.012, h) * smoothstep(0.0, 0.30, in.state.y) * (1.0 - smoothstep(0.15, 0.85, worn));
        }

        let dense = (body / max(wide, 0.02) + skirt * 0.9 / radius) * in.state.w * (1.0 - smoothstep(0.6, 1.0, worn));
        if dense <= 0.001 { continue; }
        let caught = 1.0 - exp(-dense * THICK * ds);

        // 丸い筒としての陰影と、 縞の谷の影。
        let facing = off / max(r, 1e-4);
        let lit = 0.5 + 0.5 * dot(vec3<f32>(facing.x, 0.25, facing.y), SUN);
        let shade = (0.22 + 1.05 * lit * lit) * mix(0.42, 1.12, broad * 0.65 + fine * 0.35);
        let color = mix(in.dust, in.smoke, smoothstep(0.02, 0.50, h + 0.15 * (broad - 0.4)));
        light += clear * caught * color * shade;
        clear *= 1.0 - caught;
        if clear < 0.02 { break; }
    }
    let solid = 1.0 - clear;
    if solid <= 0.002 { discard; }
    return vec4<f32>(light, solid);
}

struct Chunk {
    @builtin(position) clip: vec4<f32>,
    // 中心からの位置 (px): x = 長い方、 y = 短い方
    @location(0) p: vec2<f32>,
    @location(1) @interpolate(flat) size: vec2<f32>,
    @location(2) @interpolate(flat) leaf: f32,
    @location(3) @interpolate(flat) color: vec4<f32>,
};

@vertex
fn vs_debris(
    @builtin(vertex_index) vi: u32,
    @location(0) at: vec4<f32>,
    @location(1) along: vec4<f32>,
    @location(2) color: vec4<f32>,
) -> Chunk {
    var out: Chunk;
    out.clip = nowhere();
    let center = to_screen(at.xyz);
    if center.z <= 0.0 || color.a <= 0.0 { return out; }
    let long = along.xy * center.z;
    let len = max(length(long), 0.6);
    let axis_px = select(vec2<f32>(1.0, 0.0), long / max(length(long), 1e-6), length(long) > 1e-3);
    out.size = vec2<f32>(len, max(at.w * center.z, 0.5));
    out.p = corner(vi) * (out.size + 1.0);
    out.clip = clip_at(center.xy + axis_px * out.p.x + vec2<f32>(-axis_px.y, axis_px.x) * out.p.y);
    out.leaf = along.w;
    out.color = color;
    return out;
}

@fragment
fn fs_debris(in: Chunk) -> @location(0) vec4<f32> {
    let t = abs(in.p.x) / in.size.x;
    let wide = in.size.y * mix(1.0 - 0.25 * t, max(1.0 - t * t, 0.0), in.leaf);
    let inside = clamp(wide - abs(in.p.y) + 0.5, 0.0, 1.0) * clamp(in.size.x - abs(in.p.x) + 0.5, 0.0, 1.0);
    if inside <= 0.0 { discard; }
    return over(in.color.rgb, in.color.a * inside);
}

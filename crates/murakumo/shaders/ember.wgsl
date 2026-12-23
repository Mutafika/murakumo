// 燃える粒 (頭) と、 それがこぼす火の粉。 位置は全部ここで式から求める。
// 出力は上限の無い光の量 (加算)。 白飛びやにじみは glow.wgsl が付ける。

struct Camera {
    view_proj: mat4x4<f32>,
    // xy = 描画先の大きさ (px), z = 画面中央・距離 1 での 1 world あたりの px
    screen: vec4<f32>,
};

// ★ ember.rs の Emitter と同じ並び。
struct Emitter {
    origin: vec3<f32>, drag: f32,
    velocity: vec3<f32>, age: f32,
    gravity: vec3<f32>, burn_s: f32,
    head_color: vec3<f32>, head_width: f32,
    ember_color: vec3<f32>, ember_width: f32,
    rate: f32, life: f32, inherit: f32, fall: f32,
    scatter: f32, turbulence: f32, glitter: f32, blur_s: f32,
    shed_s: f32, seed: u32, core: f32, streak_s: f32,
    hold: f32, _pad0: f32, _pad1: f32, _pad2: f32,
};

@group(0) @binding(0) var<uniform> cam: Camera;
@group(0) @binding(1) var<storage, read> emitters: array<Emitter>;

/// 火の粉の寿命の短い方 (life に対する比)。
const LIFE_MIN: f32 = 0.25;
/// 火の粉が受ける空気抵抗 (1/s)。 軽いのですぐ止まる。
const EMBER_DRAG: f32 = 5.0;
/// これより細くは描かず、 その分だけ暗くする (動いた時にちらつかせない)。
const MIN_RADIUS_PX: f32 = 0.8;
/// 燃え終わりにこぼす粒の明るさ (燃え始めを 1 として)。 止まりかけの粒は同じ所へ
/// こぼし続けるので、 暗くしないと塊に見える。
const LAST_LIGHT: f32 = 0.22;
/// 縁での落ち方。 exp(-GAUSS) まで薄れた所で切る。
const GAUSS: f32 = 4.5;
/// 芯のある頭: 縁の明るさ (芯を 1 として)、 芯の細さ、 芯が白へ寄る度合い。
const RIM_LIGHT: f32 = 0.17;
const CORE_TIGHT: f32 = 26.0;
const CORE_WHITE: f32 = 0.28;
/// 頭が引く光の筋の、 根元の明るさ (頭を 1 として)。
const STREAK_LIGHT: f32 = 0.13;

struct Varying {
    @builtin(position) clip: vec4<f32>,
    // x = 進む向き, y = 横 (太さを 1 とした長さ), z = 帯の長さ
    @location(0) local: vec3<f32>,
    @location(1) @interpolate(flat) color: vec3<f32>,
    // x = 芯の強さ, y = 動きのぶれの長さ (太さを 1 として), z = 光の筋を引くなら 1
    @location(2) @interpolate(flat) shape: vec3<f32>,
};

fn hash(a: u32, b: u32) -> f32 {
    var h = (a * 0x9E3779B1u) ^ (b * 0x85EBCA77u);
    h = (h ^ (h >> 15u)) * 0x2C1B3C6Du;
    h = (h ^ (h >> 12u)) * 0x297A2D39u;
    return f32((h ^ (h >> 15u)) >> 8u) / 16777216.0;
}

fn max3(c: vec3<f32>) -> f32 {
    return max(c.r, max(c.g, c.b));
}

/// 抵抗 k の下で t 秒進む量。 x = 初速に掛ける時間, y = 加速度に掛ける時間^2。
fn glide(k: f32, t: f32) -> vec2<f32> {
    if k * t < 1e-3 { return vec2<f32>(t, 0.5 * t * t); }
    let x = (1.0 - exp(-k * t)) / k;
    return vec2<f32>(x, (t - x) / k);
}

fn path(e: Emitter, t: f32) -> vec3<f32> {
    let g = glide(e.drag, max(t, 0.0));
    return e.origin + e.velocity * g.x + e.gravity * g.y;
}

fn path_velocity(e: Emitter, t: f32) -> vec3<f32> {
    return e.velocity * exp(-e.drag * t) + e.gravity * glide(e.drag, t).x;
}

/// 生まれて a 秒後の火の粉のずれ。 元の勢いで少し流れ、 散り、 風に揺れて落ちる。
fn stray(e: Emitter, from_pos: vec3<f32>, kick: vec3<f32>, a: f32) -> vec3<f32> {
    let slow = glide(EMBER_DRAG, a);
    let sway = vec3<f32>(
        sin(from_pos.y * 1.3 + a * 2.3) + 0.5 * sin(from_pos.x * 3.1 - a * 3.7),
        0.6 * sin(from_pos.x * 1.7 + a * 2.9),
        sin(from_pos.x * 1.1 + from_pos.y * 0.7 + a * 1.9),
    );
    return kick * slow.x + sway * e.turbulence * a * a / (a + 0.4)
        - vec3<f32>(0.0, e.fall * EMBER_DRAG * slow.y, 0.0);
}

@vertex
fn vs_main(@builtin(vertex_index) vi: u32, @location(0) id: vec2<u32>) -> Varying {
    let e = emitters[id.x];
    var out: Varying;
    out.clip = vec4<f32>(2.0, 2.0, 2.0, 1.0); // 画面の外 = 描かない

    var front: vec3<f32>;
    var back: vec3<f32>;
    var width: f32;
    // 帯のうち、 動きのぶれが占める割合。 残りは光の筋。
    var smear = 1.0;
    out.shape = vec3<f32>(0.0);
    if id.y == 0u {
        let reach = max(e.blur_s, e.streak_s);
        front = path(e, e.age);
        back = path(e, e.age - reach);
        smear = e.blur_s / max(reach, 1e-6);
        out.shape = vec3<f32>(e.core, 0.0, step(1e-6, e.streak_s));
        width = e.head_width;
        out.color = e.head_color;
    } else {
        let k = id.y - 1u;
        let key = e.seed ^ (k * 0x9E3779B1u);
        let born = (f32(k) + hash(key, 1u)) / e.rate;
        let a = e.age - born;
        let life = e.life * mix(LIFE_MIN, 1.0, hash(key, 2u));
        if born > e.shed_s || a < 0.0 || a >= life { return out; }

        let start = path(e, born);
        let spread = vec3<f32>(hash(key, 3u), hash(key, 4u), hash(key, 5u)) * 2.0 - 1.0;
        let kick = path_velocity(e, born) * e.inherit + spread * e.scatter;
        front = start + stray(e, start, kick, a);
        back = start + stray(e, start, kick, max(a - e.blur_s, 0.0));

        // 大きさは揃わない: ほとんどは暗く、 たまに強く光る粒が混ざる。
        let big = pow(hash(key, 6u), 5.0);
        width = e.ember_width * mix(0.8, 1.7, big);
        // 冷めるほど青、 緑の順に抜けて赤く沈む。
        let heat = 1.0 - a / life;
        let redden = mix(vec3<f32>(1.0, pow(heat, 0.55), pow(heat, 1.6)), vec3<f32>(1.0), e.hold);
        let cooled = e.ember_color * redden * pow(heat, 1.4);
        // またたき。 消える間際に一瞬だけ白く弾ける。
        let blink = hash(key, 16u + u32(e.age * 26.0 + hash(key, 7u)));
        let steady = mix(1.0, 3.0 * blink * blink, e.glitter);
        let snap = (heat - mix(0.08, 0.35, hash(key, 8u))) * life / 0.014;
        let pop = e.glitter * 5.0 * exp(-snap * snap) * step(0.6, hash(key, 9u));
        out.color = cooled * mix(0.35, 4.0, big) * steady * mix(1.0, LAST_LIGHT, born / e.shed_s)
            + pop * mix(max3(e.ember_color) * vec3<f32>(1.0, 0.78, 0.48), e.ember_color, e.hold);
    }

    let cf = cam.view_proj * vec4<f32>(front, 1.0);
    let cb = cam.view_proj * vec4<f32>(back, 1.0);
    if cf.w <= 0.01 || cb.w <= 0.01 { return out; }
    let half_size = cam.screen.xy * 0.5;
    let pf = cf.xy / cf.w * half_size;
    let pb = cb.xy / cb.w * half_size;

    let real = width * cam.screen.z / cf.w;
    let r = max(real, MIN_RADIUS_PX);
    var axis = pf - pb;
    let len = length(axis);
    axis = select(vec2<f32>(1.0, 0.0), axis / max(len, 1e-6), len > 1e-3);
    let across = vec2<f32>(-axis.y, axis.x);

    let along01 = f32(vi >> 1u);
    let side = f32(vi & 1u) * 2.0 - 1.0;
    let p = mix(pb - axis * r, pf + axis * r, along01) + across * side * r;
    out.clip = vec4<f32>(p / half_size * cf.w, 0.5 * cf.w, cf.w);
    out.local = vec3<f32>(mix(-1.0, len / r + 1.0, along01), side, len / r);
    out.shape.y = smear * len / r;
    // 細すぎる分と、 動いて引き伸ばされた分だけ薄める。
    let shrink = min(real / r, 1.0);
    out.color *= shrink * shrink * inverseSqrt(1.0 + 0.5 * out.shape.y);
    return out;
}

@fragment
fn fs_main(in: Varying) -> @location(0) vec4<f32> {
    let core = in.shape.x;
    let len = in.local.z;
    let y2 = in.local.y * in.local.y;
    let along = in.local.x - clamp(in.local.x, len - in.shape.y, len);
    let d2 = along * along + y2;

    var light = vec3<f32>(0.0);
    if d2 < 1.0 {
        // 切れ目の明るさを引いておかないと、 大きな光の縁が円盤に見える。
        light = in.color * mix(1.0, RIM_LIGHT, core) * (exp(-GAUSS * d2) - exp(-GAUSS));
        let hot = mix(in.color, vec3<f32>(max3(in.color)), CORE_WHITE);
        light += hot * core * exp(-CORE_TIGHT * d2);
    }
    if in.shape.z > 0.0 && in.local.x < len {
        // 後ろへ行くほど細く、 暗く。
        let s = clamp(in.local.x / max(len, 1e-3), 0.0, 1.0);
        let thin = mix(0.18, 0.62, s);
        light += in.color * STREAK_LIGHT * s * s * exp(-GAUSS * y2 / (thin * thin));
    }
    if max3(light) <= 0.0 { discard; }
    return vec4<f32>(light, 0.0);
}

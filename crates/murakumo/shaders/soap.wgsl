// シャボン玉。 1 個 = 1 枚の板で、 球の表と裏の膜を画素ごとに式で求める。
// 色は膜の厚さで決まる光の干渉、 形が分かるのは窓と空の映り込み。

struct Camera {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    // xy = 描画先の大きさ (px), z = 描画先が sRGB 形式なら 1
    screen: vec4<f32>,
    // x = 膜が割れきるまで (秒), y = 飛沫が消えるまで (秒)
    burst: vec4<f32>,
};

// ★ soap.rs の SoapBubble と同じ並び。
struct Bubble {
    center: vec3<f32>, radius: f32,
    tint: vec3<f32>, opacity: f32,
    age: f32, popped_s: f32, thickness: f32, wobble: f32,
    seed: u32, _pad0: f32, _pad1: f32, _pad2: f32,
};

@group(0) @binding(0) var<uniform> cam: Camera;
@group(0) @binding(1) var<storage, read> bubbles: array<Bubble>;
@group(1) @binding(0) var sheet: texture_2d<f32>;

const TAU: f32 = 6.2831853;
const PI: f32 = 3.1415927;
/// 石けん水の屈折率と、 正面から見た時の表面 1 枚の反射率。
const WATER: f32 = 1.33;
const WATER_F0: f32 = 0.02;
/// 膜が揺れる速さ (半径 1 の玉で 1 秒あたりのラジアン)。 小さいほど速く震える。
const WOBBLE_RATE: f32 = 13.0;
/// 飛沫: 膜が縮む勢いで飛ぶ速さ (半径/秒)、 空気抵抗 (1/s)、 落ちる速さ (半径/秒)。
const SPRAY_SPEED: f32 = 9.0;
const SPRAY_DRAG: f32 = 7.0;
const SPRAY_FALL: f32 = 5.0;
/// 色を淡くする割合: 膜全体と、 強い光。
const PALE: f32 = 0.12;
const PALE_STRONG: f32 = 0.70;
/// これより小さい飛沫は描かず、 その分だけ薄くする (px)。
const MIN_DROP_PX: f32 = 0.8;

struct Varying {
    @builtin(position) clip: vec4<f32>,
    // 玉の中心から、 半径を 1 とした位置 (画面の上が +y)
    @location(0) p: vec2<f32>,
    @location(1) @interpolate(flat) id: vec2<u32>,
    // x = 半径 (px), y = 飛沫の濃さ
    @location(2) @interpolate(flat) size: vec2<f32>,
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

/// 膜に最初に穴が開く向き。 膜は上から薄くなるので、 上の方のどこか。
fn weak_spot(seed: u32) -> vec3<f32> {
    let around = hash(seed, 1u) * TAU;
    let up = mix(0.35, 0.95, hash(seed, 2u));
    let side = sqrt(1.0 - up * up);
    return vec3<f32>(side * cos(around), up, side * sin(around));
}

@vertex
fn vs_main(@builtin(vertex_index) vi: u32, @location(0) id: vec2<u32>) -> Varying {
    let b = bubbles[id.x];
    var out: Varying;
    out.clip = vec4<f32>(2.0, 2.0, 2.0, 1.0); // 画面の外 = 描かない
    out.id = id;

    var center = b.center;
    var radius = b.radius;
    out.size.y = 1.0;
    if id.y > 0u {
        // 膜が縮んでいく縁から、 縁の進む向きへ飛び散る。
        let key = b.seed ^ (id.y * 0x9E3779B1u);
        let hole = weak_spot(b.seed);
        let from_hole = acos(1.0 - 2.0 * hash(key, 3u));
        let t = b.popped_s - from_hole / PI * cam.burst.x;
        let life = cam.burst.y * mix(0.35, 1.0, hash(key, 4u));
        if t < 0.0 || t >= life { return out; }
        let ref_axis = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(hole.x) > 0.8);
        let u = normalize(cross(hole, ref_axis));
        let v = cross(hole, u);
        let around = hash(key, 5u) * TAU;
        let away = u * cos(around) + v * sin(around);
        let on_film = hole * cos(from_hole) + away * sin(from_hole);
        let along = away * cos(from_hole) - hole * sin(from_hole);
        let kick = (along * mix(0.3, 1.0, hash(key, 6u)) + on_film * 0.35) * SPRAY_SPEED;
        let slow = (1.0 - exp(-SPRAY_DRAG * t)) / SPRAY_DRAG;
        center += (on_film + kick * slow - vec3<f32>(0.0, SPRAY_FALL * (t - slow), 0.0)) * b.radius;
        // ほとんどは霧のように細かく、 たまに大きな滴が混ざる。
        radius *= mix(0.010, 0.045, pow(hash(key, 7u), 4.0));
        out.size.y = pow(1.0 - t / life, 1.5);
    }

    let at = cam.view * vec4<f32>(center, 1.0);
    if at.z >= -0.01 { return out; }
    let px_per_unit = cam.proj[1][1] * cam.screen.y * 0.5 / -at.z;
    let real_px = radius * px_per_unit;
    let shown_px = select(real_px, max(real_px, MIN_DROP_PX), id.y > 0u);
    if shown_px <= 0.0 { return out; }
    let shrink = min(real_px / shown_px, 1.0);
    out.size.x = shown_px;
    out.size.y *= shrink * shrink;

    // 揺れて膨らむ分と、 縁をなめらかにする 1px を足す。
    let reach = 1.0 + 1.6 * abs(b.wobble) + 1.5 / shown_px;
    out.p = (vec2<f32>(f32(vi & 1u), f32(vi >> 1u)) * 2.0 - 1.0) * reach;
    out.clip = cam.proj * vec4<f32>(at.xy + out.p * shown_px / px_per_unit, at.z, 1.0);
    return out;
}

/// 表面張力で丸く戻ろうとして揺れる輪郭 (向き → 半径)。
fn outline(b: Bubble, p: vec2<f32>) -> f32 {
    let a = atan2(p.y, p.x);
    let beat = b.age * WOBBLE_RATE * pow(max(b.radius, 0.05), -1.0);
    let s = hash(b.seed, 8u) * TAU;
    return 1.0 + b.wobble * (cos(2.0 * a - s) * cos(beat) + 0.45 * cos(3.0 * a + s) * cos(beat * 1.9 + s));
}

/// 膜の厚さ (nm)。 水が下へ流れるので上ほど薄く、 風で横に流れる縞ができる。
fn film(b: Bubble, w: vec3<f32>) -> f32 {
    let t = b.age;
    let turn = t * mix(-0.9, 0.9, hash(b.seed, 9u)) + hash(b.seed, 10u) * TAU;
    let c = cos(turn);
    let s = sin(turn);
    let r = vec3<f32>(c * w.x + s * w.z, w.y, c * w.z - s * w.x);
    // 縞の細かさは玉の大きさによらないので、 小さい玉ほど縞の数が少ない。
    let fine = clamp(0.40 + 0.42 * b.radius, 0.45, 1.0);
    var q = r * vec3<f32>(1.3, 2.3, 1.3) * fine + vec3<f32>(hash(b.seed, 11u), hash(b.seed, 12u), hash(b.seed, 13u)) * 20.0;
    q += 0.60 * sin(q.yzx * 1.7 + vec3<f32>(0.0, 1.3, 2.1) + t * 0.7);
    q += 0.32 * sin(q.zxy * 3.3 + vec3<f32>(1.1, 0.4, 2.9) - t * 1.1);
    q += 0.14 * sin(q.yzx * 6.9 + vec3<f32>(2.3, 0.9, 1.7) + t * 1.6);
    let swirl = 0.6 * sin(q.y * 2.0 + q.x * 0.9) + 0.4 * sin(q.z * 2.6 - q.x * 1.4);
    let low = 0.5 - 0.5 * w.y;
    return b.thickness * (0.16 + 0.84 * pow(low, 0.75)) * (1.0 + 0.20 * swirl);
}

/// 膜 1 枚が、 光のうちどれだけを返すか (赤・緑・青)。 表と裏の面で返った光が
/// 干渉して、 厚さと向きで色が変わる。
fn reflectance(thickness: f32, cos_in: f32) -> vec3<f32> {
    let grazing = 1.0 - cos_in;
    let face = WATER_F0 + (1.0 - WATER_F0) * grazing * grazing * grazing * grazing * grazing;
    let cos_film = sqrt(1.0 - (1.0 - cos_in * cos_in) / (WATER * WATER));
    let path = TAU * WATER * thickness * cos_film;
    // 目の感度の幅があるので、 色ごとに 3 つの波長で均す (厚い膜ほど色が淡くなる)。
    var sum = vec3<f32>(0.0);
    for (var i = 0; i < 3; i++) {
        let wave = vec3<f32>(615.0, 540.0, 452.0) + (f32(i) - 1.0) * vec3<f32>(28.0, 28.0, 22.0);
        let phase = sin(path / wave);
        let echo = 4.0 * face * phase * phase;
        sum += echo / ((1.0 - face) * (1.0 - face) + echo);
    }
    return sum / 3.0;
}

/// 周りの景色。 デスクトップの上なので何も無い代わりに、 明るい空と窓を置く。
fn surroundings(d: vec3<f32>) -> vec3<f32> {
    var light = mix(vec3<f32>(0.16, 0.15, 0.17), vec3<f32>(0.55, 0.68, 0.90), smoothstep(-0.35, 0.95, d.y));
    // 桟のある窓。 左上の手前。
    let window = normalize(vec3<f32>(-0.55, 0.62, 0.60));
    let facing = dot(d, window);
    if facing > 0.0 {
        let right = normalize(cross(vec3<f32>(0.0, 1.0, 0.0), window));
        let q = vec2<f32>(dot(d, right), dot(d, cross(window, right))) / facing;
        // 縦の桟が 1 本の、 背の高い窓。 上ほど空が明るい。
        let inside = smoothstep(vec2<f32>(0.05), vec2<f32>(-0.05), abs(q) - vec2<f32>(0.34, 0.62));
        let bar = smoothstep(0.012, 0.050, abs(q.x));
        light += vec3<f32>(38.0, 40.0, 43.0) * inside.x * inside.y * bar * mix(0.55, 1.0, smoothstep(-0.6, 0.5, q.y));
    }
    // 反対側から回り込む、 ぼんやりした明かり。
    let glow = max(dot(d, normalize(vec3<f32>(0.85, 0.05, 0.35))), 0.0);
    light += vec3<f32>(2.6, 2.2, 1.7) * pow(glow, 14.0);
    return light;
}

struct Layer {
    light: vec3<f32>,
    // 膜がどれだけ光を返す = 向こうを隠すか
    solid: vec3<f32>,
};

/// 膜 1 枚ぶん。 `n` は玉の外向き (カメラ基準)、 `facing` は見えている側の面の向き。
fn layer(b: Bubble, n: vec3<f32>, facing: vec3<f32>, blur_px: f32) -> Layer {
    let to_world = transpose(mat3x3<f32>(cam.view[0].xyz, cam.view[1].xyz, cam.view[2].xyz));
    let w = to_world * n;
    var solid = reflectance(film(b, w), facing.z);
    var light = solid * surroundings(to_world * (2.0 * facing.z * facing - vec3<f32>(0.0, 0.0, 1.0)));
    if b.popped_s >= 0.0 {
        // 穴は一瞬で広がり、 縮んだ膜は縁に集まって光る。
        let hole = weak_spot(b.seed);
        let ragged = 0.10 * sin(w.x * 9.0 + w.z * 7.0 + f32(b.seed & 255u)) + 0.06 * sin(w.y * 17.0 - w.x * 13.0);
        let from_edge = acos(clamp(dot(w, hole), -1.0, 1.0)) + ragged - b.popped_s / cam.burst.x * (PI + 0.2);
        let there = smoothstep(-blur_px, blur_px, from_edge);
        let bead = there * exp(-from_edge * from_edge / 0.006) * 0.55;
        light = light * there + vec3<f32>(0.85, 0.92, 1.0) * bead;
        solid = solid * there + vec3<f32>(bead);
    }
    return Layer(light, solid);
}

/// 光と隠す量から、 重ねる値 (画面の値で premultiplied) を作る。
fn develop(light: vec3<f32>, solid: vec3<f32>, strength: f32) -> vec4<f32> {
    // 写真のように頭打ちにする。 窓のように強い光は、 膜の色が薄れて白くなる。
    let peak = max3(light);
    let pale = PALE + (PALE_STRONG - PALE) * smoothstep(0.3, 2.2, peak);
    let c = mix(vec3<f32>(1.0) - exp(-light), vec3<f32>(1.0 - exp(-peak)), pale);
    let shown = to_srgb(c) * strength;
    // 透明ウィンドウの合成は画面の値 (sRGB) のまま行われる。 明るい背景の上でも
    // 色が飛ばないよう、 一番強い成分のぶんは下を隠す。
    let hidden = clamp(max(max3(shown), strength * dot(solid, vec3<f32>(1.0 / 3.0))), 0.0, 1.0);
    return vec4<f32>(shown, hidden);
}

@fragment
fn fs_main(in: Varying) -> @location(0) vec4<f32> {
    let b = bubbles[in.id.x];
    let soft = 1.0 / in.size.x;
    if in.id.y > 0u {
        // 飛沫は小さな水の玉。 上が明るく、 縁が暗い。
        let d = length(in.p);
        let inside = 1.0 - smoothstep(1.0 - soft, 1.0 + soft, d);
        let light = vec3<f32>(0.80, 0.90, 1.0) * mix(0.35, 1.0, smoothstep(-0.8, 0.8, in.p.y)) * b.tint;
        return develop(light, vec3<f32>(0.6), inside * in.size.y * min(b.opacity, 1.0));
    }

    let q = in.p / outline(b, in.p);
    let d = length(q);
    let inside = 1.0 - smoothstep(1.0 - soft, 1.0 + soft, d);
    if inside <= 0.0 { discard; }
    let flat_n = q * min(1.0, 0.9999 / max(d, 1e-6));
    let z = sqrt(max(1.0 - dot(flat_n, flat_n), 0.0));

    // 手前の膜と、 その向こうに見える奥の膜 (内側から見るので像は逆さになる)。
    let blur = 2.0 * soft / max(z, 0.15);
    let front = layer(b, vec3<f32>(flat_n, z), vec3<f32>(flat_n, z), blur);
    let back = layer(b, vec3<f32>(flat_n, -z), vec3<f32>(-flat_n, z), blur);
    let light = front.light + back.light * (1.0 - front.solid);
    let solid = front.solid + back.solid * (1.0 - front.solid);
    return develop(light * b.tint * b.opacity, solid, inside * min(b.opacity, 1.0));
}

@vertex
fn vs_composite(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    return vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
}

/// 重ね終わった絵を描画先へ移す。
@fragment
fn fs_composite(@builtin(position) clip: vec4<f32>) -> @location(0) vec4<f32> {
    let c = textureLoad(sheet, vec2<i32>(clip.xy), 0);
    if c.a <= 0.0 { discard; }
    return vec4<f32>(select(c.rgb, from_srgb(c.rgb), cam.screen.z > 0.5), c.a);
}

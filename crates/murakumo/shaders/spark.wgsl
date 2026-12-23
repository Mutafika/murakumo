// 火花 — カメラを向く光の帯 (head → mid → tail を通る 2 次曲線) を加算で描く。
//
// 出力は premultiplied。 rgb は足し込み、 alpha は `coverage` の分だけ下を隠す:
//   coverage = 0 … 純粋な加算 (黒背景で一番きれい)
//   coverage = 1 … 普通の over
// 透明ウィンドウの上では、 小さいと明るい背景で色が飛ぶので大きめにする。

struct SparkUniform {
    view_proj: mat4x4<f32>,
    eye: vec4<f32>,      // xyz = カメラ位置
    params: vec4<f32>,   // x = coverage
};

@group(0) @binding(0)
var<uniform> u: SparkUniform;

// ★ spark.rs の SEGMENTS と同じ値にする (テストで確かめる)。
const SEGMENTS: u32 = 8u;

/// 尾の先端の太さ (頭に対する比)。
const TAIL_WIDTH: f32 = 0.35;
/// 芯の鋭さ / 周りのにじみの強さと落ち方。
const CORE_SHARPNESS: f32 = 26.0;
const HALO_GAIN: f32 = 0.22;
const HALO_FALLOFF: f32 = 2.5;
/// 尾へ向かう明るさの落ち方。
const TAIL_FALLOFF: f32 = 1.6;
/// 芯を白く飛ばす割合。 明るさ 1 未満の粒はその分だけ色を残す (暗い火の粉や
/// 広い光が灰色にならないように)。
const WHITE_HOT: f32 = 0.65;
const EPS: f32 = 1e-5;

struct SparkInput {
    @location(0) head_width: vec4<f32>,  // xyz = 頭, w = にじみまで含めた半幅
    @location(1) mid: vec4<f32>,
    @location(2) tail: vec4<f32>,
    @location(3) color: vec4<f32>,       // rgb = 頭の色 (linear), a = 明るさ
    @location(4) tail_color: vec4<f32>,  // rgb = 尾の色 (linear)
};

struct SparkVarying {
    @builtin(position) clip: vec4<f32>,
    // x = 帯の横方向 (-1..1), y = 端の丸みの方向 (-1..1、 帯の中では 0), z = 尾への進み (0..1)
    @location(0) local: vec3<f32>,
    @location(1) color: vec4<f32>,
    @location(2) tail_color: vec3<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32, in: SparkInput) -> SparkVarying {
    let head = in.head_width.xyz;
    let width = in.head_width.w;
    // mid を通る 2 次ベジエの制御点。
    let ctrl = 2.0 * in.mid.xyz - 0.5 * (head + in.tail.xyz);

    // 行: 0 = 頭の丸み, 1..=SEGMENTS+1 = 帯, SEGMENTS+2 = 尾の丸み。
    let row = vi / 2u;
    let side = select(-1.0, 1.0, (vi & 1u) == 1u);
    let t = clamp((f32(row) - 1.0) / f32(SEGMENTS), 0.0, 1.0);
    var cap = 0.0;
    if row == 0u { cap = -1.0; }
    if row == SEGMENTS + 2u { cap = 1.0; }

    let a = mix(head, ctrl, t);
    let b = mix(ctrl, in.tail.xyz, t);
    let center = mix(a, b, t);

    let to_eye = normalize(u.eye.xyz - center);
    var up = vec3<f32>(0.0, 1.0, 0.0);
    if abs(to_eye.y) > 0.99 { up = vec3<f32>(1.0, 0.0, 0.0); }
    // 帯の進む向きのうち、 カメラから見える成分。 止まっている粒では任意の向きでよい。
    var dir = b - a;
    dir = dir - to_eye * dot(dir, to_eye);
    if length(dir) < EPS { dir = up - to_eye * dot(up, to_eye); }
    dir = normalize(dir);
    let across = cross(to_eye, dir);

    // 帯が太さより短い (= ほぼ点) 時は尾の減衰を効かせず、 丸い粒として見せる。
    let stretch = smoothstep(0.0, width, distance(head, in.tail.xyz));
    let along = t * stretch;
    let w = width * mix(1.0, TAIL_WIDTH, along);

    var out: SparkVarying;
    out.clip = u.view_proj * vec4<f32>(center + (across * side + dir * cap) * w, 1.0);
    out.local = vec3<f32>(side, cap, along);
    out.color = in.color;
    out.tail_color = in.tail_color.rgb;
    return out;
}

@fragment
fn fs_main(in: SparkVarying) -> @location(0) vec4<f32> {
    let d = length(in.local.xy);
    if d >= 1.0 { discard; }
    let fall = pow(1.0 - in.local.z, TAIL_FALLOFF);
    let core = exp(-d * d * CORE_SHARPNESS);
    let halo = pow(1.0 - d, HALO_FALLOFF) * HALO_GAIN;

    let base = mix(in.color.rgb, in.tail_color, in.local.z);
    let hot = mix(base, vec3<f32>(1.0), core * fall * WHITE_HOT * min(in.color.a, 1.0));
    let rgb = (hot * core + base * halo) * fall * in.color.a;
    let lum = clamp(max(rgb.r, max(rgb.g, rgb.b)), 0.0, 1.0);
    // 透明ウィンドウの合成は sRGB の値のまま行われる。 linear の明るさで隠すと
    // 足りず、 明るい背景の上で色が白く飛ぶので、 見た目の明るさに直して使う。
    return vec4<f32>(rgb, pow(lum, 1.0 / 2.2) * u.params.x);
}

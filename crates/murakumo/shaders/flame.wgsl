// 炎。 1 個 = 1 枚の板で、 中を奥へ進みながら光を貯める。 volume.wgsl の後に付ける。
// 長さは高さを 1 とした比で考える (x = 右、 y = 上、 z = 手前)。

/// 進む回数: 中まで燃える炎と、 壁の薄い筒。
const STEPS: i32 = 30;
const STEPS_HOLLOW: i32 = 80;
/// 壁がある範囲の、 内側と外側 (根元の半径を 1 として。 揺れと厚みを含む)。
const WALL: vec2<f32> = vec2<f32>(0.18, 1.34);
/// 濃さ (大きいほど芯が詰まって見える)。
const THICK: f32 = 2.6;
/// 濃い所が向こうを隠す割合。 残りは光だけを足す。
const SOLID: f32 = 0.45;
/// 芯の明るさと、 縁の明るさ。
const CORE: f32 = 3.6;
const RIM: f32 = 0.40;

struct Varying {
    @builtin(position) clip: vec4<f32>,
    // 板の上の位置 (高さを 1 として)
    @location(0) p: vec2<f32>,
    // 根元の半径, 筒か, 伸び, 消え具合
    @location(1) @interpolate(flat) state: vec4<f32>,
    // 昇る動き, 種, 明るさ
    @location(2) @interpolate(flat) go: vec3<f32>,
    @location(3) @interpolate(flat) hot: vec3<f32>,
    @location(4) @interpolate(flat) cool: vec3<f32>,
};

@vertex
fn vs_main(
    @builtin(vertex_index) vi: u32,
    @location(0) at: vec4<f32>,
    @location(1) state: vec4<f32>,
    @location(2) go: vec3<f32>,
    @location(3) hot: vec3<f32>,
    @location(4) cool: vec3<f32>,
) -> Varying {
    var out: Varying;
    out.clip = nowhere();
    let base = to_screen(at.xyz);
    let tall = at.w * base.z;
    if base.z <= 0.0 || tall < 1.0 || state.z <= 0.0 || state.w >= 1.0 || go.z <= 0.0 { return out; }
    let radius = state.x / at.w;
    let c = corner(vi);
    out.p = vec2<f32>(c.x * (radius * 1.7 + 0.14), mix(-0.04 - radius * 0.5, 1.2 + radius * 0.4, c.y * 0.5 + 0.5));
    out.clip = clip_at(base.xy + out.p * tall);
    out.state = vec4<f32>(radius, state.yzw);
    out.go = go;
    out.hot = hot;
    out.cool = cool;
    return out;
}

/// 中まで燃える炎。 x = 縁からの深さ (外なら負)、 y = 熱さ (0..1)。 `h` は伸びた高さを 1 とした高さ。
fn blaze(at: vec3<f32>, h: f32, radius: f32, go: vec3<f32>) -> vec2<f32> {
    let side = at.xz / radius;
    // 大きくうねり、 上ほど大きく振れる。
    let sway = table(vec3<f32>(side.x * 0.35 + go.y, h * 1.3 - go.x * 0.55, side.y * 0.35)).y - 0.5;
    let x = side.x + sway * 3.2 * h;
    let r = length(vec2<f32>(x, side.y));
    // しずくの形: 少し上が一番太く、 先は尖る。
    let wide = mix(0.70, 1.12, smoothstep(0.0, 0.22, h)) * pow(max(1.0 - h, 0.0), 0.9);
    // 縦に伸びた舌が、 昇りながら千切れる。
    let lick = table(vec3<f32>(x * 1.3, h * 1.9 - go.x, side.y * 1.3 + go.y)).x;
    let fine = table(vec3<f32>(x * 3.3, h * 4.4 - go.x * 2.1, side.y * 3.3 + go.y)).x;
    let torn = 1.0 - 1.25 * lick - 0.6 * fine;
    let deep = 1.0 - r / max(wide, 0.02) - mix(0.15, 1.15, h) * torn - 0.8 * smoothstep(0.72, 1.0, h);
    return vec2<f32>(deep, clamp(deep * 1.1, 0.0, 1.0) * mix(1.0, 0.45, h) * (0.35 + 1.1 * lick + 0.3 * fine));
}

/// 筒の壁だけが燃える時。
fn aura(at: vec3<f32>, h: f32, radius: f32, go: vec3<f32>) -> vec2<f32> {
    let r = length(at.xz) / radius;
    if r < WALL.x || r > WALL.y { return vec2<f32>(-1.0, 0.0); }
    let around = atan2(at.z, at.x) / TAU * CELLS;
    // 向きごとに高さの違う舌が、 真上へ流れる。
    let reach = table(vec3<f32>(around * 2.0, go.x * 0.30, go.y)).x * 0.7 + table(vec3<f32>(around * 5.0, go.x * 0.5, go.y + 3.0)).x * 0.6;
    let tall = h / (0.22 + 1.05 * reach);
    let streak = table(vec3<f32>(around * 4.0, h * 0.9 - go.x * 0.9, go.y)).x;
    let fine = table(vec3<f32>(around * 8.0, h * 2.2 - go.x * 1.8, go.y + 1.0)).x;
    // ほぼまっすぐ立ち、 上で少しすぼむ。 舌ごとに内と外へ揺れる。
    let wall = 0.96 - 0.40 * h * h + 0.40 * (table(vec3<f32>(around * 2.0, h * 1.1 - go.x * 0.7, go.y + 5.0)).y - 0.5) * smoothstep(0.0, 0.5, h);
    let deep = 1.0 - abs(r - wall) / 0.16 - 0.9 * tall * tall;
    let line = clamp(1.7 * streak + 0.8 * fine - 0.55, 0.0, 1.4);
    return vec2<f32>(deep * smoothstep(0.0, 0.3, line + 0.35 * (1.0 - tall)), line * (1.0 - 0.75 * min(tall, 1.0)));
}

@fragment
fn fs_main(in: Varying) -> @location(0) vec4<f32> {
    let radius = in.state.x;
    let hollow = in.state.y > 0.5;
    let grown = in.state.z;
    let worn = in.state.w;
    // 筒は、 端ほど奥行きが短い。 薄い壁を粗く飛ばさないよう、 その分だけ細かく進む。
    let outer = WALL.y * radius;
    let reach = select(radius * 1.45, sqrt(max(outer * outer - in.p.x * in.p.x, 0.0)) / LEAN.y, hollow);
    let middle = max(in.p.y / LEAN.y, 0.0) * LEAN.x;
    let steps = select(STEPS, STEPS_HOLLOW, hollow);
    let ds = 2.0 * reach / f32(steps);
    let grain = grain_at(in.clip.xy);

    var light = vec3<f32>(0.0);
    var clear = 1.0;
    for (var i = 0; i < steps; i++) {
        let at = standing(in.p, middle + reach - (f32(i) + grain) * ds);
        let h = at.y / grown;
        if h < 0.0 || h > 1.2 { continue; }
        var here: vec2<f32>;
        if hollow { here = aura(at, h, radius, in.go); } else { here = blaze(at, h, radius, in.go); }
        // 消える時は根元から薄くなって、 先だけが昇って残る。
        let deep = here.x - worn * (1.75 - 0.9 * h);
        if deep <= 0.0 { continue; }
        let heat = clamp(here.y - 0.6 * worn, 0.0, 1.0);
        // 地面際は暗く溶け込む。
        var dense = smoothstep(0.0, 0.45, deep) * smoothstep(-0.01, 0.13, h);
        if hollow { dense *= 0.22 + 1.9 * heat; }
        let caught = 1.0 - exp(-dense * THICK * ds / radius);
        let color = mix(in.cool, in.hot, smoothstep(0.15, 0.75, heat * smoothstep(-0.05, 0.16, h)));
        light += clear * caught * color * mix(RIM, CORE, heat * heat);
        clear *= 1.0 - caught * SOLID;
    }
    let solid = 1.0 - clear;
    if solid <= 0.001 { discard; }
    return vec4<f32>(light * in.go.z, solid * min(in.go.z, 1.0));
}

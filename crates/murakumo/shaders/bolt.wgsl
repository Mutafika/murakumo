// 稲妻の 1 区間。 重なりは「強い方」で合わせるので、 折れ目が玉にならない。

/// これより細くは描かず、 その分だけ暗くする。
const MIN_RADIUS_PX: f32 = 0.7;
/// 周りの空気の光: 届く広さ (芯の半径を 1 として)、 強さ、 薄れ方。
const AIR_REACH: f32 = 16.0;
const AIR_LIGHT: f32 = 0.035;
const AIR_FALL: f32 = 0.09;

struct Varying {
    @builtin(position) clip: vec4<f32>,
    // 画面の中央からの位置 (px)
    @location(0) p: vec2<f32>,
    @location(1) @interpolate(flat) line: vec4<f32>,
    // 両端の (半径 px, 明るさ)
    @location(2) @interpolate(flat) ends: vec4<f32>,
    @location(3) @interpolate(flat) color: vec3<f32>,
};

@vertex
fn vs_main(
    @builtin(vertex_index) vi: u32,
    @location(0) a: vec4<f32>,
    @location(1) b: vec4<f32>,
    @location(2) color: vec3<f32>,
    @location(3) light: vec2<f32>,
) -> Varying {
    var out: Varying;
    out.clip = nowhere();
    let from_px = to_screen(a.xyz);
    let to_px = to_screen(b.xyz);
    if from_px.z <= 0.0 || to_px.z <= 0.0 || max(light.x, light.y) <= 0.0 { return out; }

    let real = vec2<f32>(a.w * from_px.z, b.w * to_px.z);
    let r = max(real, vec2<f32>(MIN_RADIUS_PX));
    let thin = min(real / r, vec2<f32>(1.0));
    out.line = vec4<f32>(from_px.xy, to_px.xy);
    out.ends = vec4<f32>(r.x, light.x * thin.x, r.y, light.y * thin.y);
    out.color = color;

    let along = to_px.xy - from_px.xy;
    let len = length(along);
    let axis = select(vec2<f32>(1.0, 0.0), along / max(len, 1e-6), len > 1e-3);
    let across = vec2<f32>(-axis.y, axis.x);
    let reach = max(r.x, r.y) * AIR_REACH;
    let c = corner(vi);
    out.p = mix(from_px.xy, to_px.xy, c.y * 0.5 + 0.5) + (axis * c.y + across * c.x) * reach;
    out.clip = clip_at(out.p);
    return out;
}

@fragment
fn fs_main(in: Varying) -> @location(0) vec4<f32> {
    let ab = in.line.zw - in.line.xy;
    let ap = in.p - in.line.xy;
    let h = clamp(dot(ap, ab) / max(dot(ab, ab), 1e-6), 0.0, 1.0);
    let end = mix(in.ends.xy, in.ends.zw, h);
    let d = length(ap - ab * h) / end.x;
    if d >= AIR_REACH { discard; }

    // 芯は色を失うほど熱く、 周りの空気だけが青く光る。
    let core = exp(-1.6 * d * d);
    let rim = 1.0 - d / AIR_REACH;
    let air = AIR_LIGHT * rim * rim / (1.0 + AIR_FALL * d * d);
    let hot = mix(in.color, vec3<f32>(1.0), 0.8);
    return vec4<f32>((hot * core + in.color * air) * end.y, 0.0);
}

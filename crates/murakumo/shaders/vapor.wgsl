// 日の当たる煙と雲。 1 個 = 1 枚の板で、 つないだ塊の中を奥へ進みながら光と影を貯める。
// volume.wgsl の後に付ける。

/// ★vapor.rs の `MAX_LOBES` と同じ値にする。
const LOBES: i32 = 10;
const STEPS: i32 = 36;
/// 塊が膨らんでも収まる広さ (半径を 1 として)。
const REACH: f32 = 1.35;
/// 濃さ (大きいほど中が見えない)。
const THICK: f32 = 7.0;
/// 塊どうしのつながりやすさ (小さいほどなめらかにつながる)。
const JOIN: f32 = 5.0;
/// 細かい凹凸の深さ (雲、 煙)。
const FINER_AMP: vec2<f32> = vec2<f32>(0.13, 0.42);
/// 光の来る向き。
const SUN: vec3<f32> = vec3<f32>(-0.46, 0.76, 0.46);

var<private> lobes: array<vec4<f32>, LOBES>;

struct Varying {
    @builtin(position) clip: vec4<f32>,
    // 根元からの位置 (world)
    @location(0) p: vec2<f32>,
    // もくもくの大きさ, 奥行きの半分, 塊の上の端, 底を切るか
    @location(1) @interpolate(flat) size: vec4<f32>,
    // 湧き上がり, 崩れ具合, 種
    @location(2) @interpolate(flat) state: vec3<f32>,
    // rgb = 日の当たる所の色, a = 煙らしさ
    @location(3) @interpolate(flat) lit: vec4<f32>,
    @location(4) @interpolate(flat) shade: vec3<f32>,
    @location(5) @interpolate(flat) l0: vec4<f32>,
    @location(6) @interpolate(flat) l1: vec4<f32>,
    @location(7) @interpolate(flat) l2: vec4<f32>,
    @location(8) @interpolate(flat) l3: vec4<f32>,
    @location(9) @interpolate(flat) l4: vec4<f32>,
    @location(10) @interpolate(flat) l5: vec4<f32>,
    @location(11) @interpolate(flat) l6: vec4<f32>,
    @location(12) @interpolate(flat) l7: vec4<f32>,
    @location(13) @interpolate(flat) l8: vec4<f32>,
    @location(14) @interpolate(flat) l9: vec4<f32>,
};

@vertex
fn vs_main(
    @builtin(vertex_index) vi: u32,
    @location(0) at: vec4<f32>,
    @location(1) state: vec4<f32>,
    @location(2) lit: vec4<f32>,
    @location(3) shade: vec3<f32>,
    @location(4) l0: vec4<f32>,
    @location(5) l1: vec4<f32>,
    @location(6) l2: vec4<f32>,
    @location(7) l3: vec4<f32>,
    @location(8) l4: vec4<f32>,
    @location(9) l5: vec4<f32>,
    @location(10) l6: vec4<f32>,
    @location(11) l7: vec4<f32>,
    @location(12) l8: vec4<f32>,
    @location(13) l9: vec4<f32>,
) -> Varying {
    var out: Varying;
    out.clip = nowhere();
    let base = to_screen(at.xyz);
    lobes = array<vec4<f32>, LOBES>(l0, l1, l2, l3, l4, l5, l6, l7, l8, l9);
    var low = vec2<f32>(1e6);
    var high = vec2<f32>(-1e6);
    var deep = 0.0;
    for (var i = 0; i < LOBES; i++) {
        let l = lobes[i];
        if l.z <= 0.0 || l.w <= 0.0 { continue; }
        low = min(low, l.xy - l.z * REACH);
        high = max(high, l.xy + l.z * REACH);
        deep = max(deep, l.z * REACH + abs(aside(i)) * l.z);
    }
    if base.z <= 0.0 || at.w <= 0.0 || deep * base.z < 0.5 { return out; }
    out.p = mix(low, high, corner(vi) * 0.5 + 0.5);
    out.clip = clip_at(base.xy + out.p * base.z);
    out.size = vec4<f32>(at.w, deep, high.y, state.w);
    out.state = state.xyz;
    out.lit = lit;
    out.shade = shade;
    out.l0 = l0; out.l1 = l1; out.l2 = l2; out.l3 = l3; out.l4 = l4;
    out.l5 = l5; out.l6 = l6; out.l7 = l7; out.l8 = l8; out.l9 = l9;
    return out;
}

/// 塊を手前と奥に散らす (半径を 1 として)。
fn aside(i: i32) -> f32 {
    return 0.45 * sin(f32(i) * 2.4);
}

/// `p` が体のどれだけ内側か (x、 塊の半径を 1 として) と、 そこの濃さ (y)。
fn within(p: vec3<f32>) -> vec2<f32> {
    var sum = 0.0;
    var density = 0.0;
    for (var i = 0; i < LOBES; i++) {
        let l = lobes[i];
        if l.z <= 0.0 { continue; }
        let w = exp(JOIN * (1.0 - length(p - vec3<f32>(l.xy, aside(i) * l.z)) / l.z));
        sum += w;
        density += w * l.w;
    }
    return vec2<f32>(log(max(sum, 1e-6)) / JOIN, density / max(sum, 1e-6));
}

/// 大きな凹凸 (0..1)。 雲は丸いこぶ、 煙はなめらかなうねり。
fn swell(q: vec3<f32>, soft: f32) -> f32 {
    let t = table(q);
    return mix(t.x, 1.35 * t.y - 0.25, soft);
}

@fragment
fn fs_main(in: Varying) -> @location(0) vec4<f32> {
    lobes = array<vec4<f32>, LOBES>(in.l0, in.l1, in.l2, in.l3, in.l4, in.l5, in.l6, in.l7, in.l8, in.l9);
    let grain = in.size.x;
    let worn = in.state.y;
    let soft = in.lit.a;
    let finer = mix(FINER_AMP.x, FINER_AMP.y, soft);
    let drift = vec3<f32>(in.state.z, in.state.z * 0.37 - in.state.x, in.state.z * 0.71);
    let dz = 2.0 * in.size.y / f32(STEPS);
    let start = grain_at(in.clip.xy);

    var light = vec3<f32>(0.0);
    var clear = 1.0;
    for (var i = 0; i < STEPS; i++) {
        let p = vec3<f32>(in.p, in.size.y - (f32(i) + start) * dz);
        let here = within(p);
        // 凹凸を足しても届かない所は飛ばす。
        if here.x < -0.55 || here.y <= 0.002 { continue; }
        var q = p * 1.45 / grain + drift;
        // 煙は流れに巻かれてうねる。
        if soft > 0.0 { q += soft * 1.5 * (vec3<f32>(table(q * 0.55 + 3.1).y, table(q * 0.55 + 7.7).y, 0.5) - 0.5); }
        let broad = swell(q, soft);
        var edge = here.x - 0.50 + 0.75 * broad;
        // 古くなると、 薄い所から破れて千切れる。
        if worn > 0.0 { edge -= worn * mix(1.0, 0.45, soft) * (0.70 + 1.10 * (table(p * 1.9 / grain + drift.zxy * 0.6).y * 2.0 - 1.0)); }
        if edge + finer <= 0.0 { continue; }
        let detail = table(TWIST * q * mix(FINER, 2.6, soft));
        let fine = mix(detail.x, detail.y, soft);
        let lace = edge + finer * (fine - 0.5 * soft) - soft * 0.16 * table(TWIST * q.zxy * 6.5).x;
        var dense = smoothstep(0.0, mix(0.22, 0.85, soft) + 0.5 * worn, lace) * here.y;
        // 雲の底は平ら。
        if in.size.w > 0.5 { dense *= smoothstep(-0.05, 0.22, p.y / grain + 0.22 * (broad - 0.35)); }
        if dense <= 0.0 { continue; }
        let caught = 1.0 - exp(-dense * THICK * mix(1.0, 0.8, soft) * dz / grain);

        // 光の来る側に、 どれだけ煙があるか。
        var blocked = 0.0;
        for (var k = 1; k <= 3; k++) {
            let toward = p + SUN * grain * 0.24 * f32(k * k);
            let there = within(toward);
            blocked += smoothstep(0.0, 0.6, there.x - 0.50 + 0.75 * swell(toward * 1.45 / grain + drift, soft)) * there.y;
        }
        // こぶの谷は暗い。 下へ行くほど空の光が届かない。
        let crease = mix(mix(0.72, 1.0, smoothstep(0.02, 0.50, broad)), mix(0.45, 1.10, smoothstep(0.20, 0.75, 0.6 * broad + 0.4 * fine)), soft);
        let sky = mix(0.35, 1.0, smoothstep(0.0, 0.85, p.y / max(in.size.z, 1e-3)));
        let level = clamp((0.30 * sky + 0.78 * exp(-0.85 * blocked)) * crease * mix(sky, 1.0, 0.35), 0.0, 1.0);
        light += clear * caught * mix(in.shade, in.lit.rgb, level);
        clear *= 1.0 - caught;
        if clear < 0.02 { break; }
    }
    let solid = 1.0 - clear;
    if solid <= 0.002 { discard; }
    return vec4<f32>(light, solid);
}

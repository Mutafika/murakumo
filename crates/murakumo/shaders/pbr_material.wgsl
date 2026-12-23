// Murakumo Gallery — Unified PBR + Procedural Material Shader
// Evaluates procedural effects INLINE in the fragment shader using
// world-space coordinates and mesh normals. NO UV mapping for procedural effects.
// NO prepass textures. Eliminates UV seam artifacts entirely.

// ════════════════════════════════════════════════════
//  Group 0: Camera
// ════════════════════════════════════════════════════

struct CameraUniform {
    view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    position: vec4<f32>,   // xyz = eye position, w = time
    // Sits in seimei's clip_min, unused here. x = coverage, y = 1 when the
    // target encodes to sRGB by itself (the `...Srgb` formats).
    screen: vec4<f32>,
    clip_max: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> camera: CameraUniform;

// ════════════════════════════════════════════════════
//  Group 1: Lights
// ════════════════════════════════════════════════════

struct GpuLight {
    direction_or_position_and_type: vec4<f32>,
    color_and_intensity: vec4<f32>,
    extra: vec4<f32>,
};

struct LightUniform {
    ambient_and_count: vec4<f32>,
    lights: array<GpuLight, 8>,
};

@group(1) @binding(0)
var<uniform> light_data: LightUniform;

// Per-material tunable params (shares group 1 with lights to fit
// inside the default `max_bind_groups: 4` limit).
struct MatParamsUniform {
    values: array<vec4<f32>, 54>,
};

@group(1) @binding(1)
var<uniform> mat_params: MatParamsUniform;

// Params that came with this instance, set by fs_main. They stand in for the
// uniform's values of `own_kind`; -1 = the instance brought none.
var<private> own_kind: i32 = -1;
var<private> own_params: array<vec4<f32>, 2>;

// Radius of the volume being marched, with the mesh's own radius = 1.
var<private> volume_reach: f32 = 1.0;

// How far this instance looks up its noise from the others. Volumes add it to
// their noise, so that two of a kind drawn at the same age don't move in lockstep.
var<private> seed: f32 = 0.0;
const SEED_SPREAD: f32 = 97.0;

// The mesh's own normal, and whether it is ground seen from just above.
// Materials get a made-up normal on such ground (see fs_main).
var<private> mesh_normal: vec3<f32>;
var<private> is_landscape: bool = false;

// Where solid patterns (rock, ice) are sampled: the point on the mesh itself, so
// they stay put when it spins and don't jump where its surface is rough. On a
// unit sphere this is its normal.
var<private> grain: vec3<f32>;
var<private> grain_x: vec3<f32> = vec3<f32>(1.0, 0.0, 0.0);
var<private> grain_y: vec3<f32> = vec3<f32>(0.0, 1.0, 0.0);

/// A direction in `grain` space → world.
fn grain_to_world(v: vec3<f32>) -> vec3<f32> {
    return grain_x * v.x + grain_y * v.y + cross(grain_x, grain_y) * v.z;
}

// Screen position of the pixel being shaded.
var<private> pixel: vec2<f32>;

// Angle one pixel covers. Times the distance = a pixel's size out there.
var<private> pixel_angle: f32;

/// 0..1, spread evenly over neighbouring pixels (interleaved gradient noise).
fn pixel_dither() -> f32 {
    return fract(52.9829189 * fract(dot(pixel, vec2<f32>(0.06711056, 0.00583715))));
}

/// Read the i-th parameter (0..8) for material kind k.
fn mp(k: u32, i: u32) -> f32 {
    var v: vec4<f32>;
    if i32(k) == own_kind { v = own_params[i / 4u]; } else { v = mat_params.values[k * 2u + (i / 4u)]; }
    let lane = i % 4u;
    if (lane == 0u) { return v.x; }
    if (lane == 1u) { return v.y; }
    if (lane == 2u) { return v.z; }
    return v.w;
}

// ════════════════════════════════════════════════════
//  Group 2: Texture (dummy white for Seimei compat)
// ════════════════════════════════════════════════════

@group(2) @binding(0)
var t_diffuse: texture_2d<f32>;
@group(2) @binding(1)
var s_diffuse: sampler;

// ════════════════════════════════════════════════════
//  Group 3: Shadow Map
// ════════════════════════════════════════════════════

@group(3) @binding(0)
var shadow_map: texture_depth_2d;
@group(3) @binding(1)
var shadow_sampler: sampler_comparison;
@group(3) @binding(2)
var<uniform> light_view_proj: mat4x4<f32>;

// ════════════════════════════════════════════════════
//  Constants
// ════════════════════════════════════════════════════

const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;
const SHADOW_MAP_SIZE: f32 = 2048.0;
const SHADOW_BIAS: f32 = 0.05;

// ════════════════════════════════════════════════════
//  PBR Functions (from Seimei's pbr_shadow.wgsl)
// ════════════════════════════════════════════════════

fn distribution_ggx(n_dot_h: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let d = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d);
}

fn geometry_schlick_ggx(n_dot_v: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) / 8.0;
    return n_dot_v / (n_dot_v * (1.0 - k) + k);
}

fn geometry_smith(n_dot_v: f32, n_dot_l: f32, roughness: f32) -> f32 {
    return geometry_schlick_ggx(n_dot_v, roughness) * geometry_schlick_ggx(n_dot_l, roughness);
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (1.0 - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

fn aces_tonemap(color: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((color * (a * color + b)) / (color * (c * color + d) + e), vec3(0.0), vec3(1.0));
}

fn calculate_shadow(world_pos: vec3<f32>) -> f32 {
    let light_pos = light_view_proj * vec4<f32>(world_pos, 1.0);
    let proj_coords = light_pos.xyz / light_pos.w;
    let uv = proj_coords.xy * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5, 0.5);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || proj_coords.z > 1.0) {
        return 1.0;
    }
    let depth = proj_coords.z - SHADOW_BIAS;
    var shadow: f32 = 0.0;
    let texel_size = 1.0 / SHADOW_MAP_SIZE;
    for (var x: i32 = -1; x <= 1; x++) {
        for (var y: i32 = -1; y <= 1; y++) {
            let offset = vec2<f32>(f32(x), f32(y)) * texel_size;
            shadow += textureSampleCompare(shadow_map, shadow_sampler, uv + offset, depth);
        }
    }
    return shadow / 9.0;
}

fn ior_to_f0(ior: f32) -> f32 {
    let r = (ior - 1.0) / (ior + 1.0);
    return r * r;
}

// ════════════════════════════════════════════════════
//  Vertex / Instance Input (matches Seimei's layout)
// ════════════════════════════════════════════════════

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(9) tangent: vec4<f32>,
    @location(10) vertex_color: vec4<f32>,
};

struct InstanceInput {
    @location(3) model_matrix_0: vec4<f32>,
    @location(4) model_matrix_1: vec4<f32>,
    @location(5) model_matrix_2: vec4<f32>,
    @location(6) model_matrix_3: vec4<f32>,
    @location(7) color: vec4<f32>,
    @location(8) material: vec4<f32>,  // [metallic, roughness, kind, emissive]
    // Secondary layer (gallery-only feature, fed via a second instance buffer):
    //   layer2.x = kind of secondary material (-1 = no layer)
    //   layer2.y = alpha mix (0..1)
    //   layer2.z = 1 when `params_lo/hi` replace the uniform for the primary kind
    //   layer2.w = how far the primary kind reaches, in units of the mesh
    // (11 belongs to seimei's InstanceData.model_id since 0.3)
    @location(12) layer2: vec4<f32>,
    @location(13) params_lo: vec4<f32>,
    @location(14) params_hi: vec4<f32>,
    @location(15) seed: f32,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_position: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) material: vec4<f32>,
    @location(5) object_center: vec3<f32>,
    @location(6) layer2: vec4<f32>,
    @location(7) object_radii: vec3<f32>,
    @location(8) @interpolate(flat) params_lo: vec4<f32>,
    @location(9) @interpolate(flat) params_hi: vec4<f32>,
    @location(10) @interpolate(flat) seed: f32,
    @location(11) local_position: vec3<f32>,
    // Where the mesh's own x and y axes point in the world.
    @location(12) @interpolate(flat) axis_x: vec3<f32>,
    @location(13) @interpolate(flat) axis_y: vec3<f32>,
};

// ════════════════════════════════════════════════════
//  Vertex Shader
// ════════════════════════════════════════════════════

@vertex
fn vs_main(vertex: VertexInput, instance: InstanceInput) -> VertexOutput {
    let model_matrix = mat4x4<f32>(
        instance.model_matrix_0,
        instance.model_matrix_1,
        instance.model_matrix_2,
        instance.model_matrix_3,
    );

    var out: VertexOutput;
    // Some volumes fly out past the mesh: widen it so the outline doesn't cut them.
    let world_pos = model_matrix * vec4<f32>(vertex.position * instance.layer2.w, 1.0);
    out.clip_position = camera.view_proj * world_pos;
    out.world_position = world_pos.xyz;

    let normal_matrix = mat3x3<f32>(
        model_matrix[0].xyz,
        model_matrix[1].xyz,
        model_matrix[2].xyz,
    );
    out.world_normal = normalize(normal_matrix * vertex.normal);

    out.local_position = vertex.position;
    out.axis_x = normalize(model_matrix[0].xyz);
    out.axis_y = normalize(model_matrix[1].xyz);
    out.uv = vertex.uv;
    out.color = instance.color * vertex.vertex_color;
    out.material = instance.material;
    out.layer2 = instance.layer2;
    out.params_lo = instance.params_lo;
    out.params_hi = instance.params_hi;
    out.seed = instance.seed;
    // Extract object center from model matrix (translation column)
    out.object_center = vec3<f32>(
        model_matrix[3].x,
        model_matrix[3].y,
        model_matrix[3].z,
    );
    // Scale along each axis. Floored so a fully shrunk object stays finite.
    out.object_radii = max(vec3<f32>(
        length(model_matrix[0].xyz),
        length(model_matrix[1].xyz),
        length(model_matrix[2].xyz),
    ), vec3<f32>(1e-4));
    return out;
}

// ════════════════════════════════════════════════════
//  Noise Functions
// ════════════════════════════════════════════════════

fn mod289_2(x: vec2<f32>) -> vec2<f32> { return x - floor(x / 289.0) * 289.0; }
fn mod289_3(x: vec3<f32>) -> vec3<f32> { return x - floor(x / 289.0) * 289.0; }
fn permute3(x: vec3<f32>) -> vec3<f32> { return mod289_3((x * 34.0 + 1.0) * x); }
fn mod289_4(x: vec4<f32>) -> vec4<f32> { return x - floor(x / 289.0) * 289.0; }
fn permute4(x: vec4<f32>) -> vec4<f32> { return mod289_4((x * 34.0 + 1.0) * x); }
fn taylorInvSqrt4(r: vec4<f32>) -> vec4<f32> { return 1.79284291400159 - 0.85373472095314 * r; }

fn simplex2d(v: vec2<f32>) -> f32 {
    let C = vec4<f32>(0.211324865405187, 0.366025403784439, -0.577350269189626, 0.024390243902439);
    var i = floor(v + dot(v, C.yy));
    let x0 = v - i + dot(i, C.xx);
    var i1: vec2<f32>;
    if x0.x > x0.y { i1 = vec2<f32>(1.0, 0.0); } else { i1 = vec2<f32>(0.0, 1.0); }
    let x1 = x0 - i1 + C.xx;
    let x2 = x0 + C.zz;
    i = mod289_2(i);
    let p = permute3(permute3(i.y + vec3<f32>(0.0, i1.y, 1.0)) + i.x + vec3<f32>(0.0, i1.x, 1.0));
    var m = max(0.5 - vec3<f32>(dot(x0, x0), dot(x1, x1), dot(x2, x2)), vec3<f32>(0.0));
    m = m * m;
    m = m * m;
    let x_arr = vec3<f32>(2.0 * fract(p * C.www) - 1.0);
    let h_arr = abs(x_arr) - 0.5;
    let ox = floor(x_arr + 0.5);
    let a0 = x_arr - ox;
    m *= 1.79284291400159 - 0.85373472095314 * (a0 * a0 + h_arr * h_arr);
    let g0 = a0.x * x0.x + h_arr.x * x0.y;
    let g1 = a0.y * x1.x + h_arr.y * x1.y;
    let g2 = a0.z * x2.x + h_arr.z * x2.y;
    return 130.0 * dot(m, vec3<f32>(g0, g1, g2));
}

fn simplex_fbm(p: vec2<f32>, octaves: i32) -> f32 {
    var val = 0.0; var amp = 0.5; var freq = 1.0; var pos = p;
    for (var i = 0; i < octaves; i++) {
        val += amp * simplex2d(pos * freq);
        freq *= 2.0; amp *= 0.5;
    }
    return val;
}

fn simplex3d(v: vec3<f32>) -> f32 {
    let C = vec2<f32>(1.0 / 6.0, 1.0 / 3.0);
    let D = vec4<f32>(0.0, 0.5, 1.0, 2.0);
    var i = floor(v + dot(v, C.yyy));
    let x0 = v - i + dot(i, C.xxx);
    let g = step(x0.yzx, x0.xyz);
    let l = 1.0 - g;
    let i1 = min(g, l.zxy);
    let i2 = max(g, l.zxy);
    let x1 = x0 - i1 + C.xxx;
    let x2 = x0 - i2 + C.yyy;
    let x3 = x0 - D.yyy;
    i = mod289_3(i);
    let p = permute4(permute4(permute4(
        i.z + vec4<f32>(0.0, i1.z, i2.z, 1.0))
      + i.y + vec4<f32>(0.0, i1.y, i2.y, 1.0))
      + i.x + vec4<f32>(0.0, i1.x, i2.x, 1.0));
    let n_ = 0.142857142857;
    let ns = n_ * D.wyz - D.xzx;
    let j = p - 49.0 * floor(p * ns.z * ns.z);
    let x_ = floor(j * ns.z);
    let y_ = floor(j - 7.0 * x_);
    let xx = x_ * ns.x + ns.yyyy;
    let yy = y_ * ns.x + ns.yyyy;
    let h = 1.0 - abs(xx) - abs(yy);
    let b0 = vec4<f32>(xx.xy, yy.xy);
    let b1 = vec4<f32>(xx.zw, yy.zw);
    let s0 = floor(b0) * 2.0 + 1.0;
    let s1 = floor(b1) * 2.0 + 1.0;
    let sh = -step(h, vec4<f32>(0.0));
    let a0 = b0.xzyw + s0.xzyw * sh.xxyy;
    let a1 = b1.xzyw + s1.xzyw * sh.zzww;
    var p0 = vec3<f32>(a0.xy, h.x);
    var p1 = vec3<f32>(a0.zw, h.y);
    var p2 = vec3<f32>(a1.xy, h.z);
    var p3 = vec3<f32>(a1.zw, h.w);
    let norm = taylorInvSqrt4(vec4<f32>(dot(p0, p0), dot(p1, p1), dot(p2, p2), dot(p3, p3)));
    p0 *= norm.x; p1 *= norm.y; p2 *= norm.z; p3 *= norm.w;
    var mm = max(0.6 - vec4<f32>(dot(x0, x0), dot(x1, x1), dot(x2, x2), dot(x3, x3)), vec4<f32>(0.0));
    mm = mm * mm;
    return 42.0 * dot(mm * mm, vec4<f32>(dot(p0, x0), dot(p1, x1), dot(p2, x2), dot(p3, x3)));
}

fn simplex3d_fbm(p: vec3<f32>, octaves: i32) -> f32 {
    var val = 0.0; var amp = 0.5; var freq = 1.0; var pos = p;
    for (var i = 0; i < octaves; i++) {
        val += amp * simplex3d(pos * freq);
        freq *= 2.0; amp *= 0.5;
    }
    return val;
}

fn hash11(p: f32) -> f32 {
    var pp = fract(p * 0.1031);
    pp = pp * (pp + 33.33);
    pp = pp * (pp + pp);
    return fract(pp);
}

fn hash21(p: vec2<f32>) -> f32 {
    let pp = fract(p * vec2<f32>(0.1031, 0.1030));
    let pp2 = pp + dot(pp, pp.yx + 33.33);
    return fract((pp2.x + pp2.y) * pp2.x);
}

fn hash22(p: vec2<f32>) -> vec2<f32> {
    var p3 = fract(vec3<f32>(p.x, p.y, p.x) * vec3<f32>(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.xx + p3.yz) * p3.zy);
}

fn vnoise(p: vec2<f32>) -> f32 { return simplex2d(p) * 0.5 + 0.5; }
fn fbm4(p: vec2<f32>) -> f32 { return simplex_fbm(p, 4) * 0.5 + 0.5; }
fn fbm5(p: vec2<f32>) -> f32 { return simplex_fbm(p, 5) * 0.5 + 0.5; }
fn fbm_grad4(p: vec2<f32>) -> f32 { return simplex_fbm(p, 4); }

// ════════════════════════════════════════════════════
//  Environment Reflection
// ════════════════════════════════════════════════════

fn env_reflect(dir: vec3<f32>) -> vec3<f32> {
    // The window is bright enough to burn out to white; no need to go further.
    return min(surroundings(dir), vec3<f32>(9.0));
}

// ════════════════════════════════════════════════════
//  PBR Lighting (applied to material output)
// ════════════════════════════════════════════════════

struct MaterialResult {
    albedo: vec3<f32>,
    emission: vec3<f32>,
    metallic: f32,
    roughness: f32,
    alpha: f32,
    normal: vec3<f32>,     // possibly perturbed normal
    is_emissive_only: bool, // if true, skip PBR lighting (fire, neon, etc.)
    // Ray-marched volumes: `emission` is light already weighted by how much of
    // the pixel it covers. Multiplying it by alpha again would darken it.
    is_premultiplied: bool,
};

/// Turn a flat glow into light added to what is behind it, hiding only `hides` of
/// that. As a coat of paint its faint parts would dirty a bright backdrop.
fn as_light(flat_glow: MaterialResult, hides: f32) -> MaterialResult {
    var r = flat_glow;
    r.emission *= r.alpha;
    r.alpha *= hides;
    r.is_premultiplied = true;
    return r;
}

fn target_encodes() -> bool { return camera.screen.y > 0.5; }

/// Linear light → the value to write to the target. Encoding for a target that
/// does it again would wash every colour out.
fn to_target(light: vec3<f32>) -> vec3<f32> {
    let shown = aces_tonemap(light);
    if target_encodes() { return shown; }
    return pow(shown, vec3(1.0 / 2.2));
}

// Light that tonemaps to mid-grey: 0.5 on screen.
const GREY_BACKDROP: f32 = 0.1513;

/// Premultiplied output for a volume. Blending happens on tonemapped values,
/// not on light, so no (rgb, alpha) is right over every backdrop. This pair
/// matches `to_target(light + backdrop * (1 - alpha))` over black and mid-grey.
fn resolve_volume(light: vec3<f32>, alpha: f32) -> vec4<f32> {
    let grey = vec3<f32>(GREY_BACKDROP);
    let over_black = to_target(light);
    let over_grey = to_target(light + grey * (1.0 - alpha));
    let through = dot(over_grey - over_black, vec3(1.0 / 3.0)) / to_target(grey).x;
    return vec4<f32>(over_black, clamp(1.0 - through, 0.0, 1.0));
}

// Where the light on smoke and blood comes from (they don't use the scene's
// lights): behind the viewer's right shoulder, high up.
const SUN_DIR: vec3<f32> = vec3<f32>(0.4494, 0.7990, 0.3995);

/// Light on a puff of smoke or dust at height `y`, with `shade` of the same
/// stuff between it and the sun. It bounces around in there, so it never goes
/// black; the sky reaches the top better than the underside.
fn puff_light(shade: f32, y: f32) -> vec3<f32> {
    let sun = vec3<f32>(0.92, 0.89, 0.84);
    let sky = vec3<f32>(0.16, 0.19, 0.25);
    return sun * mix(0.10, 0.62, exp(-shade)) + sky * (0.75 + 0.35 * y);
}

/// Where a ray enters (x) and leaves (y) a sphere of radius `r` at the origin.
/// x is 0 when the eye is inside; y <= x on a miss.
fn march_span(eye: vec3<f32>, dir: vec3<f32>, r: f32) -> vec2<f32> {
    let b = dot(eye, dir);
    let closest = eye - dir * b;
    let half_sq = r * r - dot(closest, closest);
    if half_sq <= 0.0 { return vec2<f32>(0.0, 0.0); }
    let half_len = sqrt(half_sq);
    return vec2<f32>(max(-b - half_len, 0.0), -b + half_len);
}

struct Approach {
    dist: f32,      // gap between the ray and the segment
    depth: f32,     // where on the ray
    along: f32,     // where on the segment, 0..1
};

/// Where a ray passes closest to the segment a-b. Thin things (bolts, jets) are
/// drawn from this: marching would step right over them.
fn ray_to_segment(eye: vec3<f32>, dir: vec3<f32>, a: vec3<f32>, b: vec3<f32>) -> Approach {
    let ab = b - a;
    let ao = eye - a;
    let slant = dot(dir, ab);
    let toward = dot(dir, ao);
    var r: Approach;
    r.along = clamp((dot(ab, ao) - slant * toward) / max(dot(ab, ab) - slant * slant, 1e-7), 0.0, 1.0);
    r.depth = max(r.along * slant - toward, 0.0);
    r.dist = length(ao + dir * r.depth - ab * r.along);
    return r;
}

/// What a volume returns for a ray that misses it.
fn empty_volume(n: vec3<f32>) -> MaterialResult {
    var r: MaterialResult;
    r.normal = n;
    r.is_emissive_only = true;
    r.is_premultiplied = true;
    return r;
}

/// Hide the backdrop at least in step with how bright the light looks. A
/// transparent window is composited on sRGB-encoded values: rgb ends up encoded
/// and alpha doesn't, so without this, thin light adds up to white over a bright
/// desktop. rgb is untouched, so nothing changes over black.
fn cover_backdrop(color: vec4<f32>, coverage: f32) -> vec4<f32> {
    var brightest = clamp(max(color.r, max(color.g, color.b)), 0.0, 1.0);
    if target_encodes() { brightest = pow(brightest, 1.0 / 2.2); }
    return vec4<f32>(color.rgb, max(color.a, brightest * coverage));
}

/// Light the material and return a **premultiplied** display colour.
fn apply_pbr_lighting(
    mat: MaterialResult,
    world_pos: vec3<f32>,
    eye_pos: vec3<f32>,
) -> vec4<f32> {
    if mat.is_emissive_only {
        if mat.is_premultiplied { return resolve_volume(mat.emission, mat.alpha); }
        return vec4<f32>(to_target(mat.emission) * mat.alpha, mat.alpha);
    }

    let n = mat.normal;
    let v = normalize(eye_pos - world_pos);
    let n_dot_v = max(dot(n, v), 0.001);

    let f0_dielectric = vec3(0.04);
    let f0 = mix(f0_dielectric, mat.albedo, mat.metallic);

    let light_count = i32(light_data.ambient_and_count.a);

    // Ambient
    let f_ambient = fresnel_schlick(n_dot_v, f0);
    let kd_ambient = (1.0 - f_ambient) * (1.0 - mat.metallic);
    let ambient_base = light_data.ambient_and_count.rgb;
    let ambient = ambient_base * (kd_ambient * mat.albedo + f_ambient * 0.1);

    let shadow = calculate_shadow(world_pos);

    var lo = vec3(0.0);

    for (var i = 0; i < light_count; i = i + 1) {
        let light = light_data.lights[i];
        let light_type = light.direction_or_position_and_type.w;
        let light_color = light.color_and_intensity.rgb;
        let intensity = light.color_and_intensity.a;

        var l: vec3<f32>;
        var attenuation: f32 = 1.0;

        if (light_type < 0.5) {
            l = normalize(light.direction_or_position_and_type.xyz);
        } else {
            let light_vec = light.direction_or_position_and_type.xyz - world_pos;
            let dist = length(light_vec);
            l = light_vec / max(dist, 0.001);
            attenuation = 1.0 / (1.0 + 0.0001 * dist * dist);
        }

        let h = normalize(v + l);
        let n_dot_l = max(dot(n, l), 0.0);
        let n_dot_h = max(dot(n, h), 0.0);
        let h_dot_v = max(dot(h, v), 0.0);

        let ndf = distribution_ggx(n_dot_h, mat.roughness);
        let g = geometry_smith(n_dot_v, n_dot_l, mat.roughness);
        let f = fresnel_schlick(h_dot_v, f0);

        let numerator = ndf * g * f;
        let denominator = 4.0 * n_dot_v * n_dot_l + 0.0001;
        let specular = numerator / denominator;

        let kd = (1.0 - f) * (1.0 - mat.metallic);
        let diffuse = kd * mat.albedo / PI;

        let radiance = light_color * intensity * attenuation;

        var shadow_factor: f32 = 1.0;
        if (i == 0 && light_type < 0.5) {
            shadow_factor = shadow;
        }
        lo = lo + (diffuse + specular) * radiance * n_dot_l * shadow_factor;
    }

    let color = ambient + lo + mat.emission;
    return vec4<f32>(to_target(color) * mat.alpha, mat.alpha);
}

// ════════════════════════════════════════════════════
//  Atmospheric fog
// ════════════════════════════════════════════════════

/// `color` is premultiplied by `alpha`, so the fog it fades into is too.
fn apply_fog(color: vec3<f32>, alpha: f32, world_pos: vec3<f32>, eye_pos: vec3<f32>) -> vec3<f32> {
    let dist = length(world_pos - eye_pos);
    let fog_factor = exp(-dist * 0.08);
    let fog_color = vec3<f32>(0.01, 0.012, 0.03);
    return mix(fog_color * alpha, color, fog_factor);
}

// ════════════════════════════════════════════════════════════════════════
//  MATERIAL FUNCTIONS
//  All procedural effects use world_pos and world_normal (NOT UV!)
//  For sphere materials: world_normal IS the sphere direction — continuous
//  For flat/cube materials: use world_pos for procedural coordinates
// ════════════════════════════════════════════════════════════════════════

/// Smooth hue-cycle color (h ∈ 0..1), softer than `hue_sat` and in the same
/// order: h=0 red, 0.33 green, 0.66 blue.
fn hue_color(h: f32) -> vec3<f32> {
    return 0.5 + 0.5 * cos(TAU * (h - vec3<f32>(0.0, 1.0, 2.0) / 3.0));
}

/// Fully-saturated hue (HSV with S=V=1). h=0 red, 0.083 orange, 0.16 yellow,
/// 0.33 green, 0.5 cyan, 0.66 blue, 0.83 magenta.
fn hue_sat(h: f32) -> vec3<f32> {
    let p = fract(h) * 6.0;
    let f = fract(p);
    let i = i32(p);
    if i == 0 { return vec3<f32>(1.0, f, 0.0); }
    if i == 1 { return vec3<f32>(1.0 - f, 1.0, 0.0); }
    if i == 2 { return vec3<f32>(0.0, 1.0, f); }
    if i == 3 { return vec3<f32>(0.0, 1.0 - f, 1.0); }
    if i == 4 { return vec3<f32>(f, 0.0, 1.0); }
    return vec3<f32>(1.0, 0.0, 1.0 - f);
}

// ── 0: Bubble — Thin-film iridescence ──

fn mat_bubble(wp: vec3<f32>, n: vec3<f32>, ep: vec3<f32>, t: f32) -> MaterialResult {
    var r: MaterialResult;
    // Tunable params
    let p_irid       = max(mp(0u, 0u), 0.0);
    let p_thick_s    = max(mp(0u, 1u), 0.05);
    let p_edge_glow  = max(mp(0u, 2u), 0.0);
    let p_speed      = max(mp(0u, 3u), 0.0);
    let p_alpha      = clamp(mp(0u, 4u), 0.0, 1.0);
    let ts = t * p_speed;

    let view_dir = normalize(ep - wp);
    let n_dot_v = max(dot(n, view_dir), 0.0);
    let fresnel = pow(1.0 - n_dot_v, 3.0);

    // ── Flowing thickness field ──
    let p = n;
    let gravity = (1.0 - p.y) * 0.5 + 0.5;
    let theta = atan2(p.z, p.x) + ts * 0.05;
    let phi = acos(clamp(p.y, -1.0, 1.0));

    let thick = (200.0 + gravity * 200.0
        + sin(theta * 2.0 + phi * 3.0 + ts * 0.12) * 60.0
        + sin(theta * 5.0 - phi * 2.0 + ts * 0.08) * 30.0
        + sin(phi * 7.0 + ts * 0.15) * 20.0
        + sin(theta * 3.0 + phi * 5.0 - ts * 0.1) * 15.0) * p_thick_s;

    // ── Thin-film interference (view-dependent) ──
    let cos_refract = sqrt(1.0 - (1.0 - n_dot_v * n_dot_v) / (1.33 * 1.33));
    let opd = 2.0 * 1.33 * thick * cos_refract;

    // Vivid rainbow: wider wavelength spread for saturated colors
    let irid = vec3<f32>(
        0.5 + 0.5 * cos(TAU * opd / 700.0),
        0.5 + 0.5 * cos(TAU * opd / 530.0),
        0.5 + 0.5 * cos(TAU * opd / 400.0),
    );

    // Back-surface interference
    let opd2 = 2.0 * 1.33 * (thick * 1.15 + 80.0) * cos_refract;
    let irid2 = vec3<f32>(
        0.5 + 0.5 * cos(TAU * opd2 / 700.0),
        0.5 + 0.5 * cos(TAU * opd2 / 530.0),
        0.5 + 0.5 * cos(TAU * opd2 / 400.0),
    );

    let blend = mix(irid, irid2, 0.3);

    // ── Saturate the rainbow — push colors away from gray ──
    let lum = dot(blend, vec3<f32>(0.333));
    let saturated = mix(vec3(lum), blend, 1.8); // boost saturation
    let vivid = max(saturated, vec3(0.0));

    // Color visible across surface, stronger at edges
    let colored = vivid * (0.15 + fresnel * 0.7) * p_irid;

    // ── Sharp white rim glint ──
    let rim = pow(1.0 - n_dot_v, 8.0);
    let glint = vec3<f32>(1.0) * rim * 0.6 * p_edge_glow;

    r.albedo = vec3<f32>(0.0);
    r.emission = colored + glint;
    r.metallic = 0.0;
    r.roughness = 0.02;
    // Very transparent — thin film, not solid glass
    r.alpha = (0.06 + fresnel * 0.35) * (p_alpha * 2.0);
    r.normal = n;
    r.is_emissive_only = true;
    return r;
}

// ── 1: Glass ──

fn mat_glass(wp: vec3<f32>, n: vec3<f32>, ep: vec3<f32>, t: f32) -> MaterialResult {
    var r: MaterialResult;
    // Tunable params
    let p_ior       = clamp(mp(1u, 0u), 1.0, 2.4);
    let p_hue       = clamp(mp(1u, 1u), 0.0, 1.0);
    let p_tint      = clamp(mp(1u, 2u), 0.0, 1.0);
    let p_caustic   = max(mp(1u, 3u), 0.0);
    let p_alpha     = clamp(mp(1u, 4u), 0.0, 1.0);

    let view_dir = normalize(ep - wp);
    let n_dot_v = max(dot(n, view_dir), 0.0);
    // Fresnel scales with IOR — higher IOR → stronger reflection
    let f0 = pow((p_ior - 1.0) / (p_ior + 1.0), 2.0);
    let fresnel = f0 + (1.0 - f0) * pow(1.0 - n_dot_v, 4.0);

    let refract_offset = n.xy * 0.15;
    let pattern_coord = n.xy * 5.0 + refract_offset;
    let pattern = sin(pattern_coord.x * 20.0 + t * 0.5) * sin(pattern_coord.y * 15.0 + t * 0.3) * 0.5 + 0.5;
    let caustic = pow(pattern, 3.0) * 0.4 * p_caustic;

    // Uncapped: glass mirrors only a few percent, and the window should still flash
    let env_col = surroundings(reflect(-view_dir, n));
    let tint_col = hue_color(p_hue);
    let base_color = mix(vec3<f32>(0.15, 0.2, 0.3), tint_col * 0.5, p_tint);

    let streak_coord = n.x * 0.5 + n.y * 0.5;
    let streak_pos = fract(t * 0.08) * 3.0 - 1.0;
    let streak = exp(-pow(streak_coord - streak_pos, 2.0) * 400.0) * 0.1;

    let rim = pow(1.0 - n_dot_v, 3.0);

    // What it mirrors adds up at full strength however clear the glass is
    r.albedo = base_color;
    r.emission = env_col * fresnel + base_color * (0.16 + caustic * 0.4) + tint_col * rim * 0.5 + vec3<f32>(streak);
    r.metallic = 0.1;
    r.roughness = 0.05;
    r.alpha = (0.12 + fresnel * 0.4) * (p_alpha * 1.6);
    r.normal = n;
    r.is_emissive_only = true;
    r.is_premultiplied = true;
    return r;
}

// ── 2: Portal ──

fn mat_portal(wp: vec3<f32>, n: vec3<f32>, ep: vec3<f32>, t: f32, uv: vec2<f32>) -> MaterialResult {
    var r: MaterialResult;
    // Tunable params
    let p_swirl  = max(mp(2u, 0u), 0.1);
    let p_hue    = clamp(mp(2u, 1u), 0.0, 1.0);
    let p_bright = max(mp(2u, 2u), 0.0);
    let p_speed  = max(mp(2u, 3u), 0.0);
    let p_core   = max(mp(2u, 4u), 0.0);
    let ts = t * p_speed;

    let uv_cent = uv - 0.5;
    let dist = length(uv_cent) * 2.0;

    let angle = atan2(uv_cent.y, uv_cent.x);
    let ring1 = sin(dist * 15.0 * p_swirl - ts * 3.0 + angle * 2.0) * 0.5 + 0.5;
    let ring2 = sin(dist * 10.0 * p_swirl - ts * 2.5 - angle * 3.0) * 0.5 + 0.5;
    let ring3 = sin(dist * 20.0 * p_swirl - ts * 4.0 + angle * 1.0) * 0.5 + 0.5;
    let combined = ring1 * 0.4 + ring2 * 0.35 + ring3 * 0.25;

    let edge = smoothstep(0.95, 0.6, dist);
    let rim = smoothstep(0.5, 1.0, dist) * smoothstep(1.0, 0.85, dist) * 2.0;
    let core = exp(-dist * 9.0) * p_core;

    let col1 = hue_color(p_hue);
    let col2 = hue_color(fract(p_hue + 0.18));
    let col3 = hue_color(fract(p_hue + 0.42));

    // Dark between the arms: it is a hole, not a disc of light
    var color = mix(col1, col2, ring1) * pow(combined, 2.4) * 1.5 * (0.25 + 0.75 * smoothstep(0.0, 0.7, dist));
    color += col3 * rim * 0.5;
    color += vec3<f32>(0.8, 0.9, 1.0) * core * 0.6;

    let noise_val = vnoise(uv * 5.0 + vec2<f32>(ts * 0.5, ts * 0.3));
    color += col2 * noise_val * 0.08 * edge;
    color *= p_bright;

    let alpha = edge * 0.94;

    r.albedo = vec3(0.0);
    r.emission = color;
    r.metallic = 0.0;
    r.roughness = 0.3;
    r.alpha = clamp(alpha, 0.0, 1.0);
    r.normal = n;
    r.is_emissive_only = true;
    return as_light(r, 1.0);
}

// ── 3: Grid ──

fn mat_grid(wp: vec3<f32>, n: vec3<f32>, ep: vec3<f32>, t: f32, uv: vec2<f32>) -> MaterialResult {
    var r: MaterialResult;
    // Tunable params
    let p_density = max(mp(3u, 0u), 1.0);
    let p_lw      = max(mp(3u, 1u), 0.001);
    let p_glow    = max(mp(3u, 2u), 0.0);
    let p_hue     = clamp(mp(3u, 3u), 0.0, 1.0);
    let p_pulse_s = max(mp(3u, 4u), 0.0);
    let p_fade    = clamp(mp(3u, 5u), 0.0, 1.0);

    let p = uv * p_density;
    let grid_x = abs(fract(p.x) - 0.5);
    let grid_y = abs(fract(p.y) - 0.5);
    let line_x = smoothstep(p_lw, 0.0, grid_x);
    let line_y = smoothstep(p_lw, 0.0, grid_y);
    let grid_val = max(line_x, line_y);

    let sp = uv * p_density * 4.0;
    let sg_x = smoothstep(0.01, 0.0, abs(fract(sp.x) - 0.5));
    let sg_y = smoothstep(0.01, 0.0, abs(fract(sp.y) - 0.5));
    let subgrid = max(sg_x, sg_y) * 0.15;

    let pulse_dist = length(uv - 0.5);
    let pulse = sin(pulse_dist * 20.0 - t * 3.0 * p_pulse_s) * 0.5 + 0.5;
    let pulse_ring = smoothstep(0.05, 0.0, abs(fract(pulse_dist * 3.0 - t * 0.5 * p_pulse_s) - 0.5)) * 0.4;

    let dot_x = smoothstep(p_lw * 4.0, 0.0, grid_x);
    let dot_y = smoothstep(p_lw * 4.0, 0.0, grid_y);
    let dots = dot_x * dot_y * 0.8;

    let bright_col = hue_color(p_hue);
    let base_col = bright_col * 0.25;
    var color = base_col * grid_val + bright_col * (dots + pulse_ring) * (1.0 + p_glow);
    color += base_col * 0.4 * subgrid;
    color *= (0.8 + pulse * 0.2);

    // Fade 0 = a square with soft edges, 1 = fades out to all sides
    let square = smoothstep(0.0, 0.05, uv.x) * smoothstep(1.0, 0.95, uv.x)
               * smoothstep(0.0, 0.05, uv.y) * smoothstep(1.0, 0.95, uv.y);
    let edge = mix(square, smoothstep(0.5, 0.12, pulse_dist), p_fade);
    let lum = max(color.x, max(color.y, color.z));

    r.albedo = vec3(0.0);
    r.emission = color;
    r.metallic = 0.3;
    r.roughness = 0.5;
    r.alpha = clamp(lum * 3.0, 0.0, 1.0) * edge;
    r.normal = n;
    r.is_emissive_only = true;
    return as_light(r, 0.5);
}

// ── 4: Water ──

// Pure sea water, measured (per metre): red is gone within metres, blue goes on.
const WATER_ABSORB: vec3<f32> = vec3<f32>(0.45, 0.064, 0.0145);
const WATER_INDEX: f32 = 1.333;
const WATER_F0: f32 = 0.02;     // reflectance head on, from the index
const WATER_WAVES: i32 = 14;

struct WaterSurface {
    normal: vec3<f32>,
    height: f32,        // -1..1
    slope_var: f32,     // variance of the slopes too fine to draw
};

/// Waves over any surface: each is a plane wave through space, and the surface
/// feels its slope along itself. Long ones outrun short ones, as in deep water.
/// `footprint` = the size of a pixel on the surface.
fn water_surface(p: vec3<f32>, n: vec3<f32>, t: f32, amp: f32, freq: f32, footprint: f32) -> WaterSurface {
    var w: WaterSurface;
    var slope = vec3<f32>(0.0);
    var k = 2.2 * freq;
    var steep = 0.060 * amp;
    var total = 0.0;
    for (var i = 0; i < WATER_WAVES; i++) {
        let f = f32(i);
        // Mostly downwind, fanning out for the shorter waves
        let veer = (hash11(f * 3.17 + 0.7) - 0.5) * mix(1.6, 4.4, f / f32(WATER_WAVES));
        let lift = (hash11(f * 5.31 + 2.3) - 0.5) * 1.3;
        let dir = normalize(vec3<f32>(cos(veer + 0.6), lift, sin(veer + 0.6)));
        let phase = k * dot(dir, p) - sqrt(k * 2.4) * t + hash11(f * 7.7) * TAU;
        let keep = smoothstep(2.0, 5.0, TAU / (k * max(footprint, 1e-5)));
        slope -= dir * steep * keep * sin(phase);
        w.slope_var += steep * steep * 0.5 * (1.0 - keep * keep);
        w.height += cos(phase) / k;
        total += 1.0 / k;
        k *= 1.36;
        steep *= 0.985;
    }
    w.height /= total;
    w.normal = normalize(n - (slope - n * dot(slope, n)));
    // Ripples nobody drew, but the sun's glitter shows them
    w.slope_var += 0.0016 + 0.0010 * amp * amp;
    return w;
}

/// Towards the scene's main light if it is a directional one.
fn main_light_dir() -> vec3<f32> {
    let light = light_data.lights[0].direction_or_position_and_type;
    if light_data.ambient_and_count.a < 0.5 || light.w > 0.5 { return SUN_DIR; }
    return normalize(light.xyz);
}

/// The sky water mirrors: pale at the horizon, deep overhead.
fn water_sky(dir: vec3<f32>) -> vec3<f32> {
    let up = max(dir.y, 0.0);
    let sky = mix(vec3<f32>(0.62, 0.74, 0.86), vec3<f32>(0.10, 0.24, 0.52), pow(up, 0.45));
    return mix(sky, vec3<f32>(0.05, 0.10, 0.14), smoothstep(0.02, -0.35, dir.y));
}

/// The sun off countless facets, spread by the slopes too fine to draw (Beckmann).
fn water_glitter(n: vec3<f32>, v: vec3<f32>, sun_dir: vec3<f32>, slope_var: f32) -> f32 {
    let h = normalize(sun_dir + v);
    let c = max(dot(n, h), 1e-3);
    let tan2 = (1.0 - c * c) / (c * c);
    let spread = exp(-tan2 / slope_var) / (PI * slope_var * c * c * c * c);
    let fres = WATER_F0 + (1.0 - WATER_F0) * pow(1.0 - max(dot(v, h), 0.0), 5.0);
    return fres * spread / (4.0 * max(dot(n, v), 0.15)) * smoothstep(0.0, 0.2, dot(n, sun_dir));
}

fn water_caustics(p: vec2<f32>, t: f32) -> f32 {
    let a1 = 0.4; let c1 = cos(a1); let s1 = sin(a1);
    let p1 = vec2<f32>(p.x * c1 - p.y * s1, p.x * s1 + p.y * c1) * 6.0;
    let g1 = sin(p1.x + t * 1.2) * sin(p1.y + t * 0.8);
    let a2 = 1.2; let c2 = cos(a2); let s2 = sin(a2);
    let p2 = vec2<f32>(p.x * c2 - p.y * s2, p.x * s2 + p.y * c2) * 8.0;
    let g2 = sin(p2.x - t * 0.9) * sin(p2.y + t * 1.1);
    let a3 = 2.4; let c3 = cos(a3); let s3 = sin(a3);
    let p3 = vec2<f32>(p.x * c3 - p.y * s3, p.x * s3 + p.y * c3) * 5.0;
    let g3 = sin(p3.x + t * 0.7) * sin(p3.y - t * 1.3);
    return pow(max((g1 + g2 + g3) / 3.0, 0.0), 2.0);
}

/// `local` / `local_eye` are in the object's own units, `wp` / `ep` in the world.
fn mat_water(wp: vec3<f32>, ep: vec3<f32>, local: vec3<f32>, local_eye: vec3<f32>, t: f32) -> MaterialResult {
    var r: MaterialResult;
    // Tunable params
    let p_wave_amp  = max(mp(4u, 0u), 0.0);
    let p_wave_freq = max(mp(4u, 1u), 0.0);
    let p_speed     = max(mp(4u, 2u), 0.0);
    let p_depth     = max(mp(4u, 3u), 0.0);
    let p_caustic   = max(mp(4u, 4u), 0.0);
    let tt = t * p_speed;

    let n = mesh_normal;
    // Three shapes of water: a sea seen from just above it, a pond (a flat mesh,
    // where the surface runs through the object's centre), and a ball.
    let is_sea = is_landscape;
    let is_pond = !is_sea && dot(n, local) < 0.1;
    let is_ball = !is_sea && !is_pond;
    // Waves on a ball belong to the ball, however large it is drawn.
    let p = select(local, wp, is_sea);
    let away = length(select(local_eye - local, ep - wp, is_sea));

    let view_dir = normalize(ep - wp);
    let footprint = away * pixel_angle / max(dot(n, view_dir), 0.12);
    let waves = water_surface(p, n, tt, p_wave_amp * select(1.0, 0.45, is_pond), p_wave_freq * select(1.0, 2.0, !is_sea), footprint);
    let n_dot_v = max(dot(waves.normal, view_dir), 0.0);
    let fresnel = WATER_F0 + (1.0 - WATER_F0) * pow(1.0 - n_dot_v, 5.0);

    // ── What the surface mirrors ──
    let sun_dir = main_light_dir();
    var mirrored = reflect(-view_dir, waves.normal);
    // Waves hide the ones behind them: a rough surface mirrors the sky higher up
    if !is_ball { mirrored.y = abs(mirrored.y) + sqrt(waves.slope_var) * 0.7; }
    let sun = vec3<f32>(1.0, 0.93, 0.82);
    let glitter = min(water_glitter(waves.normal, view_dir, sun_dir, waves.slope_var) * 2.4, 6.0);

    // ── What comes back out of the water ──
    // Metres the light has travelled: down into it and back up to the eye
    var metres = 7.0;
    var shore = 1.0;
    if is_pond {
        let to_shore = clamp(1.0 - length(local.xz) / 1.4, 0.0, 1.0);
        shore = to_shore * to_shore;
        metres = shore * 14.0;
    } else if is_ball {
        metres = 2.0 + 5.0 * max(dot(n, view_dir), 0.0);
    }
    metres *= p_depth;
    let left = exp(-WATER_ABSORB * metres);
    let daylight = 0.45 + 0.55 * max(dot(n, sun_dir), 0.0);
    // The water's own light: what tiny particles send back, blue-green once the
    // red is gone. Crests are thin, and the sun shines through them.
    let crest = clamp(waves.height * 1.4 + 0.25, 0.0, 1.0);
    let murk = 1.0 - exp(-metres * 0.16);
    var body = vec3<f32>(0.055, 0.125, 0.135) * left * murk * daylight;
    body += vec3<f32>(0.02, 0.20, 0.17) * left * crest * crest * murk * pow(1.0 - abs(dot(n, view_dir)), 1.5) * 0.7;
    let ripples = water_caustics(p.xz * 1.6 + p.y * 0.7 + waves.normal.xz * 0.2, tt * 0.7) * p_caustic;
    if is_pond {
        let bend = waves.normal.xz * 0.05 * shore;
        let bed = eval_rock_unbumped(normalize(vec3<f32>((wp.xz + bend) * 0.3, 0.5)), 3.0);
        body += bed.albedo * left * exp(-metres * 0.12) * (0.8 + 1.8 * ripples * smoothstep(0.0, 0.05, shore));
    } else {
        body *= 1.0 + 0.8 * ripples;
    }
    if is_ball {
        // A ball of water is a lens: it shows what is behind it upside down,
        // sky below and ground above.
        let inside = refract(-view_dir, waves.normal, 1.0 / WATER_INDEX);
        let exit = normalize(local - inside * 2.0 * dot(local, inside));
        var beyond = refract(inside, -exit, WATER_INDEX);
        if dot(beyond, beyond) < 0.5 { beyond = reflect(inside, -exit); }
        let focus = pow(max(dot(beyond, sun_dir), 0.0), 24.0);
        body = body * 0.7 + (water_sky(beyond) * 0.34 + sun * focus * 0.9) * left * (0.85 + 0.6 * ripples);
    }

    r.emission = mix(body, water_sky(mirrored) * 0.75, fresnel) + sun * glitter;
    r.metallic = 0.0;
    r.roughness = 0.02;
    r.alpha = mix(0.92, 1.0, fresnel);
    // A pond thins out to nothing at its edge
    if is_pond { r.alpha = smoothstep(0.0, 0.02, shore) * mix(0.9, 1.0, fresnel); }
    r.normal = waves.normal;
    r.is_emissive_only = true;
    return r;
}

// ── 5: Fire ──

// Speeds are in flame heights per second: gas leaves the base at LIFT_OFF and
// buoyancy keeps accelerating it.
const FIRE_LIFT_OFF: f32 = 0.55;
const FIRE_BUOYANCY: f32 = 2.6;
// No part of the flame gets further than this from the axis.
const FIRE_REACH: f32 = 0.62;
// Light from soot falls off as exp(-SOOT_WIEN * (1/T - 1)); T = 1 is a ~1900 K
// flame seen in red light (Wien: hc / (620 nm * k * 1900 K)).
const SOOT_WIEN: f32 = 12.2;

/// Light from soot at `heat` (1 = ~1900 K). `ember` is its colour at heat 1;
/// cooler soot is dimmer and redder (Wien's law, per channel).
fn soot_glow(ember: vec3<f32>, heat: f32) -> vec3<f32> {
    let inv_t = 1.0 / heat;
    return pow(ember, vec3<f32>(inv_t)) * exp(-SOOT_WIEN * (inv_t - 1.0));
}

struct Flame {
    soot: f32,  // glowing soot, 0..1
    blue: f32,  // soot-free burning at the foot
    heat: f32,  // temperature, 1 = ~1900 K
};

/// The flame at `p` (unit space, y = -1 at the foot).
fn fire_field(p: vec3<f32>, t: f32) -> Flame {
    var f: Flame;
    let h = (p.y + 1.0) * 0.5;
    if h <= 0.0 || h >= 1.0 { return f; }

    // When did the gas now at height h leave the foot? Using that moment as the
    // vertical noise coordinate makes every pattern ride up with the gas, and
    // stretch into tongues as the gas speeds up.
    let speed = sqrt(FIRE_LIFT_OFF * FIRE_LIFT_OFF + 2.0 * FIRE_BUOYANCY * h);
    let born = t - (speed - FIRE_LIFT_OFF) / FIRE_BUOYANCY;

    // The column sways more the higher it gets, and puffs: rings of vortices
    // pinch it as they roll up.
    let sway = vec2<f32>(
        sin(born * 4.3) * 0.6 + sin(born * 7.9 + 1.3) * 0.4,
        sin(born * 5.1 + 2.1) * 0.6 + sin(born * 9.2 + 0.4) * 0.4,
    ) * 0.13 * h;
    let puff = 1.0 + 0.22 * sin(born * 13.0) * smoothstep(0.1, 0.5, h);
    let width = 0.50 * pow(1.0 - h, 0.6) * smoothstep(-0.14, 0.18, h) * puff;
    let q = p.xz - sway;
    let radial = length(q);
    // 1 on the axis, 0 at the edge of a calm flame, negative outside
    let body = 1.0 - radial / max(width, 0.02);
    let ragged = mix(0.4, 2.1, h);
    if body < -1.04 * ragged { return f; } // `lick` never exceeds 1.04

    let n1 = simplex3d(vec3<f32>(q * 3.6, born * 3.4));
    // Smaller eddies are carried around by the bigger one
    let curl = q + vec2<f32>(n1, -n1) * 0.10;
    let n2 = simplex3d(vec3<f32>(curl * 7.5, born * 6.5 + 7.3));
    let n3 = simplex3d(vec3<f32>(curl * 16.0, born * 13.0 + 3.1));
    let lick = n1 * 0.6 + n2 * 0.3 + n3 * 0.14;
    // Fuel runs out on the way up: the axis goes cold too, so tips break off
    let burn = body + lick * ragged - 1.25 * h * h - 2.0 * smoothstep(0.78, 1.0, h);
    if burn <= 0.0 { return f; }

    // Soot glows in thin sheets where fuel meets air, not evenly inside
    let sheet = 1.0 - abs(n2 * 0.7 + n3 * 0.3);
    f.soot = smoothstep(0.0, 0.5, burn) * mix(0.15, 1.0, sheet * sheet) * smoothstep(0.02, 0.24, h);
    f.heat = mix(0.79, 1.08, smoothstep(0.0, 1.0, burn)) - 0.10 * h - 0.11 * (1.0 - sheet);
    f.blue = smoothstep(0.17, 0.03, h) * smoothstep(0.0, 0.2, burn) * smoothstep(0.7, 0.2, burn);
    return f;
}

/// Where a ray is within `r` of the y axis, clipped to `span`.
fn clip_to_column(eye: vec3<f32>, dir: vec3<f32>, r: f32, span: vec2<f32>) -> vec2<f32> {
    let a = dot(dir.xz, dir.xz);
    let c = dot(eye.xz, eye.xz) - r * r;
    if a < 1e-6 { return select(vec2<f32>(0.0), span, c < 0.0); }
    let b = dot(eye.xz, dir.xz);
    let disc = b * b - a * c;
    if disc <= 0.0 { return vec2<f32>(0.0); }
    let s = sqrt(disc);
    return vec2<f32>(max(span.x, (-b - s) / a), min(span.y, (-b + s) / a));
}

fn mat_fire(wp: vec3<f32>, n: vec3<f32>, ep: vec3<f32>, t: f32) -> MaterialResult {
    var r = empty_volume(n);
    let p_height_s   = max(mp(5u, 0u), 0.1);
    let p_density_s  = max(mp(5u, 1u), 0.0);
    let p_speed      = max(mp(5u, 2u), 0.0);
    let p_heat       = max(mp(5u, 3u), 0.0);
    let p_blue_core  = max(mp(5u, 4u), 0.0);
    let p_brightness = max(mp(5u, 5u), 0.0);
    let p_hue        = mp(5u, 6u);
    let p_white_hot  = clamp(mp(5u, 7u), 0.0, 1.0);

    // Colour of the soot at T = 1. The slider picks it as seen on screen, so
    // take it back to light. White Hot lets the other channels catch up as the
    // flame gets hotter.
    let ember = max(pow(hue_sat(p_hue), vec3<f32>(2.2)), vec3<f32>(0.002 + 0.03 * p_white_hot));
    let heat_scale = 0.88 + 0.12 * p_heat;

    let view_dir = normalize(wp - ep);
    // Height stretches the flame, so march in the unstretched space
    let stretch = vec3<f32>(1.0, p_height_s, 1.0);
    let span = clip_to_column(ep, view_dir, FIRE_REACH, march_span(ep, view_dir, 1.0));
    if span.y <= span.x { return r; }

    let burning = t * p_speed + seed;

    // Start each pixel at a different depth: thin tongues would show the steps
    // as stripes otherwise.
    let offset = pixel_dither();
    let steps = 64;
    let step_size = (span.y - span.x) / f32(steps);
    var transmittance = 1.0;
    var light = vec3<f32>(0.0);
    for (var i = 0; i < steps; i++) {
        let p = (ep + view_dir * (span.x + (f32(i) + offset) * step_size)) / stretch;
        let flame = fire_field(p, burning);
        if flame.soot + flame.blue <= 0.001 { continue; }
        let soot = flame.soot * p_density_s;

        let glow = soot_glow(ember, flame.heat * heat_scale);
        let foot = vec3<f32>(0.01, 0.05, 0.20) * flame.blue * p_blue_core;
        light += (glow * soot * 14.0 + foot * 3.0) * step_size * transmittance;
        // A flame hides little of what is behind it
        transmittance *= exp(-soot * 2.6 * step_size);
    }

    r.emission = light * p_brightness;
    r.roughness = 0.8;
    r.alpha = 1.0 - transmittance;
    return r;
}

// ── 6: Smoke ──


// The plume widens as it draws in the air around it.
const SMOKE_FOOT: f32 = 0.13;       // radius at the bottom
const SMOKE_SPREAD: f32 = 0.27;     // radius gained per unit of height
const SMOKE_REACH: f32 = 0.86;      // no smoke further than this from the axis
const SMOKE_RISE: f32 = 1.5;        // how fast the eddies pass by

/// Smoke at `p` (unit space, y = -1 at the foot). `fine` adds the small eddies;
/// the shadow rays do without.
fn smoke_density(p: vec3<f32>, t: f32, detail: f32, fine: bool) -> f32 {
    let y = p.y + 0.96;
    if y <= 0.0 { return 0.0; }
    let width = SMOKE_FOOT + SMOKE_SPREAD * y;

    // Eddies are as big as the plume is wide. Measuring height in plume widths
    // (hence the log) makes them grow, and speed up, on the way.
    let climb = log(width / SMOKE_FOOT) / SMOKE_SPREAD - t * SMOKE_RISE;
    let sway = vec2<f32>(sin(climb * 0.55 + 1.0), sin(climb * 0.43 + 4.0)) * 0.16 * y;
    let q = vec3<f32>((p.xz - sway) / width, climb).xzy;
    let radial = length(q.xz);
    if radial > 1.75 { return 0.0; }

    let n1 = simplex3d(q * 0.75);
    // Small eddies are carried around by the big one
    let curled = q + vec3<f32>(n1, 0.4 * n1, -n1) * 0.45;
    var puffs = n1 * 0.55 + (0.62 - 1.25 * abs(simplex3d(curled * 1.15 * detail + 5.3))) * 0.5;
    if fine {
        puffs += (0.6 - 1.2 * abs(simplex3d(curled * 2.6 * detail + 9.1))) * 0.26;
        puffs += simplex3d(curled * 6.1 * detail + 2.7) * 0.10;
    }

    // It thins out and frays with height, and is gone before the mesh ends.
    let age = clamp(y / 1.9, 0.0, 1.0);
    let body = 0.62 - radial * 0.72 + puffs * mix(0.45, 0.95, age) - 0.25 * age;
    let fade = smoothstep(1.0, 0.72, length(p)) * smoothstep(1.0, 0.55, age);
    return smoothstep(0.0, mix(0.22, 0.6, age), body) * fade * smoothstep(0.0, 0.12, y);
}

fn mat_smoke(wp: vec3<f32>, n: vec3<f32>, ep: vec3<f32>, t: f32) -> MaterialResult {
    var r = empty_volume(n);
    let p_density_s  = max(mp(6u, 0u), 0.0);
    let p_speed      = max(mp(6u, 1u), 0.0);
    let p_brightness = max(mp(6u, 2u), 0.0);
    let p_detail     = max(mp(6u, 3u), 0.1);
    let drift = t * p_speed + seed;

    let view_dir = normalize(wp - ep);
    let span = clip_to_column(ep, view_dir, SMOKE_REACH, march_span(ep, view_dir, 1.0));
    if span.y <= span.x { return r; }

    let light_dir = SUN_DIR;
    let steps = 40;
    let step_size = (span.y - span.x) / f32(steps);
    let offset = pixel_dither();
    var transmittance = 1.0;
    var light = vec3<f32>(0.0);
    for (var i = 0; i < steps; i++) {
        let p = ep + view_dir * (span.x + (f32(i) + offset) * step_size);
        let d = smoke_density(p, drift, p_detail, true) * p_density_s;
        if d <= 0.004 { continue; }

        // What the sun has to get through to reach this puff
        let shade = smoke_density(p + light_dir * 0.09, drift, p_detail, false) * 0.13
                  + smoke_density(p + light_dir * 0.27, drift, p_detail, false) * 0.26;
        let lit = puff_light(shade * p_density_s * 9.0, p.y);
        let through = exp(-d * 11.0 * step_size);
        light += lit * (1.0 - through) * transmittance;
        transmittance *= through;
        if transmittance < 0.02 { break; }
    }

    r.emission = light * 0.55 * p_brightness;
    r.roughness = 0.9;
    r.alpha = 1.0 - transmittance;
    return r;
}

// ── 7: Aurora ──

fn aurora_n1d(p: f32) -> f32 {
    let i = floor(p); let f = fract(p); let u = f * f * (3.0 - 2.0 * f);
    return mix(hash11(i), hash11(i + 1.0), u);
}

fn aurora_band(x: f32, t: f32, freq: f32, phase: f32, speed: f32, amp: f32) -> f32 {
    var wave = sin(x * freq + t * speed + phase) * amp;
    wave += sin(x * freq * 1.7 + t * speed * 0.6 + phase * 2.3) * amp * 0.5;
    wave += sin(x * freq * 0.4 + t * speed * 1.3 + phase * 0.7) * amp * 0.3;
    wave += aurora_n1d(x * 2.0 + t * speed * 0.3) * amp * 0.4;
    return wave;
}

fn mat_aurora(wp: vec3<f32>, n: vec3<f32>, ep: vec3<f32>, t: f32, uv: vec2<f32>) -> MaterialResult {
    var r: MaterialResult;
    // Tunable params
    let p_speed     = max(mp(7u, 0u), 0.0);
    let p_intensity = max(mp(7u, 1u), 0.0);
    let p_hue       = clamp(mp(7u, 2u), 0.0, 1.0);
    let p_bands     = max(mp(7u, 3u), 0.2);
    let tt = t * 0.5 * p_speed;
    let x = uv.x; let y = uv.y;

    // Curtains hanging one behind another: sharp at the bottom, thinning out into
    // long rays towards the top.
    var intensity = 0.0;
    var height = 0.0;
    for (var i = 0; i < 3; i++) {
        let k = f32(i);
        let hem = 0.80 - 0.13 * k + aurora_band(x, tt, 3.0 + 1.4 * k, 2.1 * k, 1.0 - 0.2 * k, 0.09);
        let h = hem - y;
        let ray = 0.35 + 0.65 * pow(vnoise(vec2<f32>(x * (34.0 + 22.0 * k) * p_bands, tt * (0.7 + 0.3 * k) + 5.0 * k)), 1.4);
        let slow = 0.45 + 0.55 * vnoise(vec2<f32>(x * 5.0 - tt * 0.8, tt * 0.5 + 9.0 * k));
        let sheet = smoothstep(-0.02, 0.035, h) * exp(-max(h, 0.0) * (5.6 - k)) * ray * slow * (1.0 - 0.2 * k);
        intensity += sheet;
        height += sheet * h;
    }
    height /= max(intensity, 1e-3);

    // Green where it is low and dense, turning violet high up
    let low = hue_sat(p_hue);
    let high = hue_sat(fract(p_hue + 0.40));
    let aurora_col = (mix(low, high, smoothstep(0.08, 0.42, height)) + vec3<f32>(0.12 * intensity)) * 1.5 * p_intensity;

    let glow = clamp(intensity, 0.0, 1.5);
    let vert_mask = smoothstep(0.0, 0.18, y) * smoothstep(1.0, 0.94, y);
    let h_fade = smoothstep(0.0, 0.18, x) * smoothstep(1.0, 0.82, x);
    // Squared: light looks brighter than it is, so a plain fade still ends in a line
    let seen = vert_mask * vert_mask * h_fade * h_fade;

    r.albedo = vec3(0.0);
    r.emission = aurora_col * glow * seen;
    r.metallic = 0.0;
    r.roughness = 0.4;
    r.alpha = 0.2 * clamp(glow, 0.0, 1.0) * seen;
    r.normal = n;
    r.is_emissive_only = true;
    r.is_premultiplied = true;
    return r;
}

// ── 8: Hologram ──

fn mat_hologram(wp: vec3<f32>, n: vec3<f32>, ep: vec3<f32>, t: f32, uv: vec2<f32>) -> MaterialResult {
    var r: MaterialResult;
    // Tunable params
    let p_lines      = max(mp(8u, 0u), 1.0);
    let p_speed      = max(mp(8u, 1u), 0.0);
    let p_hue        = clamp(mp(8u, 2u), 0.0, 1.0);
    let p_glitch_th  = clamp(mp(8u, 3u), 0.0, 1.0);
    let p_brightness = max(mp(8u, 4u), 0.0);
    let ts = t * p_speed;

    var uuv = uv;
    let glitch_block = floor(uuv.y * 20.0 + ts * 3.0);
    let glitch_rand = hash11(glitch_block + floor(ts * 7.0));
    let glitch_active = step(p_glitch_th, glitch_rand);
    let glitch_offset = (hash11(glitch_block * 3.7 + ts) - 0.5) * 0.15 * 0.5 * glitch_active;
    uuv.x = fract(uuv.x + glitch_offset);

    let scan_y = uuv.y * (p_lines * 0.5) + ts * 3.0;
    let scan_line = sin(scan_y * PI) * 0.5 + 0.5;
    let scan_mask = smoothstep(0.3, 0.7, scan_line);

    let bar_pos = fract(ts * 0.3);
    let bar_dist = abs(uuv.y - bar_pos);
    let bar_wrap = min(bar_dist, 1.0 - bar_dist);
    let scan_bar = smoothstep(0.05, 0.0, bar_wrap) * 0.5;

    let base = hue_color(p_hue);
    var color = base;
    color *= (0.6 + 0.4 * scan_mask);
    color += vec3<f32>(scan_bar) * base;

    let uv_cent = uuv - 0.5;
    let edge_v = pow(length(uv_cent) * 2.0, 2.0) * 0.5;
    color += base * edge_v;

    let flicker = 1.0 - 0.15 * (sin(ts * 5.0) * sin(ts * 13.5) + 1.0) * 0.5;
    let flash = 1.0 + step(0.97, hash11(floor(ts * 4.0))) * 2.0;
    color *= flicker * flash * p_brightness;
    color += vec3<f32>(sin(uuv.y * (p_lines * 5.0) + ts * 10.0) * 0.03) * base;

    if glitch_active > 0.5 {
        let corrupt = hash21(vec2<f32>(uuv.x * 10.0, glitch_block));
        color = mix(color, vec3<f32>(corrupt, 1.0 - corrupt, corrupt * 0.5), 0.3);
    }
    // Thin light in the faces, bright along the edges
    let rim = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    color = color * 0.55 + base * smoothstep(0.035, 0.0, rim) * 3.0 * p_brightness;
    color = clamp(color, vec3<f32>(0.0), vec3<f32>(5.0));
    let alpha = mix(0.30 * (0.35 + 0.65 * scan_mask), 1.0, smoothstep(0.05, 0.0, rim)) * flicker;

    r.albedo = vec3(0.0);
    r.emission = color;
    r.metallic = 0.5;
    r.roughness = 0.2;
    r.alpha = alpha;
    r.normal = n;
    r.is_emissive_only = true;
    return as_light(r, 0.5);
}

// ── 9: Crystal ──

fn voronoi_crystal(p_coord: vec2<f32>, scale: f32, t: f32) -> vec3<f32> {
    let p = p_coord * scale; let ip = floor(p); let fp = fract(p);
    var min_d = 1.0; var sec_d = 1.0; var cell_id = vec2<f32>(0.0);
    for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
        let nb = vec2<f32>(f32(x), f32(y));
        let pt = hash22(ip + nb);
        let anim = nb + 0.5 + 0.3 * sin(t * 0.5 + TAU * pt);
        let diff = anim - fp; let d = length(diff);
        if d < min_d { sec_d = min_d; min_d = d; cell_id = ip + nb; } else if d < sec_d { sec_d = d; }
    } }
    return vec3<f32>(min_d, sec_d - min_d, hash21(cell_id));
}

fn mat_crystal(wp: vec3<f32>, n: vec3<f32>, ep: vec3<f32>, t: f32) -> MaterialResult {
    var r: MaterialResult;
    // Tunable params
    let p_facet  = max(mp(9u, 0u), 0.1);
    let p_sharp  = clamp(mp(9u, 1u), 0.0, 1.0);
    let p_hue    = clamp(mp(9u, 2u), 0.0, 1.0);
    let p_bright = max(mp(9u, 3u), 0.0);
    let p_disp   = max(mp(9u, 4u), 0.0);

    let view_dir = normalize(ep - wp);
    let n_dot_v = max(dot(n, view_dir), 0.0);
    let fresnel = pow(1.0 - n_dot_v, 3.0) * 0.6 + 0.2;

    let crystal_coords = n.xy * p_facet;
    let vor = voronoi_crystal(crystal_coords, 2.0, t);
    let edge_dist = vor.y;
    let cell_rand = vor.z;

    let facet_angle = cell_rand * TAU;
    let perturbed_n = normalize(n + vec3<f32>(cos(facet_angle) * 0.12 * p_sharp, sin(facet_angle) * 0.12 * p_sharp, 0.0));

    let base = hue_color(p_hue);
    var crystal_col = base * (0.85 + 0.3 * cell_rand);
    crystal_col += vec3<f32>(cell_rand * 0.15, -cell_rand * 0.075, cell_rand * 0.045);

    let internal = base * (0.2 + 0.1 * sin(t * 1.5 + cell_rand * TAU)) * (1.0 - fresnel);
    let dispersion = fresnel * vec3<f32>(
        0.3 + 0.3 * sin(n_dot_v * 10.0 + t),
        0.3 + 0.3 * sin(n_dot_v * 10.0 + t + 2.1),
        0.3 + 0.3 * sin(n_dot_v * 10.0 + t + 4.2),
    ) * smoothstep(0.15, 0.0, edge_dist) * 0.6 * p_disp;

    let refl_dir = reflect(-view_dir, perturbed_n);
    // Dimmed: a facet burnt out to white looks like a hole over a white backdrop
    let env = min(env_reflect(refl_dir), vec3<f32>(3.2));

    r.albedo = crystal_col * 0.5;
    r.emission = (internal + dispersion + env * fresnel * 0.5) * p_bright;
    r.metallic = 0.2;
    r.roughness = 0.1;
    r.alpha = 0.9 * (0.8 + 0.2 * n_dot_v);
    r.normal = perturbed_n;
    r.is_emissive_only = false;
    return r;
}

// ── 10: Metal ──

fn mat_metal(wp: vec3<f32>, n: vec3<f32>, ep: vec3<f32>, t: f32) -> MaterialResult {
    var r: MaterialResult;
    // Tunable params
    let p_smooth  = clamp(mp(10u, 0u), 0.0, 1.0);
    let p_hue     = clamp(mp(10u, 1u), 0.0, 1.0);
    let p_sat     = max(mp(10u, 2u), 0.0);
    let p_scratch = max(mp(10u, 3u), 0.0);

    let view_dir = normalize(ep - wp);
    let n_dot_v = max(dot(n, view_dir), 0.001);

    let tinted = hue_color(p_hue);
    let neutral = vec3<f32>(0.8, 0.75, 0.65);
    let base_col = mix(neutral, tinted, p_sat);

    let angle_val = 0.8;
    let scratch_coord = vec2<f32>(
        dot(n.xy * 2.0, vec2<f32>(cos(angle_val), sin(angle_val))),
        dot(n.xy * 2.0, vec2<f32>(-sin(angle_val), cos(angle_val)))
    );
    let scratch = vnoise(vec2<f32>(scratch_coord.x * 2.0, scratch_coord.y * 40.0)) * 0.08 * p_scratch;

    let refl_dir = reflect(-view_dir, n);
    let env = env_reflect(refl_dir);

    r.albedo = base_col + vec3<f32>(scratch);
    r.emission = env * base_col * 0.5;
    r.metallic = 1.0;
    // Smoothness 1.0 → roughness 0.05; smoothness 0 → roughness 0.6
    r.roughness = mix(0.6, 0.05, p_smooth);
    r.alpha = 1.0;
    r.normal = n;
    r.is_emissive_only = false;
    return r;
}

// ── 11: Neon ──

fn mat_neon(wp: vec3<f32>, n: vec3<f32>, ep: vec3<f32>, t: f32, uv: vec2<f32>) -> MaterialResult {
    var r: MaterialResult;
    // Tunable params
    let p_glow   = max(mp(11u, 0u), 0.0);
    let p_hue    = clamp(mp(11u, 1u), 0.0, 1.0);
    let p_pulse  = max(mp(11u, 2u), 0.0);
    let p_bright = max(mp(11u, 3u), 0.0);

    let uv_cent = uv - 0.5;
    let dist_c = length(uv_cent) * 2.0;

    let pulse_base = sin(t * 3.0 * p_pulse) * 0.5 + 0.5;
    let pulse = 0.7 + 0.3 * pow(pulse_base, 2.0);
    let pulse2 = 1.0 + 0.1 * sin(t * 8.1 * p_pulse + 1.3);
    let total_pulse = pulse * pulse2;

    let ring_r = 0.6;
    let ring_d = abs(dist_c - ring_r);
    let core = smoothstep(0.02, 0.0, ring_d) * 4.0 * total_pulse;
    let glow1 = exp(-ring_d * ring_d / 0.01) * total_pulse * p_glow;
    let glow2 = exp(-ring_d * ring_d / 0.04) * 0.4 * total_pulse * p_glow;
    let glow3 = exp(-ring_d * ring_d / 0.16) * 0.15 * total_pulse * p_glow;
    let total_glow = glow1 + glow2 + glow3;

    let line_d = abs(uv_cent.x);
    let line_core = smoothstep(0.01, 0.0, line_d) * smoothstep(0.4, 0.2, abs(uv_cent.y));
    let line_glow = exp(-line_d * line_d / 0.006) * smoothstep(0.5, 0.1, abs(uv_cent.y)) * 0.3;
    let line_total = (line_core * 1.5 + line_glow) * total_pulse;

    let glow_col = hue_color(p_hue);
    let core_color = mix(glow_col, vec3<f32>(1.0), min(core / 3.0, 1.0));
    var color = core_color * core + glow_col * total_glow + glow_col * line_total;
    color += vec3<f32>(glow_col.r * 1.1, glow_col.g * 0.9, glow_col.b * 1.2) * glow3 * 0.3 * total_pulse;

    let flicker = hash11(floor(t * 30.0)) * 0.05 + 0.975;
    // Gone before the corners, or the glow shows the square it is drawn on
    color *= flicker * p_bright * smoothstep(1.0, 0.68, dist_c);

    let lum = dot(color, vec3<f32>(0.2126, 0.7152, 0.0722));

    r.albedo = vec3(0.0);
    r.emission = color;
    r.metallic = 0.0;
    r.roughness = 0.1;
    r.alpha = clamp(lum, 0.0, 1.0);
    r.normal = n;
    r.is_emissive_only = true;
    return as_light(r, 0.25);
}

// ── 12: Shield ──

struct HexCell {
    edge: f32,          // 0 at the middle of the cell, 1 on its border
    id: f32,            // 0..1, one value per cell
};

/// Tile the sphere with hexagons (plus 12 pentagons, as on a football), each
/// icosahedron edge being `divisions` cells long.
fn hex_on_sphere(n: vec3<f32>, divisions: f32) -> HexCell {
    // The icosahedron's 12 corners are (0, ±A, ±B) and its rotations. The three
    // closest to n span the face it is on.
    let corner = vec2<f32>(0.5257311, 0.8506508);
    var near = array<vec3<f32>, 3>();
    var closeness = vec3<f32>(-2.0);
    for (var i = 0u; i < 12u; i++) {
        let signs = vec2<f32>(select(-1.0, 1.0, (i & 1u) == 0u), select(-1.0, 1.0, (i & 2u) == 0u));
        let ab = corner * signs;
        var c = vec3<f32>(0.0, ab.x, ab.y);
        if i >= 8u { c = c.yzx; } else if i >= 4u { c = c.zxy; }
        let d = dot(n, c);
        if d > closeness.x {
            closeness = vec3<f32>(d, closeness.xy);
            near[2] = near[1]; near[1] = near[0]; near[0] = c;
        } else if d > closeness.y {
            closeness = vec3<f32>(closeness.x, d, closeness.y);
            near[2] = near[1]; near[1] = c;
        } else if d > closeness.z {
            closeness.z = d;
            near[2] = c;
        }
    }

    // Position on the face as weights of its corners, counted in cells: these
    // are cube coordinates of a hex grid (they add up to `divisions`).
    let w = vec3<f32>(
        dot(n, cross(near[1], near[2])),
        dot(n, cross(near[2], near[0])),
        dot(n, cross(near[0], near[1])),
    );
    let p = w / (w.x + w.y + w.z) * divisions;
    var cell = round(p);
    let off = abs(p - cell);
    if off.x > off.y && off.x > off.z { cell.x = divisions - cell.y - cell.z; }
    else if off.y > off.z { cell.y = divisions - cell.x - cell.z; }
    else { cell.z = divisions - cell.x - cell.y; }

    let d = p - cell;
    var hex: HexCell;
    hex.edge = max(abs(d.x - d.y), max(abs(d.y - d.z), abs(d.z - d.x)));
    // Hash the middle of the cell in space: a cell lying across two faces gets
    // the same id from both.
    let middle = (near[0] * cell.x + near[1] * cell.y + near[2] * cell.z) / divisions;
    hex.id = fract(sin(dot(middle, vec3<f32>(12.99, 78.23, 37.72))) * 43.76);
    return hex;
}

fn mat_shield(wp: vec3<f32>, n: vec3<f32>, ep: vec3<f32>, t: f32) -> MaterialResult {
    var r: MaterialResult;
    // Tunable params
    let p_density = max(mp(12u, 0u), 1.0);
    let p_hue     = clamp(mp(12u, 1u), 0.0, 1.0);
    let p_glow    = max(mp(12u, 2u), 0.0);
    let p_speed   = max(mp(12u, 3u), 0.0);
    let p_ripple  = max(mp(12u, 4u), 0.0);
    let ts = t * p_speed;

    let view_dir = normalize(ep - wp);
    let n_dot_v = max(dot(n, view_dir), 0.0);

    let hex = hex_on_sphere(n, round(p_density * 0.5));
    let edge_glow = smoothstep(0.84, 0.98, hex.edge) + 0.25 * pow(hex.edge, 6.0);
    let pulse = sin(ts * 2.0 + n.y * 6.0) * 0.5 + 0.5;
    let pulse_glow = edge_glow * (0.3 + 0.7 * pulse) * p_glow;

    let fresnel = pow(1.0 - n_dot_v, 3.0);
    let cell_flicker = smoothstep(0.7, 1.0, sin(ts * 3.0 + hex.id * TAU) * 0.5 + 0.5) * 0.3;

    let hit_phase = fract(ts * 0.3);
    let hit_n = vec2<f32>(sin(ts * 0.7) * 0.3, cos(ts * 0.5) * 0.3);
    let hit_dist = length(n.xy - hit_n);
    let ripple_r = hit_phase * 0.8;
    let ripple = (1.0 - smoothstep(0.0, 0.1, abs(hit_dist - ripple_r))) * (1.0 - hit_phase) * 1.5 * p_ripple;

    let base_col = hue_color(p_hue);
    let energy = pulse_glow + fresnel * 1.5 + ripple + cell_flicker;

    r.albedo = vec3(0.0);
    r.emission = base_col * energy;
    r.metallic = 0.3;
    r.roughness = 0.2;
    r.alpha = clamp((edge_glow * 0.4 + fresnel * 0.5 + ripple * 0.6 + cell_flicker) * 0.8, 0.0, 1.0);
    r.normal = n;
    r.is_emissive_only = true;
    return as_light(r, 0.5);
}

// ── 13: Dissolve ──

/// Which part burns first (0..1): ragged, with a fine fringe.
fn burn_order(p: vec2<f32>) -> f32 {
    return vnoise(p) * 0.52 + vnoise(p * 2.3 + 3.1) * 0.27 + vnoise(p * 5.3 + 7.7) * 0.14 + vnoise(p * 12.1 + 1.9) * 0.07;
}

fn mat_dissolve(wp: vec3<f32>, n: vec3<f32>, ep: vec3<f32>, t: f32, uv: vec2<f32>) -> MaterialResult {
    var r: MaterialResult;
    // Tunable params
    let p_thresh   = clamp(mp(13u, 0u), 0.0, 1.0);
    let p_edge_w   = max(mp(13u, 1u), 0.005);
    let p_hue      = clamp(mp(13u, 2u), 0.0, 1.0);
    let p_edge_glow= max(mp(13u, 3u), 0.0);
    let p_auto     = clamp(mp(13u, 4u), 0.0, 1.0);

    // Auto-animated threshold (legacy behavior) blended with manual threshold
    let auto_progress = (sin(t * 0.5) * 0.5 + 0.5) * 0.85 + 0.05;
    let progress = mix(p_thresh, auto_progress, p_auto);
    // Starts at the lower left and eats its way across
    let across = dot(uv - 0.5, vec2<f32>(0.75, -0.66)) * 0.72 + 0.5;
    let left = burn_order(uv * 3.2) * 0.38 + across * 0.62 - progress;
    if left < 0.0 {
        r.normal = n;
        r.is_emissive_only = true;
        return r;
    }

    // From the edge inwards: a glowing line, charcoal, scorched brown, untouched
    let flicker = 0.75 + 0.5 * vnoise(vec2<f32>(uv.x * 14.0 + t * 3.0, uv.y * 14.0 - t * 5.0));
    let line = exp(-left / (p_edge_w * 0.13)) * flicker;
    let coal = smoothstep(p_edge_w * 0.95, p_edge_w * 0.30, left);
    let scorch = smoothstep(p_edge_w * 2.4, p_edge_w * 0.5, left);
    let spark = smoothstep(0.80, 0.95, vnoise(uv * 60.0 + vec2<f32>(t * 1.5, -t * 2.0))) * coal;

    // Deep at the edge of the glow, brighter towards the line itself
    let heat = clamp(line, 0.0, 1.0);
    let fire = pow(hue_sat(p_hue), vec3<f32>(3.4 - 1.6 * heat));
    let paper = vec3<f32>(0.95, 0.94, 0.91) + (vnoise(uv * 90.0) - 0.5) * 0.05;
    r.albedo = mix(mix(paper, vec3<f32>(0.26, 0.13, 0.05), scorch * 0.9), vec3<f32>(0.012, 0.010, 0.009), coal);
    r.emission = (mix(fire, vec3<f32>(1.0, 0.80, 0.45), smoothstep(0.75, 1.2, line)) * line * 1.1 + fire * spark * 0.35) * p_edge_glow;
    r.metallic = 0.0;
    r.roughness = 0.8;
    r.alpha = 1.0;
    r.normal = n;
    r.is_emissive_only = false;
    return r;
}

// ── 15: Lightning ──


const BOLT_LINKS: i32 = 16;
const TWIG_LINKS: i32 = 5;
const TWIGS_PER_BOLT: i32 = 3;

fn hash_pair(p: f32) -> vec2<f32> {
    return vec2<f32>(hash11(p), hash11(p + 51.7)) - 0.5;
}

/// How far joint `i` of a bolt is off its axis: big bends first, then smaller
/// ones on top, as if each half had been bent again.
fn bolt_bend(i: f32, id: f32) -> vec2<f32> {
    var bend = hash_pair(id + i * 1.37) * 0.07;
    var span = 2.0;
    var reach = 0.13;
    for (var level = 0; level < 3; level++) {
        let at = i / span;
        let key = id + 7.9 * f32(level + 1);
        bend += mix(hash_pair(key + floor(at) * 3.11), hash_pair(key + (floor(at) + 1.0) * 3.11), fract(at)) * reach;
        span *= 2.0;
        reach *= 1.75;
    }
    return bend;
}

/// Light from a channel the ray passes at `x` channel radii.
fn bolt_light(x: f32, glow: f32) -> vec2<f32> {
    // x = the white-hot channel, y = the air lit up around it
    return vec2<f32>(exp(-x * x), glow * (0.9 * exp(-x * x * 0.06) + 0.35 / (1.0 + 0.05 * x * x)));
}

fn mat_lightning(wp: vec3<f32>, n: vec3<f32>, ep: vec3<f32>, t: f32) -> MaterialResult {
    var r = empty_volume(n);
    let p_thick      = max(mp(14u, 0u), 0.001);
    let p_glow       = max(mp(14u, 1u), 0.0);
    let p_arc_count  = clamp(mp(14u, 2u), 1.0, 6.0);
    let p_branch     = mp(14u, 3u);
    let p_y_range    = clamp(mp(14u, 4u), 0.3, 1.0);
    let p_speed      = max(mp(14u, 5u), 0.05);
    let p_hue        = clamp(mp(14u, 6u), 0.0, 1.0);
    let p_brightness = max(mp(14u, 7u), 0.0);

    let view_dir = normalize(wp - ep);
    let span = march_span(ep, view_dir, 1.0);
    if span.y <= span.x { return r; }
    let eye = ep + view_dir * span.x;

    // Several strikes a second, each down a channel of its own that dims until
    // the next one.
    let clock = t * p_speed * 4.0;
    let strike = floor(clock) % 512.0;
    let spent = fract(clock);
    let flash = mix(1.0, 0.45, spent) * (0.85 + 0.15 * sin(spent * 40.0));

    let channel = p_thick * 0.38;
    var light = vec2<f32>(0.0);
    for (var a = 0; a < i32(p_arc_count + 0.5); a++) {
        let id = hash11(f32(a) * 17.31 + strike * 0.713 + seed) * 200.0 + 1.0;
        let axis = hash_pair(id + 0.3) * 0.55;
        // Joints that grow a twig
        var fork: array<i32, TWIGS_PER_BOLT>;
        var fork_at: array<vec3<f32>, TWIGS_PER_BOLT>;
        for (var b = 0; b < TWIGS_PER_BOLT; b++) {
            let site = b * 4 + 2 + i32(hash11(id + f32(b) * 5.3) * 3.0);
            fork[b] = select(-1, site, hash11(id + f32(b) * 9.7 + 2.0) < p_branch * 1.6);
        }

        var nearest = 1e6;
        var from_joint = vec3<f32>(0.0);
        for (var i = 0; i <= BOLT_LINKS; i++) {
            let f = f32(i);
            let xz = axis + bolt_bend(f, id);
            let joint = vec3<f32>(xz.x, p_y_range * (1.0 - 2.0 * f / f32(BOLT_LINKS)), xz.y);
            if i > 0 { nearest = min(nearest, ray_to_segment(eye, view_dir, from_joint, joint).dist); }
            for (var b = 0; b < TWIGS_PER_BOLT; b++) { if fork[b] == i { fork_at[b] = joint; } }
            from_joint = joint;
        }
        light += bolt_light(nearest / channel, p_glow);

        // Twigs lean away and down, thinner and dimmer to the tip
        for (var b = 0; b < TWIGS_PER_BOLT; b++) {
            if fork[b] < 0 { continue; }
            let key = id + 31.0 + f32(b) * 13.0;
            let heading = hash11(key) * TAU;
            let lean = mix(0.5, 1.1, hash11(key + 1.0));
            let step = vec3<f32>(cos(heading) * lean, -1.0, sin(heading) * lean) * 0.085;
            var closest = vec2<f32>(1e6, 0.0); // channel radii, dimming
            var tail = fork_at[b];
            for (var i = 0; i < TWIG_LINKS; i++) {
                let kink = hash_pair(key + 3.0 + f32(i) * 2.3) * 0.11;
                let tip = tail + step + vec3<f32>(kink.x, 0.0, kink.y);
                let near = ray_to_segment(eye, view_dir, tail, tip);
                let left = 1.0 - (f32(i) + near.along) / f32(TWIG_LINKS);
                let x = near.dist / (channel * mix(0.3, 0.7, left));
                if x < closest.x { closest = vec2<f32>(x, left); }
                tail = tip;
            }
            light += bolt_light(closest.x, p_glow * 0.5) * closest.y * 0.7;
        }
    }
    // The glow has no edge of its own: let it die out before the mesh does.
    light *= smoothstep(0.0, 0.9, span.y - span.x) * flash;

    // Hue: 0 = warm violet, 0.5 = blue, 1 = teal cyan
    let violet = vec3<f32>(0.7, 0.3, 1.0);
    let blue = vec3<f32>(0.25, 0.45, 1.0);
    let teal = vec3<f32>(0.3, 1.0, 0.95);
    let air = select(mix(blue, teal, p_hue * 2.0 - 1.0), mix(violet, blue, p_hue * 2.0), p_hue < 0.5);
    let hot = mix(air, vec3<f32>(1.0), 0.75);

    r.emission = (hot * light.x * 3.2 + air * light.y * 0.9) * p_brightness;
    r.roughness = 0.3;
    // Light barely blocks what is behind it, but white on white has to show
    r.alpha = 1.0 - exp(-light.x * 1.6 - light.y * 0.5);
    return r;
}

// ── Shared: 3D Voronoi ──

fn voronoi3d(p: vec3<f32>) -> vec2<f32> {
    let cell = floor(p);
    let frac = fract(p);
    var min_d = 1.0;
    var second_d = 1.0;
    for (var dz = -1; dz <= 1; dz++) {
        for (var dy = -1; dy <= 1; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
                let neighbor = vec3<f32>(f32(dx), f32(dy), f32(dz));
                let nc = cell + neighbor;
                let point = neighbor + vec3<f32>(
                    fract(sin(dot(nc, vec3(127.1, 311.7, 74.7))) * 43758.5453),
                    fract(sin(dot(nc, vec3(269.5, 183.3, 246.1))) * 43758.5453),
                    fract(sin(dot(nc, vec3(113.5, 271.9, 124.6))) * 43758.5453)
                );
                let dd = length(frac - point);
                if dd < min_d { second_d = min_d; min_d = dd; }
                else if dd < second_d { second_d = dd; }
            }
        }
    }
    return vec2(min_d, second_d);
}

// ── 21: Rock ──
// Shared rock surface function — reused by Lava
struct RockSurface {
    albedo: vec3<f32>,
    normal: vec3<f32>,
    roughness: f32,
};

fn rock_height_sample(n: vec3<f32>, scale: f32) -> f32 {
    let p = n * scale;
    let warp = vec3<f32>(
        simplex3d(p * 0.7 + vec3(0.0, 3.2, 7.1)),
        simplex3d(p * 0.7 + vec3(5.4, 0.0, 2.3)),
        simplex3d(p * 0.7 + vec3(1.8, 6.7, 0.0)),
    );
    let w = p + warp * 0.6;
    let h1 = simplex3d(w * 0.8) * 0.5 + 0.5;
    let h2 = simplex3d(w * 2.0 + vec3(3.1, 7.4, 1.8)) * 0.5 + 0.5;
    let h3 = simplex3d(w * 4.5 + vec3(8.2, 1.6, 5.3)) * 0.5 + 0.5;
    return h1 * 0.35 + h2 * 0.25 + h3 * 0.2;
}

/// Central-difference gradients: xyz of the height field, plus a finer bump.
/// Keep this a loop. Written out as 12 separate calls it renders the same
/// pixels but costs about 6x more GPU time (Apple M2 Max).
fn rock_bump(n: vec3<f32>, scale: f32) -> vec3<f32> {
    let eps = 0.01;
    var grad = vec3<f32>(0.0);
    var fine = vec3<f32>(0.0);
    for (var i = 0; i < 6; i++) {
        var dir = vec3<f32>(0.0);
        dir[i / 2] = select(-1.0, 1.0, i % 2 == 0);
        let q = n + dir * eps;
        grad += dir * rock_height_sample(q, scale);
        fine += dir * simplex3d(q * scale * 12.0);
    }
    return grad * 1.8 + fine * 0.25;
}

/// Colour + roughness only (`normal` is left as `n`). Enough for surfaces
/// seen through something else, e.g. the bed under Water.
fn eval_rock_unbumped(n: vec3<f32>, scale: f32) -> RockSurface {
    var rs: RockSurface;
    let p = n * scale;

    // ── Domain warping for organic, non-repeating look ──
    let warp1 = vec3<f32>(
        simplex3d(p * 0.7 + vec3(0.0, 3.2, 7.1)),
        simplex3d(p * 0.7 + vec3(5.4, 0.0, 2.3)),
        simplex3d(p * 0.7 + vec3(1.8, 6.7, 0.0)),
    );
    let warped = p + warp1 * 0.6;

    // ── Height field: FBM for terrain-like bumps ──
    let h1 = simplex3d(warped * 0.8) * 0.5 + 0.5;                     // large mounds
    let h2 = simplex3d(warped * 2.0 + vec3(3.1, 7.4, 1.8)) * 0.5 + 0.5; // medium ridges
    let h3 = simplex3d(warped * 4.5 + vec3(8.2, 1.6, 5.3)) * 0.5 + 0.5; // small bumps
    let h4 = simplex3d(warped * 10.0 + vec3(2.7, 5.9, 3.4)) * 0.5 + 0.5; // fine grain
    let h5 = simplex3d(warped * 20.0 + vec3(6.1, 3.3, 9.7)) * 0.5 + 0.5; // micro detail
    let height = h1 * 0.35 + h2 * 0.25 + h3 * 0.2 + h4 * 0.12 + h5 * 0.08;

    // ── Crevices: sharp dips where height is low ──
    let crevice = smoothstep(0.35, 0.25, height);

    // ── Color: mineral layers, not uniform gray ──
    let dark_rock = vec3<f32>(0.04, 0.035, 0.03);
    let mid_rock = vec3<f32>(0.12, 0.10, 0.08);
    let light_rock = vec3<f32>(0.20, 0.17, 0.14);
    let warm_tint = vec3<f32>(0.14, 0.09, 0.05);  // iron oxide

    // Layer blending based on warped noise
    let layer = simplex3d(warped * 1.2 + vec3(4.4, 2.2, 8.8)) * 0.5 + 0.5;
    var color = mix(mid_rock, light_rock, height);
    color = mix(color, warm_tint, layer * 0.3);          // warm patches
    color = mix(color, dark_rock, crevice * 0.9);         // dark crevices
    color *= 0.6 + height * 0.5;                          // crude AO: low areas darken

    // Exposed faces are lighter
    let exposure = simplex3d(warped * 3.0 + vec3(1.1, 5.5, 2.2)) * 0.5 + 0.5;
    color = mix(color, light_rock * 1.1, exposure * 0.2 * height);

    rs.albedo = color;

    // ── Roughness: mostly rough, polished only where worn ──
    rs.roughness = 0.8 + h4 * 0.15 - height * 0.1;

    rs.normal = n;
    return rs;
}

/// Rock at `grain`, on a surface facing `n`.
fn eval_rock(n: vec3<f32>, scale: f32) -> RockSurface {
    var rs = eval_rock_unbumped(grain, scale);
    rs.normal = normalize(n + grain_to_world(rock_bump(grain, scale)));
    return rs;
}

/// Shared by Rock (21) and Field (22); `k` picks whose params to read.
fn mat_rock(k: u32, wp: vec3<f32>, n: vec3<f32>, ep: vec3<f32>, t: f32) -> MaterialResult {
    var r: MaterialResult;
    // Tunable params
    let p_bumps  = max(mp(k, 0u), 0.0);
    let p_hue    = clamp(mp(k, 1u), 0.0, 1.0);
    let p_sat    = max(mp(k, 2u), 0.0);
    let p_detail = max(mp(k, 3u), 0.1);

    let rock = eval_rock(n, 3.0 * p_detail);
    let tint = hue_color(p_hue);

    r.albedo = mix(rock.albedo, rock.albedo * tint * 2.0, p_sat * 0.5);
    // Open sky, coming from everywhere above and skimming off the edges: keeps
    // the shape readable on the dark side and over a dark background.
    let sky = vec3<f32>(0.16, 0.19, 0.25);
    let edge = pow(1.0 - max(dot(n, normalize(ep - wp)), 0.0), 3.0);
    r.emission = sky * (r.albedo * (0.7 + 0.5 * n.y) + 0.16 * edge);
    r.metallic = 0.0;
    r.roughness = rock.roughness;
    r.alpha = 1.0;
    // Blend bump strength: lerp between flat normal and rock normal
    r.normal = normalize(mix(n, rock.normal, p_bumps));
    r.is_emissive_only = false;
    return r;
}

// ── 15: Lava (Rock + molten glow) ──

fn mat_lava(wp: vec3<f32>, n: vec3<f32>, ep: vec3<f32>, t: f32) -> MaterialResult {
    var r: MaterialResult;
    // Tunable params
    let p_flow  = max(mp(15u, 0u), 0.0);
    let p_heat  = max(mp(15u, 1u), 0.0);
    let p_crack = max(mp(15u, 2u), 0.1);
    let p_glow  = max(mp(15u, 3u), 0.0);

    let rock = eval_rock(n, 3.0);

    let tt = t * 0.12 * p_flow;
    let flow_warp = vec3<f32>(
        simplex3d(grain * 1.5 + vec3(tt, 0.0, 3.7)) * 0.25,
        simplex3d(grain * 1.5 + vec3(0.0, tt * 0.8, 7.1)) * 0.25,
        simplex3d(grain * 1.5 + vec3(5.2, tt * 0.6, 0.0)) * 0.25
    );
    let p = grain * 2.5 * p_crack + flow_warp;

    let v1 = voronoi3d(p);
    let v2 = voronoi3d(p * 2.0 + vec3(5.0));

    let edge1 = v1.y - v1.x;
    let edge2 = v2.y - v2.x;
    let crack = smoothstep(0.14, 0.02, edge1) * 0.7 + smoothstep(0.12, 0.02, edge2) * 0.3;

    let pulse = sin(grain.x * 3.0 + grain.y * 5.0 + t * 0.4) * 0.25 + 0.75;
    let heat = crack * pulse * p_heat;

    // Temperature color: deep crack = white hot → orange → dark red
    var lava_col: vec3<f32>;
    if heat > 0.7 { lava_col = mix(vec3<f32>(1.0, 0.7, 0.1), vec3<f32>(1.0, 0.95, 0.8), (heat - 0.7) / 0.3); }
    else if heat > 0.35 { lava_col = mix(vec3<f32>(0.9, 0.15, 0.0), vec3<f32>(1.0, 0.7, 0.1), (heat - 0.35) / 0.35); }
    else { lava_col = mix(vec3<f32>(0.2, 0.01, 0.0), vec3<f32>(0.9, 0.15, 0.0), heat / 0.35); }

    // Blend rock surface with lava glow
    // Non-crack areas: pure rock. Crack areas: darker (glow comes from emission)
    let rock_darkened = rock.albedo * (1.0 - crack * 0.9);
    // Edge of crack: rock gets slightly red-hot tint
    let edge_heat = smoothstep(0.0, 0.2, crack) * (1.0 - smoothstep(0.3, 0.8, crack));
    let heated_rock = mix(rock_darkened, vec3<f32>(0.15, 0.03, 0.01), edge_heat);

    r.albedo = heated_rock;
    r.emission = lava_col * heat * 3.5 * p_glow;
    r.metallic = 0.0;
    // Rock is rough, cracks are smooth (molten)
    r.roughness = mix(rock.roughness, 0.1, crack);
    r.alpha = 1.0;
    // Rock bumps fade near cracks (molten areas are smooth)
    r.normal = mix(rock.normal, n, crack * 0.7);
    r.is_emissive_only = false;
    return r;
}

// ── 16: Ice ──

fn mat_ice(wp: vec3<f32>, n: vec3<f32>, ep: vec3<f32>, t: f32) -> MaterialResult {
    var r: MaterialResult;
    // Tunable params
    let p_frost = max(mp(16u, 0u), 0.1);
    let p_sss   = max(mp(16u, 1u), 0.0);
    let p_hue   = clamp(mp(16u, 2u), 0.0, 1.0);
    let p_rough = clamp(mp(16u, 3u), 0.0, 1.0);

    let view_dir = normalize(ep - wp);
    let n_dot_v = max(dot(n, view_dir), 0.0);
    let fresnel = pow(1.0 - n_dot_v, 4.0) * 0.6 + 0.1;

    let p = grain * 5.0 * p_frost;
    let frost = simplex3d(p + vec3<f32>(t * 0.02)) * 0.5 + 0.5;
    let frost2 = simplex3d(p * 3.0 + vec3<f32>(3.7, 1.2, 8.4)) * 0.5 + 0.5;
    let frost_pattern = frost * 0.6 + frost2 * 0.4;

    let sss = pow(1.0 - n_dot_v, 2.0) * 0.4 * p_sss;
    let tint = hue_color(p_hue);
    let sss_color = tint * sss;

    let cool = mix(vec3<f32>(0.7, 0.85, 0.95), vec3<f32>(0.9, 0.95, 1.0), frost_pattern);
    let base = mix(cool, mix(cool, tint, 0.5), 0.4);

    // Clear patches mirror and glow through; frosted ones are a dull white
    let mirrored = env_reflect(reflect(-view_dir, n)) * fresnel * (1.0 - 0.75 * frost_pattern);
    r.albedo = base * mix(0.75, 1.1, frost_pattern);
    r.emission = sss_color + mirrored + mix(tint, vec3<f32>(1.0), 0.6) * 0.16;
    r.metallic = 0.1;
    r.roughness = mix(p_rough * 0.4, p_rough, frost_pattern);
    r.alpha = 1.0;
    r.normal = n;
    r.is_emissive_only = false;
    return r;
}

// ── 17: Cloud (volumetric) ──

fn cloud_density(p: vec3<f32>, t: f32) -> f32 {
    // Shape first: skip the noise wherever the floor would swallow it anyway
    let density_floor = 0.2;
    let shape = smoothstep(1.0, 0.3, length(p));
    if shape <= density_floor { return 0.0; }

    let wind = vec3<f32>(t * 0.1, 0.0, t * 0.05) + seed;
    let pp = p + wind;
    let n1 = simplex3d(pp * 1.5) * 0.5;
    let n2 = simplex3d(pp * 3.0 + vec3(5.2, 1.3, 2.8)) * 0.25;
    let n3 = simplex3d(pp * 6.0 + vec3(1.7, 9.2, 4.1)) * 0.125;
    let noise = n1 + n2 + n3;

    return max((noise * 0.5 + 0.5) * shape - density_floor, 0.0) * 2.0;
}

fn mat_cloud(wp: vec3<f32>, n: vec3<f32>, ep: vec3<f32>, t: f32) -> MaterialResult {
    var r: MaterialResult;
    // Tunable params
    let p_density_s  = max(mp(17u, 0u), 0.0);
    let p_speed      = max(mp(17u, 1u), 0.0);
    let p_brightness = max(mp(17u, 2u), 0.0);
    let p_detail     = max(mp(17u, 3u), 0.1);
    let ts = t * p_speed;

    let view_dir = normalize(wp - ep);
    let span = march_span(ep, view_dir, 1.0);
    if span.y <= span.x { return empty_volume(n); }
    let t_near = span.x;
    let t_far = span.y;

    let steps = 32;
    let step_size = (t_far - t_near) / f32(steps);
    var transmittance = 1.0;
    var accum = vec3<f32>(0.0);
    let light_dir = normalize(vec3<f32>(0.5, 1.0, 0.3));
    let cloud_col = vec3<f32>(0.95, 0.95, 0.97);
    let shadow_col = vec3<f32>(0.4, 0.45, 0.55);

    for (var i = 0; i < 32; i++) {
        let ray_t = t_near + (f32(i) + 0.5) * step_size;
        let local = ep + view_dir * ray_t;
        let d = cloud_density(local * p_detail, ts) * p_density_s;
        if d > 0.001 {
            let ls = cloud_density((local + light_dir * 0.15) * p_detail, ts) * p_density_s;
            let light_atten = exp(-ls * 3.0);
            let lit = mix(shadow_col, cloud_col, light_atten);
            accum += lit * d * step_size * transmittance * 4.0 * p_brightness;
            transmittance *= exp(-d * 5.0 * step_size);
        }
        if transmittance < 0.02 { break; }
    }

    r.albedo = vec3(0.0);
    r.emission = accum;
    r.metallic = 0.0;
    r.roughness = 0.9;
    r.alpha = clamp((1.0 - transmittance) * 1.1, 0.0, 1.0);
    r.normal = n;
    r.is_emissive_only = true;
    r.is_premultiplied = true;
    return r;
}

// ── 18: Explosion (volumetric) ──


struct Blast {
    density: f32,
    heat: f32,      // temperature, 1 = ~1900 K
};

/// The fireball's outline: how far it has got, and how high it has risen.
struct BlastFront {
    radius: f32,
    rise: f32,
};

/// `phase` runs 0..1 from the detonation to the last wisp.
fn blast_front(phase: f32, force: f32) -> BlastFront {
    var f: BlastFront;
    // Out fast, then held back by the air. Never past the mesh.
    let grown = 1.0 - exp(-phase * 9.0 * force);
    f.radius = 0.16 + 0.56 * grown + 0.06 * phase;
    // Hot gas floats up once the blast has spent itself.
    f.rise = 0.24 * phase * phase;
    return f;
}

/// `fine` adds the small folds; the shadow rays do without.
fn blast_field(p: vec3<f32>, phase: f32, front: BlastFront, fine: bool) -> Blast {
    var b: Blast;
    let c = p - vec3<f32>(0.0, front.rise, 0.0);
    let radial = length(c) / front.radius;
    if radial > 1.45 { return b; }

    // Lumps ride out with the gas: look them up in fireball radii, and let the
    // pattern roll outwards as it ages. |noise| gives round lumps with sharp
    // creases between them.
    let q = c / front.radius * (1.0 - 0.25 * phase) + seed;
    let churn = vec3<f32>(0.0, phase * 2.2, phase * 1.1);
    let n1 = simplex3d(q * 1.1 - churn);
    let curled = q + vec3<f32>(n1, -n1, 0.6 * n1) * 0.14;
    let big = abs(simplex3d(curled * 1.9 - churn * 1.4 + 5.2));
    var lumps = n1 * 0.32 + (big * 2.0 - 0.7) * 0.42;
    var crease = big;
    if fine {
        let small = abs(simplex3d(curled * 4.3 - churn * 2.0 + 1.7));
        lumps += (small * 2.0 - 0.7) * 0.20;
        lumps += (abs(simplex3d(curled * 9.5 - churn * 3.0 + 9.2)) * 2.0 - 0.7) * 0.09;
        crease = min(big, small * 0.8 + 0.1);
    }

    // It frays as it ages: the threshold climbs until nothing is left.
    let wear = smoothstep(0.3, 1.0, phase);
    let body = 1.0 - radial + lumps * mix(0.34, 0.6, phase) - 1.2 * wear * wear;
    b.density = smoothstep(0.0, mix(0.10, 0.55, phase), body) * smoothstep(1.0, 0.85, phase);

    // The skin cools first, and the creases last: they look in on hotter gas.
    let depth = clamp(body * 1.6, 0.0, 1.0);
    b.heat = mix(0.74, 1.10, depth) + 0.30 * smoothstep(0.34, 0.0, crease)
           + 0.40 * exp(-phase * 16.0) - 0.95 * phase - 0.12 * max(c.y, 0.0);
    return b;
}

fn mat_explosion(wp: vec3<f32>, n: vec3<f32>, ep: vec3<f32>, t: f32) -> MaterialResult {
    var r = empty_volume(n);
    let p_force = max(mp(18u, 0u), 0.1);
    let p_heat  = max(mp(18u, 1u), 0.0);
    let p_speed = max(mp(18u, 2u), 0.0);
    let p_smoke = clamp(mp(18u, 3u), 0.0, 2.0);
    // Goes off every 4 seconds at speed 1
    let phase = fract(t * p_speed * 0.25);
    let front = blast_front(phase, p_force);

    let view_dir = normalize(wp - ep);
    let span = march_span(ep, view_dir, 1.0);
    if span.y <= span.x { return r; }

    let ember = pow(vec3<f32>(1.0, 0.52, 0.14), vec3<f32>(2.2));
    let heat_scale = 0.88 + 0.12 * p_heat;
    let light_dir = SUN_DIR;

    let steps = 48;
    let step_size = (span.y - span.x) / f32(steps);
    let offset = pixel_dither();
    var transmittance = 1.0;
    var light = vec3<f32>(0.0);
    for (var i = 0; i < steps; i++) {
        let p = ep + view_dir * (span.x + (f32(i) + offset) * step_size);
        let blast = blast_field(p, phase, front, true);
        if blast.density <= 0.004 { continue; }

        let heat = max(blast.heat * heat_scale, 0.3);
        let glow = soot_glow(ember, heat) * 9.0;
        // Soot that has stopped glowing is smoke: the slider thins it out.
        let burning = smoothstep(0.62, 0.85, heat);
        let d = blast.density * mix(p_smoke, 1.0, burning);

        // Smoke lit from above, and by the fire inside
        let shade = blast_field(p + light_dir * 0.07, phase, front, false).density * 0.35
                  + blast_field(p + light_dir * 0.20, phase, front, false).density * 0.65;
        let smoke = vec3<f32>(0.10, 0.092, 0.085) * mix(0.10, 1.0, exp(-shade * 3.5))
                  + vec3<f32>(0.010, 0.012, 0.016) * (1.0 + p.y);

        let through = exp(-d * 16.0 * step_size);
        light += (glow + smoke) * (1.0 - through) * transmittance;
        transmittance *= through;
        if transmittance < 0.02 { break; }
    }

    r.emission = light;
    r.roughness = 0.8;
    r.alpha = 1.0 - transmittance;
    return r;
}

// ── 19: Tornado (volumetric) ──


const TORNADO_SPIN: f32 = 5.0;      // radians per second at speed 1

struct Whirl {
    funnel: f32,    // cloud water: the column and the cloud it hangs from
    dust: f32,      // what it tears off the ground
};

/// The tornado at `p` (unit space, y = -1 on the ground). `fine` adds the small
/// eddies; the shadow rays do without.
fn tornado_field(p: vec3<f32>, t: f32, twist: f32, fine: bool) -> Whirl {
    var w: Whirl;
    let h = (p.y + 0.94) / 1.88;
    if h <= -0.02 || h >= 1.0 { return w; }

    // It hangs from the cloud and the foot wanders, dragging the column along.
    let slack = 1.0 - h;
    let axis = vec2<f32>(sin(t * 0.7 + h * 2.4), cos(t * 0.53 + h * 2.9 + 1.0)) * 0.15 * slack * h
             + vec2<f32>(sin(t * 0.31), cos(t * 0.37)) * 0.10 * slack;
    let off = p.xz - axis;
    let radial = length(off);

    // Narrow at the ground, opening out into the cloud base
    let width = 0.065 + 0.10 * h + 0.42 * pow(h, 5.0);
    // Turning as one, wound up along the height: streaks become helices.
    let turn = t * TORNADO_SPIN + h * 7.0 * twist;
    let cs = cos(turn); let sn = sin(turn);
    let spun = vec2<f32>(off.x * cs - off.y * sn, off.x * sn + off.y * cs);

    if radial < width * 1.9 {
        let q = vec3<f32>(spun.x / width, h * 5.0 - t * 0.9, spun.y / width);
        let n1 = simplex3d(q * vec3<f32>(0.9, 0.55, 0.9));
        var rough = n1 * 0.30;
        if fine {
            rough += simplex3d(q * vec3<f32>(2.1, 0.9, 2.1) + n1 * 0.5 + 3.7) * 0.20;
            rough += simplex3d(q * vec3<f32>(4.6, 1.9, 4.6) + 8.1) * 0.10;
        }
        let edge = 1.0 - radial / width + rough * mix(0.75, 1.5, h);
        // The cloud base has no rim: it fades out before the mesh ends.
        let ends = smoothstep(1.0, 0.86, h) * smoothstep(1.0, 0.80, length(p)) * smoothstep(-0.02, 0.05, h);
        w.funnel = smoothstep(0.0, mix(0.25, 0.8, h * h), edge) * ends;
    }

    // Dust thrown out and up around the foot, falling behind the spin
    let low = h / 0.30;
    if low < 1.3 && radial < 0.62 {
        let lag = t * TORNADO_SPIN * 0.45 - radial * 5.0;
        let dc = cos(lag); let ds = sin(lag);
        let q = vec3<f32>(off.x * dc - off.y * ds, h * 1.7 - t * 0.25, off.x * ds + off.y * dc);
        var puffs = simplex3d(q * 3.6) * 0.6;
        if fine { puffs += simplex3d(q * 8.4 + 5.1) * 0.3 + simplex3d(q * 18.0 + 2.2) * 0.12; }
        let skirt = 1.0 - length(vec2<f32>((radial - 0.17) / 0.30, (low - 0.12) / 0.85));
        w.dust = smoothstep(0.0, 0.7, skirt + puffs * 0.65) * smoothstep(-0.02, 0.03, h) * smoothstep(1.0, 0.90, length(p));
    }
    return w;
}

fn mat_tornado(wp: vec3<f32>, n: vec3<f32>, ep: vec3<f32>, t: f32) -> MaterialResult {
    var r = empty_volume(n);
    let p_speed      = max(mp(19u, 0u), 0.0);
    let p_density_s  = max(mp(19u, 1u), 0.0);
    let p_twist      = max(mp(19u, 2u), 0.1);
    let p_brightness = max(mp(19u, 3u), 0.0);
    let ts = t * p_speed + seed;

    let view_dir = normalize(wp - ep);
    let span = march_span(ep, view_dir, 1.0);
    if span.y <= span.x { return r; }

    let cloud_col = vec3<f32>(0.60, 0.63, 0.68);
    let dust_col = vec3<f32>(0.62, 0.47, 0.32);

    let steps = 56;
    let step_size = (span.y - span.x) / f32(steps);
    let offset = pixel_dither();
    var transmittance = 1.0;
    var light = vec3<f32>(0.0);
    for (var i = 0; i < steps; i++) {
        let p = ep + view_dir * (span.x + (f32(i) + offset) * step_size);
        let whirl = tornado_field(p, ts, p_twist, true);
        let d = (whirl.funnel * 1.5 + whirl.dust * 0.6) * p_density_s;
        if d <= 0.004 { continue; }

        let toward_sun = tornado_field(p + SUN_DIR * 0.10, ts, p_twist, false);
        let shade = (toward_sun.funnel * 1.5 + toward_sun.dust * 0.6) * p_density_s * 1.8;
        let stuff = mix(cloud_col, dust_col, whirl.dust * 0.6 * p_density_s / d);
        let through = exp(-d * 9.0 * step_size);
        light += puff_light(shade, p.y) * stuff * (1.0 - through) * transmittance;
        transmittance *= through;
        if transmittance < 0.02 { break; }
    }

    r.emission = light * 0.62 * p_brightness;
    r.roughness = 0.7;
    r.alpha = 1.0 - transmittance;
    return r;
}

// ── 20: Skin (SSS) ──

fn mat_skin(wp: vec3<f32>, n: vec3<f32>, ep: vec3<f32>, t: f32) -> MaterialResult {
    var r: MaterialResult;
    // Tunable params
    let p_sss      = max(mp(20u, 0u), 0.0);
    let p_smooth   = clamp(mp(20u, 1u), 0.0, 1.0);
    let p_hue      = clamp(mp(20u, 2u), 0.0, 1.0);
    let p_sat      = max(mp(20u, 3u), 0.0);

    let view_dir = normalize(ep - wp);
    let n_dot_v = max(dot(n, view_dir), 0.0);

    let p = n * 15.0;
    let pore = simplex3d(p) * 0.3 + simplex3d(p * 3.0) * 0.15;
    // smoothness 1 → roughness 0.18; smoothness 0 → roughness 0.55
    let base_rough = mix(0.55, 0.18, p_smooth);
    let pore_rough = base_rough + pore * 0.15;

    let sss_wrap = pow(1.0 - n_dot_v, 2.5);
    let sss_tint = hue_color(p_hue);
    let sss_color = sss_tint * sss_wrap * 0.35 * p_sss;

    let variation = simplex3d(n * 4.0 + vec3(2.1, 5.3, 7.7)) * 0.05;
    let neutral = vec3<f32>(0.82 + variation, 0.62 + variation * 0.5, 0.48 + variation * 0.3);
    let base = mix(neutral, neutral * sss_tint * 1.5, p_sat * 0.5);

    r.albedo = base;
    r.emission = sss_color;
    r.metallic = 0.0;
    r.roughness = pore_rough;
    r.alpha = 1.0;
    r.normal = n;
    r.is_emissive_only = false;
    return r;
}

// ── 23: Slash — sword swing trail (UV plane, vertical billboard) ──
//
// Angle rotates the sweep direction (0=horizontal, 0.25=diagonal up-right,
// 0.5=vertical, etc). Combo fires N strikes per cycle in quick succession,
// each with a small vertical stagger so they don't fully overlap.

fn mat_slash(wp: vec3<f32>, n: vec3<f32>, ep: vec3<f32>, t: f32, uv: vec2<f32>) -> MaterialResult {
    var r: MaterialResult;
    let p_hue        = clamp(mp(23u, 0u), 0.0, 1.0);
    let p_mode_f     = clamp(mp(23u, 1u), 0.0, 2.0);
    let p_thickness  = max(mp(23u, 2u), 0.002);
    let p_curve      = clamp(mp(23u, 3u), -1.0, 1.0);
    let p_speed      = max(mp(23u, 4u), 0.0);
    let p_length     = clamp(mp(23u, 5u), 0.05, 2.0);
    let p_angle      = clamp(mp(23u, 6u), 0.0, 1.0);
    let p_combo_f    = clamp(mp(23u, 7u), 1.0, 6.0);
    let mode         = i32(floor(p_mode_f + 0.5));   // 0=Flash, 1=Hybrid, 2=Sweep
    let strikes      = i32(floor(p_combo_f + 0.5));
    let strikes_f    = f32(strikes);

    // Center coords, rotate by -p_angle so the slash sweeps along local +x
    let cx = uv.x - 0.5;
    let cy = uv.y - 0.5;
    let theta = p_angle * TAU;
    let cs = cos(-theta);
    let sn = sin(-theta);
    let x = cx * cs - cy * sn;
    let y = cx * sn + cy * cs;

    // Cycle + per-strike window
    let cycle = max(1.4 / max(p_speed, 0.05), 0.001);
    let phase = fract(t / cycle);
    let combo_window = 0.55;
    let strike_window = combo_window / strikes_f;

    var total = 0.0;
    for (var i = 0; i < 6; i++) {
        if i >= strikes { break; }
        let i_start = f32(i) * strike_window;
        let i_local = phase - i_start;
        if i_local < 0.0 || i_local >= strike_window * 1.05 { continue; }

        // Per-strike vertical offset so successive hits visibly stagger
        let y_offset = (f32(i) - (strikes_f - 1.0) * 0.5) * 0.07;
        let dy_i = (y - y_offset) - (-p_curve * (1.0 - 4.0 * x * x) * 0.3);

        // A blade's trail: widest in the middle, down to nothing at both tips
        let reach = max(1.0 - 4.4 * x * x, 0.0);
        let width = p_thickness * (0.08 + 0.92 * reach);
        let core = exp(-(dy_i * dy_i) / (width * width * 0.5)) * smoothstep(0.0, 0.12, reach);
        let glow = exp(-(dy_i * dy_i) / (width * width * 4.0)) * 0.35 * smoothstep(0.0, 0.35, reach);
        let arc_i = core + glow;

        // Normalized progression within this strike's window (0..1).
        let u_window = clamp(i_local / strike_window, 0.0, 1.0);

        var contribution = 0.0;
        if mode == 0 {
            // ── Flash mode ── whole arc lights up, peak around 30% of window, then fades
            let env = pow(1.0 - abs(u_window - 0.3) / 0.7, 2.5);
            contribution = arc_i * env * 1.6;
        } else if mode == 1 {
            // ── Hybrid mode ── very fast sweep that "draws" the arc, then a full-arc flash that fades
            // Phase 0..0.18: head races across (very fast)
            // Phase 0..0.7:  full arc visible, brightness fades from peak to 0
            let sweep_swing = clamp(u_window / 0.18, 0.0, 1.0);
            let head_x = mix(-0.7, 0.7, sweep_swing);
            let dx = head_x - x;
            let head_glow = exp(-dx * dx * 320.0) * step(-0.05, dx);

            let arc_fade = pow(1.0 - clamp(u_window / 0.85, 0.0, 1.0), 2.0);
            // Drawing phase: only points already swept past are lit (like a pen drawing the arc)
            let drawn = step(x - 0.02, head_x);
            let body = arc_i * arc_fade * drawn;
            let head_part = arc_i * head_glow * 1.8 * (1.0 - sweep_swing * 0.5);
            contribution = body + head_part;
        } else {
            // ── Sweep mode ── original tracer-like sweep with trail
            let i_swing = clamp(i_local / (strike_window * 0.7), 0.0, 1.0);
            let head_x = mix(-0.7, 0.7, i_swing);
            let dx = head_x - x;
            let in_trail = step(0.0, dx);
            let trail_lin = clamp(1.0 - dx / max(p_length, 0.001), 0.0, 1.0) * in_trail;
            let trail = pow(trail_lin, 1.6);
            let i_alive = step(0.0, i_local)
                * (1.0 - smoothstep(strike_window * 0.7, strike_window, i_local));
            let head_glow = exp(-dx * dx * 240.0) * step(-0.05, dx);
            contribution = arc_i * (trail + head_glow * 1.6) * i_alive;
        }

        total += contribution;
    }

    let body_col = hue_color(p_hue);
    let white_mix = smoothstep(0.6, 2.0, total);
    let col = mix(body_col, vec3<f32>(1.0), white_mix);

    r.albedo = vec3<f32>(0.0);
    r.emission = col * total * 2.5;
    r.metallic = 0.0;
    r.roughness = 0.3;
    r.alpha = clamp(total * 1.4, 0.0, 1.0);
    r.normal = n;
    r.is_emissive_only = true;
    return as_light(r, 0.25);
}

// ── 24: Blood — jets that arc over and break into drops ──

const BLOOD_JETS: i32 = 6;
const BLOOD_LINKS: i32 = 12;    // straight pieces each jet's arc is made of
const BLOOD_DROPS: i32 = 14;    // loose drops around the jets
const BLOOD_FLIGHT: f32 = 1.1;  // seconds a drop is followed
const BLOOD_DRAG: f32 = 3.4;    // how quickly the air slows it, per second

/// How far something launched at speed 1 has got after `age` seconds.
fn blood_travel(age: f32) -> f32 {
    return (1.0 - exp(-BLOOD_DRAG * age)) / BLOOD_DRAG;
}

/// The liquid surface nearest to the eye.
struct Splash {
    cover: f32,             // how much of the pixel it fills
    depth: f32,
    normal: vec3<f32>,
    thickness: f32,
};

/// Lay a round piece of liquid (`radius` around the segment a-b) into `s`.
fn splash_piece(s: Splash, eye: vec3<f32>, dir: vec3<f32>, a: vec3<f32>, b: vec3<f32>, near: Approach, radius: f32) -> Splash {
    let soft = near.depth * pixel_angle;
    let cover = smoothstep(radius + soft, radius - soft, near.dist) * smoothstep(0.0, soft + 1e-4, radius);
    if cover <= 0.0 { return s; }
    let bulge = sqrt(max(radius * radius - near.dist * near.dist, 0.0));
    var out = s;
    let depth = near.depth - bulge;
    if s.cover < 0.05 || (cover > 0.4 && depth < s.depth) {
        out.depth = depth;
        out.normal = normalize(eye + dir * depth - mix(a, b, near.along) - dir * 1e-4);
        out.thickness = bulge;
    }
    out.cover = 1.0 - (1.0 - s.cover) * (1.0 - cover);
    return out;
}

fn mat_blood(wp: vec3<f32>, n: vec3<f32>, ep: vec3<f32>, t: f32) -> MaterialResult {
    var r = empty_volume(n);
    let p_hue        = clamp(mp(24u, 0u), 0.85, 1.15);
    let p_density    = max(mp(24u, 1u), 0.0);
    let p_speed      = max(mp(24u, 2u), 0.05);
    let p_spread     = clamp(mp(24u, 3u), 0.05, 1.0);
    let p_gravity    = max(mp(24u, 4u), 0.0);
    let p_drop       = max(mp(24u, 5u), 0.005);
    let p_trail      = clamp(mp(24u, 6u), 0.0, 1.0);
    let p_brightness = max(mp(24u, 7u), 0.0);

    let view_dir = normalize(wp - ep);
    let span = march_span(ep, view_dir, volume_reach);
    if span.y <= span.x { return r; }

    let launch = p_speed * 5.4;
    let pull = vec3<f32>(0.0, -p_gravity * 1.1, 0.0);
    let size = p_drop * 0.75 * sqrt(p_density);
    let cos_widest = cos(p_spread * 1.45);
    // Nothing has left yet before t = 0
    let oldest = min(t, BLOOD_FLIGHT);
    var splash: Splash;

    for (var j = 0; j < BLOOD_JETS; j++) {
        let key = f32(j) * 7.13 + seed;
        let around = hash11(key) * TAU;
        let up = mix(1.0, cos_widest, hash11(key + 3.1));
        let push = launch * mix(0.65, 1.15, hash11(key + 5.7));

        var tail = vec3<f32>(0.0);
        var tail_age = 0.0;
        for (var i = 1; i <= BLOOD_LINKS; i++) {
            // A drop `age` seconds out flies the way the wound pointed then.
            // It is fastest at first, so the pieces there are kept short.
            let age = oldest * pow(f32(i) / f32(BLOOD_LINKS), 1.5);
            let left_at = t - age;
            let turn = around + 0.30 * sin(left_at * 6.0 + key);
            let tilt = clamp(up + 0.10 * sin(left_at * 8.3 + key * 2.0), -1.0, 1.0);
            let out = sqrt(1.0 - tilt * tilt);
            let head = vec3<f32>(cos(turn) * out, tilt, sin(turn) * out) * push * blood_travel(age) + pull * age * age;

            let near = ray_to_segment(ep, view_dir, tail, head);
            // The jet comes in beats, thins as it stretches and then beads up
            let flown = mix(tail_age, age, near.along);
            let moment = t - flown;
            let beat = 0.75 + 0.35 * sin(moment * p_speed * 9.0 + key);
            let beads = sin(moment * 46.0 + key * 3.0) * 0.6 + sin(moment * 71.0 + key) * 0.4;
            let broken = smoothstep(0.10 + 0.5 * p_trail, 0.55 + 0.6 * p_trail, flown / BLOOD_FLIGHT);
            let radius = size * mix(1.15, 0.75, flown / BLOOD_FLIGHT) * beat
                * mix(1.0 + 0.25 * beads, max(beads, 0.0) * 1.5, broken);
            splash = splash_piece(splash, ep, view_dir, tail, head, near, radius);
            tail = head;
            tail_age = age;
        }
    }

    for (var j = 0; j < BLOOD_DROPS; j++) {
        let key = f32(j) * 3.77 + 60.0 + seed;
        // Each drop is thrown again when its flight is over
        let clock = t / BLOOD_FLIGHT + hash11(key + 8.0);
        let age = fract(clock) * BLOOD_FLIGHT;
        if age > t { continue; }
        let toss = key + floor(clock) % 64.0 * 1.9;
        let around = hash11(toss) * TAU;
        let up = mix(1.0, cos_widest, hash11(toss + 3.1));
        let out = sqrt(1.0 - up * up);
        let v = vec3<f32>(cos(around) * out, up, sin(around) * out) * launch * mix(0.5, 1.35, hash11(toss + 5.7));
        let head = v * blood_travel(age) + pull * age * age;
        // Fast drops are drawn out along their way
        let back = head - (v * exp(-BLOOD_DRAG * age) + 2.0 * pull * age) * (0.008 + 0.035 * p_trail);
        let near = ray_to_segment(ep, view_dir, back, head);
        let radius = size * mix(0.25, 0.8, hash11(toss + 9.4)) * mix(0.5, 1.0, near.along);
        splash = splash_piece(splash, ep, view_dir, back, head, near, radius);
    }
    if splash.cover <= 0.0 { return r; }

    // Blood is dark where it is deep, and lets red through where it is thin.
    let tint = pow(hue_sat(p_hue), vec3<f32>(2.2));
    let deep = tint * vec3<f32>(0.10, 0.03, 0.04) + vec3<f32>(0.006, 0.0, 0.0);
    let thin = tint * vec3<f32>(0.42, 0.10, 0.10);
    let light_dir = SUN_DIR;
    let facing = max(dot(splash.normal, -view_dir), 0.0);
    let lit = 0.35 + 0.75 * max(dot(splash.normal, light_dir) * 0.6 + 0.4, 0.0);
    let glint = pow(max(dot(splash.normal, normalize(light_dir - view_dir)), 0.0), 70.0) * 0.9;
    let rim = pow(1.0 - facing, 4.0) * 0.06;
    let body = mix(thin, deep, smoothstep(0.0, 0.05, splash.thickness)) * lit;

    // Drops leave the mesh's reach: fade them before it cuts them.
    let away = length(ep + view_dir * splash.depth);
    let cover = splash.cover * smoothstep(volume_reach, volume_reach - 0.2, away);
    r.emission = (body + glint + rim) * p_brightness * cover;
    r.roughness = 0.3;
    r.alpha = cover;
    return r;
}

// ── 25: Summon — magic circle (UV plane, top-down) ──

fn mat_summon(wp: vec3<f32>, n: vec3<f32>, ep: vec3<f32>, t: f32, uv: vec2<f32>) -> MaterialResult {
    var r: MaterialResult;
    let p_hue        = clamp(mp(25u, 0u), 0.0, 1.0);
    let p_rings_f    = clamp(mp(25u, 1u), 1.0, 6.0);
    let p_rotation   = mp(25u, 2u);
    let p_runes_f    = floor(clamp(mp(25u, 3u), 1.0, 32.0) + 0.5);
    let p_pulse      = max(mp(25u, 4u), 0.0);
    let p_brightness = max(mp(25u, 5u), 0.0);
    let p_beam       = max(mp(25u, 6u), 0.0);
    let p_glow       = max(mp(25u, 7u), 0.0);

    let pc = uv - 0.5;
    let dist = length(pc) * 2.0;
    let angle = atan2(pc.y, pc.x);

    let disk = smoothstep(0.98, 0.88, dist);

    let rings_n = floor(p_rings_f + 0.5);
    let ring_phase = dist * rings_n;
    let ring_d = abs(fract(ring_phase) - 0.5);
    let ring_line = smoothstep(0.05, 0.0, ring_d) * smoothstep(1.0, 0.95, dist);

    let rotated_angle = angle + t * p_rotation;
    let rune_phase = (rotated_angle / TAU + 0.5) * p_runes_f;
    // Counted round the circle, so the one across the angle's seam is still one rune
    let rune_id = floor(rune_phase) - p_runes_f * floor(floor(rune_phase) / p_runes_f);
    let rune_f = fract(rune_phase);
    let rune_band = smoothstep(0.7, 0.62, dist) * smoothstep(0.55, 0.62, dist);
    let rune_seed = hash11(rune_id);
    let rune_active = step(0.4, rune_seed);
    let rune_shape = smoothstep(0.5, 0.2, abs(rune_f - 0.5));
    let rune_pulse = 0.7 + 0.3 * sin(t * 4.0 * p_pulse + rune_id * 1.7);
    let runes = rune_band * rune_active * rune_shape * rune_pulse;

    let petal = abs(cos(rotated_angle * 6.0));
    let petal_band = smoothstep(0.45, 0.35, dist) * smoothstep(0.15, 0.25, dist);
    let petal_v = pow(petal, 4.0) * petal_band;

    let center_glow = exp(-dist * dist * 30.0) * p_beam;
    let mid_pulse = 0.7 + 0.3 * sin(t * 3.0 * p_pulse);

    let base_col = hue_color(p_hue);
    let bright_col = mix(base_col, vec3<f32>(1.0), 0.4);

    var color = vec3<f32>(0.0);
    color += base_col * ring_line * 1.4;
    color += bright_col * runes * 1.6;
    color += base_col * petal_v * 1.0;
    color += bright_col * center_glow * 1.5 * mid_pulse;

    let halo = exp(-pow(dist - 0.91, 2.0) / 0.004) * 0.7 * p_glow;
    color += base_col * halo;

    color *= p_brightness;

    let lum = max(color.x, max(color.y, color.z));
    let alpha = clamp(lum * 1.4 + ring_line * 0.6 + runes * 0.6 + center_glow * 0.6, 0.0, 1.0) * disk;

    r.albedo = vec3<f32>(0.0);
    r.emission = color * disk;
    r.metallic = 0.0;
    r.roughness = 0.4;
    r.alpha = alpha;
    r.normal = n;
    r.is_emissive_only = true;
    return as_light(r, 0.4);
}

// ── 26: Aura — radiant surrounding energy (volumetric) ──


/// Energy streaming up a hollow, flame-shaped sheet. `p` is in units of the
/// Radius slider; x = brightness, y = 0 on the outside .. 1 on the inside.
fn aura_field(p: vec3<f32>, dir: vec3<f32>, t: f32, wave: f32) -> vec2<f32> {
    let h = (p.y + 0.93) / 1.86;
    if h <= 0.0 || h >= 1.0 { return vec2<f32>(0.0); }
    let radial = length(p.xz);
    let calm = 0.60 * smoothstep(-0.30, 0.26, h) * pow(1.0 - h, 0.36);
    if abs(radial - calm) > 0.42 { return vec2<f32>(0.0); }

    // Tongues run up the sheet, small ones faster than big ones
    let big = simplex3d(vec3<f32>(p.xz * 2.4, p.y * 1.0 - t * 1.3).xzy);
    let small = simplex3d(vec3<f32>(p.xz * 5.2 + big * 0.35, p.y * 1.7 - t * 2.6).xzy + 5.1);
    let lick = (big * 0.65 + small * 0.35) * wave;
    let gap = radial - calm * (1.0 + 0.15 * lick * (0.4 + h));
    let sheet = select(exp(gap * 11.0), exp(-gap * 13.0), gap > 0.0);
    // Near the top the sheet tears into separate tongues
    let torn = smoothstep(0.0, 0.5, 1.0 - h + 0.32 * lick - 0.12) * smoothstep(0.0, 0.22, h);
    let flow = mix(1.0, smoothstep(-0.55, 0.75, small + 0.4 * big), clamp(wave * 0.6, 0.0, 1.0));
    // Seen face on the sheet is thin: what it surrounds stays visible
    let face_on = abs(dot(p.xz / max(radial, 1e-3), dir.xz));
    return vec2<f32>(sheet * torn * flow * mix(1.0, 0.16, face_on), smoothstep(0.06, -0.16, gap));
}

fn mat_aura(wp: vec3<f32>, n: vec3<f32>, ep: vec3<f32>, t: f32) -> MaterialResult {
    var r = empty_volume(n);
    let p_hue        = clamp(mp(26u, 0u), 0.0, 1.0);
    let p_intensity  = max(mp(26u, 1u), 0.0);
    let p_speed      = max(mp(26u, 2u), 0.0);
    let p_radius     = clamp(mp(26u, 3u), 0.5, 1.5);
    let p_density    = max(mp(26u, 4u), 0.0);
    let p_pulse      = max(mp(26u, 5u), 0.0);
    let p_wave       = max(mp(26u, 6u), 0.0);
    let p_brightness = max(mp(26u, 7u), 0.0);
    let ts = t * p_speed + seed;

    let view_dir = normalize(wp - ep);
    // Nothing of the sheet gets further than this from the axis
    let span = clip_to_column(ep, view_dir, 0.95 * p_radius, march_span(ep, view_dir, p_radius));
    if span.y <= span.x { return r; }

    let main_col = pow(hue_sat(p_hue), vec3<f32>(2.2)) + 0.02;
    let bright_col = mix(main_col, vec3<f32>(1.0), 0.14);
    let pulse = 0.85 + 0.15 * sin(ts * 4.0 * p_pulse) * sin(ts * 2.7 * p_pulse + 1.3);

    let steps = 36;
    let step_size = (span.y - span.x) / f32(steps) / p_radius;
    let offset = pixel_dither();
    var amount = 0.0;
    var light = vec3<f32>(0.0);
    for (var i = 0; i < steps; i++) {
        let p = ep / p_radius + view_dir * (span.x / p_radius + (f32(i) + offset) * step_size);
        let sheet = aura_field(p, view_dir, ts, p_wave);
        let d = sheet.x * p_density * step_size;
        amount += d;
        light += mix(main_col, bright_col, sheet.y) * d;
    }

    r.emission = light * 3.4 * p_intensity * p_brightness * pulse;
    r.roughness = 0.5;
    // Energy hides little of what it surrounds
    r.alpha = 1.0 - exp(-amount * 2.6);
    return r;
}

// ════════════════════════════════════════════════════
//  Fragment Shader — dispatch by kind, apply PBR
// ════════════════════════════════════════════════════

/// Dispatch a single material kind. Used both for the primary material and
/// optional secondary layer.
fn dispatch_material(
    k: u32,
    wp: vec3<f32>,
    wn: vec3<f32>,
    ep: vec3<f32>,
    t: f32,
    uv: vec2<f32>,
    obj_center: vec3<f32>,
    obj_radii: vec3<f32>,
) -> MaterialResult {
    // Volumes march a unit sphere at the origin, so give them the view ray in
    // the object's own units. The object's rotation is ignored: fire rises
    // whichever way its mesh is turned.
    let vol_wp = (wp - obj_center) / obj_radii;
    let vol_ep = (ep - obj_center) / obj_radii;

    var mat: MaterialResult;
    switch k {
        case 0u:  { mat = mat_bubble(wp, wn, ep, t); }
        case 1u:  { mat = mat_glass(wp, wn, ep, t); }
        case 2u:  { mat = mat_portal(wp, wn, ep, t, uv); }
        case 3u:  { mat = mat_grid(wp, wn, ep, t, uv); }
        case 4u:  { mat = mat_water(wp, ep, vol_wp, vol_ep, t); }
        case 5u:  { mat = mat_fire(vol_wp, wn, vol_ep, t); }
        case 6u:  { mat = mat_smoke(vol_wp, wn, vol_ep, t); }
        case 7u:  { mat = mat_aurora(wp, wn, ep, t, uv); }
        case 8u:  { mat = mat_hologram(wp, wn, ep, t, uv); }
        case 9u:  { mat = mat_crystal(wp, wn, ep, t); }
        case 10u: { mat = mat_metal(wp, wn, ep, t); }
        case 11u: { mat = mat_neon(wp, wn, ep, t, uv); }
        case 12u: { mat = mat_shield(wp, wn, ep, t); }
        case 13u: { mat = mat_dissolve(wp, wn, ep, t, uv); }
        case 14u: { mat = mat_lightning(vol_wp, wn, vol_ep, t); }
        case 15u: { mat = mat_lava(wp, wn, ep, t); }
        case 16u: { mat = mat_ice(wp, wn, ep, t); }
        case 17u: { mat = mat_cloud(vol_wp, wn, vol_ep, t); }
        case 18u: { mat = mat_explosion(vol_wp, wn, vol_ep, t); }
        case 19u: { mat = mat_tornado(vol_wp, wn, vol_ep, t); }
        case 20u: { mat = mat_skin(wp, wn, ep, t); }
        case 21u, 22u: { mat = mat_rock(k, wp, wn, ep, t); }
        case 23u: { mat = mat_slash(wp, wn, ep, t, uv); }
        case 24u: { mat = mat_blood(vol_wp, wn, vol_ep, t); }
        case 25u: { mat = mat_summon(wp, wn, ep, t, uv); }
        case 26u: { mat = mat_aura(vol_wp, wn, vol_ep, t); }
        default:  { mat = mat_metal(wp, wn, ep, t); }
    }
    return mat;
}

/// Composite a secondary layer onto a primary `MaterialResult`.
/// `b_mix` is the secondary layer's alpha multiplier (0..1).
/// - emission: additive (b scaled by b_mix)
/// - albedo:   "OVER" of a by b
/// - alpha:    1 - (1-a)(1-b·b_mix)
/// - metallic/roughness: weighted toward primary
/// - normal: keep primary (lighting stays consistent)
fn composite_layers(a_in: MaterialResult, b_in: MaterialResult, b_mix: f32) -> MaterialResult {
    var a = a_in;
    var b = b_in;
    // A volume over a flat glow (or the reverse): bring both to the same form.
    if a.is_emissive_only && b.is_emissive_only && a.is_premultiplied != b.is_premultiplied {
        if !a.is_premultiplied { a.emission *= a.alpha; a.is_premultiplied = true; }
        if !b.is_premultiplied { b.emission *= b.alpha; b.is_premultiplied = true; }
    }
    let bm = clamp(b_mix, 0.0, 1.0);
    let bb_a = b.alpha * bm;
    var r: MaterialResult;
    r.emission = a.emission + b.emission * bm;
    r.albedo   = mix(a.albedo, b.albedo, bb_a);
    r.alpha    = 1.0 - (1.0 - a.alpha) * (1.0 - bb_a);
    r.metallic = mix(a.metallic, b.metallic, bb_a * 0.5);
    r.roughness= mix(a.roughness, b.roughness, bb_a * 0.5);
    r.normal   = a.normal;
    r.is_emissive_only = a.is_emissive_only && b.is_emissive_only;
    r.is_premultiplied = a.is_premultiplied && b.is_premultiplied;
    return r;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let wp = in.world_position;
    let ep = camera.position.xyz;
    let global_t = camera.position.w;  // time encoded in position.w
    let raw_normal = normalize(in.world_normal);
    let uv = in.uv;

    is_landscape = in.material.w > 0.5;
    mesh_normal = raw_normal;
    var wn: vec3<f32>;
    if is_landscape {
        wn = normalize(vec3<f32>(wp.x * 0.3, wp.z * 0.3, wp.y * 0.3 + 0.5));
    } else {
        wn = raw_normal;
    }

    if is_landscape {
        grain = wn;
    } else {
        grain = in.local_position;
        grain_x = in.axis_x;
        grain_y = in.axis_y;
    }

    // Time used for procedural animation. Defaults to the global
    // camera-uniform time, but matcha-mode (material.w < -0.5)
    // re-purposes `material.x` as a **per-instance time** in
    // seconds — typically the burst's own age. This is what makes
    // each Boom start at phase=0 of the Explosion shader's cycle
    // and grow self-consistently, regardless of how many other
    // bursts are alive or when global time started. The gallery
    // always passes material.w ≥ 0, so it sees `global_t` and is
    // unaffected. material.x carries `metallic` for non-matcha
    // callers; matcha doesn't need PBR metallic so the slot is
    // free.
    let t = select(global_t, in.material.x, in.material.w < -0.5);

    // Primary material
    let k = u32(in.material.z + 0.5);
    if in.layer2.z > 0.5 {
        own_kind = i32(k);
        own_params = array<vec4<f32>, 2>(in.params_lo, in.params_hi);
    }
    volume_reach = in.layer2.w;
    seed = in.seed * SEED_SPREAD;
    pixel = in.clip_position.xy;
    pixel_angle = length(dpdx(normalize(wp - ep)));
    var mat = dispatch_material(k, wp, wn, ep, t, uv, in.object_center, in.object_radii);

    // Optional secondary layer (layer2.x = kind, -1 = none; layer2.y = alpha mix)
    let k2 = in.layer2.x;
    if k2 >= 0.0 {
        let mat2 = dispatch_material(u32(k2 + 0.5), wp, wn, ep, t, uv, in.object_center, in.object_radii);
        mat = composite_layers(mat, mat2, in.layer2.y);
    }

    if mat.alpha < 0.001 {
        discard;
    }

    // Override metallic/roughness from material.xy if non-emissive.
    // Matcha-mode (material.w < -0.5) repurposes material.x as a
    // per-instance time stamp — NOT a PBR metallic value — so skip
    // this override there. Explosion / Aura / Lightning etc are all
    // `is_emissive_only` materials so this branch wouldn't fire for
    // them anyway, but the guard keeps non-emissive materials safe
    // if matcha ever uses them.
    let matcha_mode = in.material.w < -0.5;
    if !mat.is_emissive_only && !matcha_mode {
        // Use instance-provided PBR params, blended with procedural
        mat.metallic = max(mat.metallic, in.material.x);
        mat.roughness = clamp(mix(mat.roughness, in.material.y, 0.5), 0.04, 1.0);
    }

    // Landscape mode: restore real surface normal for lighting
    if is_landscape {
        mat.normal = raw_normal;
    }

    // Apply PBR lighting
    var result = apply_pbr_lighting(mat, wp, ep);

    // Per-instance colour tint. Plain multiplicative tint is identity
    // for white (gallery default) so this affects only callers that
    // pass a non-white `instance.color` — keeping every other consumer
    // of MaterialPass visually unchanged. `color.a` fades light and
    // coverage together (the output is premultiplied).
    result = vec4<f32>(result.rgb * in.color.rgb, result.a) * in.color.a;

    // Atmospheric fog — skip when `material.w < -0.5`. Hosts that
    // place the camera far from the scene (matcha-fx puts it ~30
    // world units back so the screen plane can span the desktop)
    // would otherwise see the dark-blue fog colour overwhelm any
    // material output (`exp(-30 * 0.08) ≈ 0.08`, so 92% of the
    // pixel becomes fog). The gallery always passes ≥ 0 here, so
    // this branch is invisible to it.
    let skip_fog = in.material.w < -0.5;
    if !skip_fog {
        result = vec4<f32>(apply_fog(result.rgb, result.a, wp, ep), result.a);
    }
    return cover_backdrop(result, camera.screen.x);
}

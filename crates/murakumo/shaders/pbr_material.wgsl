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
    screen: vec4<f32>,     // x = coverage (sits in seimei's clip_min, unused here)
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

    out.uv = vertex.uv;
    out.color = instance.color * vertex.vertex_color;
    out.material = instance.material;
    out.layer2 = instance.layer2;
    out.params_lo = instance.params_lo;
    out.params_hi = instance.params_hi;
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

fn env_reflect(dir: vec3<f32>, t: f32) -> vec3<f32> {
    let up = dir.y * 0.5 + 0.5;
    let sky = mix(vec3<f32>(0.02, 0.03, 0.08), vec3<f32>(0.08, 0.12, 0.25), up);
    let star_uv = vec2<f32>(atan2(dir.x, dir.z) * 2.0, dir.y * 4.0);
    let star = step(0.98, simplex2d(star_uv * 20.0)) * 0.3;
    let ground = smoothstep(-0.1, -0.3, dir.y) * vec3<f32>(0.05, 0.04, 0.06);
    return sky + vec3<f32>(star) + ground;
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

/// Linear light → what the screen shows (tonemap + gamma).
fn to_display(color: vec3<f32>) -> vec3<f32> {
    return pow(aces_tonemap(color), vec3(1.0 / 2.2));
}

// A mid-grey backdrop, as shown on screen and as the linear light
// `to_display` maps to it.
const BACKDROP_DISPLAY: f32 = 0.5;
const BACKDROP_LINEAR: f32 = 0.1513;

/// Premultiplied output for a volume. Blending happens on display values, not
/// on light, so no (rgb, alpha) is right over every backdrop. This pair matches
/// `to_display(light + backdrop * (1 - alpha))` over black and over mid-grey.
fn resolve_volume(light: vec3<f32>, alpha: f32) -> vec4<f32> {
    let over_black = to_display(light);
    let over_grey = to_display(light + BACKDROP_LINEAR * (1.0 - alpha));
    let through = dot(over_grey - over_black, vec3(1.0 / 3.0)) / BACKDROP_DISPLAY;
    return vec4<f32>(over_black, clamp(1.0 - through, 0.0, 1.0));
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

/// What a volume returns for a ray that misses it.
fn empty_volume(n: vec3<f32>) -> MaterialResult {
    var r: MaterialResult;
    r.normal = n;
    r.is_emissive_only = true;
    r.is_premultiplied = true;
    return r;
}

/// Hide the backdrop at least in step with how bright the light looks. A
/// transparent window is composited on sRGB-encoded values: rgb gets encoded and
/// alpha doesn't, so without this, thin light adds up to white over a bright
/// desktop. rgb is untouched, so nothing changes over black.
fn cover_backdrop(color: vec4<f32>, coverage: f32) -> vec4<f32> {
    let brightest = clamp(max(color.r, max(color.g, color.b)), 0.0, 1.0);
    return vec4<f32>(color.rgb, max(color.a, pow(brightest, 1.0 / 2.2) * coverage));
}

/// Light the material and return a **premultiplied** display colour.
fn apply_pbr_lighting(
    mat: MaterialResult,
    world_pos: vec3<f32>,
    eye_pos: vec3<f32>,
) -> vec4<f32> {
    if mat.is_emissive_only {
        if mat.is_premultiplied { return resolve_volume(mat.emission, mat.alpha); }
        return vec4<f32>(to_display(mat.emission) * mat.alpha, mat.alpha);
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
    return vec4<f32>(to_display(color) * mat.alpha, mat.alpha);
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

/// Smooth hue-cycle color (h ∈ 0..1). Pastel: cosine-based, S≈0.5.
fn hue_color(h: f32) -> vec3<f32> {
    let phase = h * TAU;
    return 0.5 + 0.5 * vec3<f32>(cos(phase), cos(phase + 2.094), cos(phase + 4.189));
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

    let refl_dir = reflect(-view_dir, n);
    let env_col = env_reflect(refl_dir, t);
    let tint_col = hue_color(p_hue);
    let base_color = mix(vec3<f32>(0.15, 0.2, 0.3), tint_col * 0.5, p_tint);

    let streak_coord = n.x * 0.5 + n.y * 0.5;
    let streak_pos = fract(t * 0.08) * 3.0 - 1.0;
    let streak = exp(-pow(streak_coord - streak_pos, 2.0) * 400.0) * 0.3;

    let rim = pow(1.0 - n_dot_v, 6.0);

    r.albedo = base_color;
    r.emission = mix(base_color * (0.3 + caustic), env_col, fresnel)
               + vec3<f32>(streak)
               + tint_col * rim * 0.3;
    r.metallic = 0.1;
    r.roughness = 0.05;
    r.alpha = (0.15 + fresnel * 0.4) * (p_alpha * 1.6);
    r.normal = n;
    r.is_emissive_only = false;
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

    let edge = smoothstep(1.0, 0.6, dist);
    let rim = smoothstep(0.5, 1.0, dist) * smoothstep(1.0, 0.85, dist) * 2.0;
    let core = exp(-dist * 3.0) * p_core;

    let col1 = hue_color(p_hue);
    let col2 = hue_color(fract(p_hue + 0.18));
    let col3 = hue_color(fract(p_hue + 0.42));

    var color = mix(col1, col2, ring1) * combined;
    color += col3 * rim * 0.5;
    color += vec3<f32>(0.8, 0.9, 1.0) * core * 0.6;

    let noise_val = vnoise(uv * 5.0 + vec2<f32>(ts * 0.5, ts * 0.3));
    color += col2 * noise_val * 0.2 * edge;
    color *= p_bright;

    let alpha = edge * (combined * 0.6 + rim * 0.3 + core * 0.4);

    r.albedo = vec3(0.0);
    r.emission = color;
    r.metallic = 0.0;
    r.roughness = 0.3;
    r.alpha = clamp(alpha, 0.0, 1.0);
    r.normal = n;
    r.is_emissive_only = true;
    return r;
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

    let edge = smoothstep(0.0, 0.05, uv.x) * smoothstep(1.0, 0.95, uv.x)
             * smoothstep(0.0, 0.05, uv.y) * smoothstep(1.0, 0.95, uv.y);
    let lum = max(color.x, max(color.y, color.z));

    r.albedo = vec3(0.0);
    r.emission = color;
    r.metallic = 0.3;
    r.roughness = 0.5;
    r.alpha = clamp(lum * 2.0 + 0.15, 0.0, 1.0) * edge;
    r.normal = n;
    r.is_emissive_only = true;
    return r;
}

// ── 4: Water ──

fn wave_height(p: vec2<f32>, t: f32) -> f32 {
    var height = 0.0; var amp = 0.5; var freq = 3.0; var pos = p;
    for (var i = 0; i < 4; i++) {
        let w1 = sin(pos.x * freq + t * 1.3) * amp;
        let w2 = sin(pos.y * freq * 0.8 + t * 0.9 + 2.1) * amp * 0.7;
        let w3 = sin((pos.x + pos.y) * freq * 0.6 + t * 1.1 + 4.3) * amp * 0.5;
        height += w1 + w2 + w3;
        amp *= 0.5; freq *= 2.0;
        let c = cos(0.5); let s = sin(0.5);
        pos = vec2<f32>(pos.x * c - pos.y * s, pos.x * s + pos.y * c);
    }
    return height;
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

fn mat_water(wp: vec3<f32>, n: vec3<f32>, ep: vec3<f32>, t: f32) -> MaterialResult {
    var r: MaterialResult;
    // Tunable params
    let p_wave_amp  = max(mp(4u, 0u), 0.0);
    let p_wave_freq = max(mp(4u, 1u), 0.0);
    let p_speed     = max(mp(4u, 2u), 0.0);
    let p_depth     = max(mp(4u, 3u), 0.0);
    let p_caustic   = max(mp(4u, 4u), 0.0);

    let view_dir = normalize(ep - wp);
    let tt = t * 0.5 * p_speed;
    let is_flat = abs(n.y) > 0.9;

    // ── Wave coordinates ──
    var wave_p: vec2<f32>;
    if is_flat { wave_p = wp.xz * 0.6; } else { wave_p = n.xz * 2.0; }

    // ── Subtle wave normals ──
    let eps = 0.01;
    let height_p = wave_p * p_wave_freq;
    let height_amp = 0.25 * p_wave_amp;
    let h_c = wave_height(height_p, tt) * height_amp;
    let h_r = wave_height(height_p + vec2(eps, 0.0), tt) * height_amp;
    let h_u = wave_height(height_p + vec2(0.0, eps), tt) * height_amp;
    let wave_n = normalize(vec3<f32>((h_c - h_r) / eps * 0.12, 1.0, (h_c - h_u) / eps * 0.12));

    var perturbed_n: vec3<f32>;
    if is_flat { perturbed_n = wave_n; }
    else {
        let tng = normalize(cross(vec3(0.0, 1.0, 0.0), n));
        perturbed_n = normalize(tng * wave_n.x + n * wave_n.y + cross(n, tng) * wave_n.z);
    }

    let n_dot_v = max(dot(perturbed_n, view_dir), 0.0);
    let fresnel = pow(1.0 - n_dot_v, 5.0) * 0.65 + 0.04;

    // ── Depth ──
    var depth: f32;
    if is_flat {
        let pc = vec2<f32>(0.4, 0.2);
        let et = clamp(length(wp.xz - pc) / 1.4, 0.0, 1.0);
        depth = (1.0 - et) * (1.0 - et);
    } else { depth = 0.5; }
    let shore_depth = depth; // geometric depth — the edge fade must not move with the slider
    depth *= p_depth;

    // ── Bottom visible through water (eval rock beneath) ──
    let refr_off = perturbed_n.xz * 0.04 * depth;
    var bottom_coord: vec3<f32>;
    if is_flat {
        bottom_coord = normalize(vec3((wp.x + refr_off.x) * 0.3, (wp.z + refr_off.y) * 0.3, 0.5));
    } else { bottom_coord = n; }
    let bottom = eval_rock_unbumped(bottom_coord, 3.0);

    // Beer's law absorption: red absorbed first, blue least
    let absorption = exp(-depth * 3.0 * vec3<f32>(2.5, 0.8, 0.4));
    let bottom_seen = bottom.albedo * absorption;

    // Subtle caustics on the bottom
    let c_uv = wave_p * 2.0 + perturbed_n.xz * 0.06;
    let caustic = water_caustics(c_uv, tt) * 0.3 * max(1.0 - depth, 0.0) * p_caustic;
    let bottom_lit = bottom_seen + vec3(caustic * 0.08, caustic * 0.15, caustic * 0.2);

    // ── Sky reflection ──
    let refl_dir = reflect(-view_dir, perturbed_n);
    let sky_up = smoothstep(-0.1, 0.4, refl_dir.y);
    let sky = mix(vec3<f32>(0.06, 0.1, 0.18), vec3<f32>(0.18, 0.3, 0.5), sky_up);

    // ── Sun glint (sharp) ──
    let light_dir = normalize(vec3<f32>(0.5, 0.8, 0.6));
    let half_v = normalize(light_dir + view_dir);
    let spec = pow(max(dot(perturbed_n, half_v), 0.0), 512.0);
    let glint = vec3<f32>(1.0, 0.95, 0.88) * spec * 1.2;

    // ── Compose: fresnel blends bottom vs sky ──
    var color = mix(bottom_lit, sky, fresnel) + glint;

    // Deep center gets a blue-green tint (volume of water)
    let water_vol_tint = vec3<f32>(0.02, 0.06, 0.1) * depth;
    color += water_vol_tint;

    // ── Edge alpha ──
    var alpha = 0.92;
    if is_flat {
        let pc = vec2<f32>(0.4, 0.2);
        let ed = length(wp.xz - pc);
        alpha = smoothstep(1.4, 1.2, ed); // fade at pond edge
        alpha *= smoothstep(0.0, 0.1, shore_depth); // fade at very shallow shore
    }

    r.albedo = color;
    r.emission = glint;
    r.metallic = 0.0;
    r.roughness = 0.02;
    r.alpha = alpha;
    r.normal = perturbed_n;
    r.is_emissive_only = false;
    return r;
}

// ── 5: Fire ──

// Fire density field (3D volume)
fn fire_density(p: vec3<f32>, t: f32) -> f32 {
    // Shape first: noise01 below never exceeds 1, so wherever `shape` is at or
    // under the floor the density is exactly 0 and the 7 noise calls are waste.
    let density_floor = 0.08;
    let radial = length(vec2<f32>(p.x, p.z));
    let height = (p.y + 1.0) * 0.5;
    let vertical = smoothstep(-0.05, 0.15, height) * smoothstep(1.05, 0.5, height);
    if vertical <= density_floor { return 0.0; }

    // Boundary noise: distort the cone edge so it's ragged
    let edge_noise = simplex3d(vec3<f32>(p.x * 4.0, p.y * 2.0 - t * 3.0, p.z * 4.0)) * 0.2
                   + simplex3d(vec3<f32>(p.x * 8.0, p.y * 4.0 - t * 5.0, p.z * 8.0)) * 0.1;
    // Kept positive: a negative radius flips the smoothstep below to 1 and leaves
    // stray flames far outside the tip.
    let cone_radius = max(mix(0.55, 0.05, height * height) + edge_noise, 0.001);
    let shape = smoothstep(cone_radius, cone_radius * 0.15, radial) * vertical;
    if shape <= density_floor { return 0.0; }

    // Fire rises: scroll Y upward
    let scroll = vec3<f32>(p.x, p.y - t * 1.8, p.z);

    // Strong turbulence warp — break up the shape
    let warp = vec3<f32>(
        simplex3d(scroll * 2.5 + vec3<f32>(t * 0.4, 0.0, 3.7)),
        simplex3d(scroll * 2.0 + vec3<f32>(0.0, t * 0.25, 7.1)),
        simplex3d(scroll * 2.5 + vec3<f32>(5.2, t * 0.35, 0.0))
    );
    let warped = scroll + warp * 0.5;

    // FBM noise (4 octaves for detail)
    let n1 = simplex3d(warped * 2.0) * 0.45;
    let n2 = simplex3d(warped * 4.5 + vec3<f32>(5.2, 1.3, 2.8)) * 0.25;
    let n3 = simplex3d(warped * 9.0 + vec3<f32>(1.7, 9.2, 4.1)) * 0.15;
    let n4 = simplex3d(warped * 18.0 + vec3<f32>(3.1, 6.4, 8.7)) * 0.08;
    let noise = n1 + n2 + n3 + n4;

    return max((noise * 0.5 + 0.5) * shape - density_floor, 0.0) * 3.0;
}

fn mat_fire(wp: vec3<f32>, n: vec3<f32>, ep: vec3<f32>, t: f32) -> MaterialResult {
    var r: MaterialResult;
    // Tunable params
    let p_height_s   = max(mp(5u, 0u), 0.1);
    let p_density_s  = max(mp(5u, 1u), 0.0);
    let p_speed      = max(mp(5u, 2u), 0.0);
    let p_heat       = max(mp(5u, 3u), 0.0);
    let p_blue_core  = clamp(mp(5u, 4u), 0.0, 1.0);
    let p_brightness = max(mp(5u, 5u), 0.0);
    let p_hue        = mp(5u, 6u);
    let p_white_hot  = clamp(mp(5u, 7u), 0.0, 1.0);
    let ts = t * p_speed;

    // Hue-driven fire palette: dark glow → main hue → near-white at peak
    let main_col = hue_sat(p_hue);
    let bright_col = mix(main_col, vec3<f32>(1.0), p_white_hot);
    let warm_col   = main_col * 0.7;
    let glow_col   = main_col * 0.25;

    let view_dir = normalize(wp - ep);
    let span = march_span(ep, view_dir, 1.0);
    if span.y <= span.x { return empty_volume(n); }
    let t_near = span.x;
    let t_far = span.y;
    let march_dist = t_far - t_near;

    let steps = 40;
    let step_size = march_dist / f32(steps);
    var transmittance = 1.0;
    var accum_color = vec3<f32>(0.0);

    for (var i = 0; i < 40; i++) {
        let ray_t = t_near + (f32(i) + 0.5) * step_size;
        // Compress/extend the volume vertically based on height param
        let local_pos = (ep + view_dir * ray_t) / vec3<f32>(1.0, p_height_s, 1.0);

        let d = fire_density(local_pos, ts) * p_density_s;
        if d > 0.001 {
            let height = (local_pos.y + 1.0) * 0.5;

            let temp = d * (1.0 - height * 0.4) * p_heat;
            var fire_col: vec3<f32>;
            if temp > 0.8 {
                fire_col = mix(main_col, bright_col, clamp((temp - 0.8) / 0.4, 0.0, 1.0));
            } else if temp > 0.5 {
                fire_col = mix(warm_col, main_col, (temp - 0.5) / 0.3);
            } else if temp > 0.2 {
                fire_col = mix(glow_col, warm_col, (temp - 0.2) / 0.3);
            } else {
                fire_col = mix(vec3<f32>(0.0), glow_col, temp / 0.2);
            }

            // Blue core: contrasting hot center near base (kept as a separate look,
            // independent of hue — set Blue Core = 0 for a pure single-color flame).
            let blue_zone = smoothstep(0.3, 0.0, height) * smoothstep(0.3, 0.9, d);
            fire_col = mix(fire_col, vec3<f32>(0.3, 0.5, 1.5), blue_zone * p_blue_core);

            let extinct = d * 8.0 * step_size;
            accum_color += fire_col * d * step_size * transmittance * 5.0 * p_brightness;
            transmittance *= exp(-extinct);
        }
        if transmittance < 0.02 { break; }
    }

    let flicker = 0.88 + 0.12 * sin(ts * 15.0) * sin(ts * 9.3 + 1.7);
    accum_color *= flicker;

    r.albedo = vec3(0.0);
    r.emission = accum_color;
    r.metallic = 0.0;
    r.roughness = 0.8;
    r.alpha = clamp((1.0 - transmittance) * 1.2, 0.0, 1.0);
    r.normal = n;
    r.is_emissive_only = true;
    r.is_premultiplied = true;
    return r;
}

// ── 6: Smoke ──

fn smoke_density(p: vec3<f32>, t: f32) -> f32 {
    // Shape first — see fire_density
    let density_floor = 0.1;
    let radial = length(vec2<f32>(p.x, p.z));
    let shape = smoothstep(0.8, 0.2, radial) * smoothstep(0.0, 0.15, p.y) * smoothstep(1.0, 0.7, p.y);
    if shape <= density_floor { return 0.0; }

    let warp = vec3<f32>(
        simplex3d(p * 1.5 + vec3<f32>(t * 0.1, 0.0, 3.7)),
        simplex3d(p * 1.5 + vec3<f32>(0.0, t * 0.08, 7.3)),
        simplex3d(p * 1.5 + vec3<f32>(5.2, t * 0.12, 0.0))
    );
    let warped = p + warp * 0.4;
    let scroll = vec3<f32>(warped.x, warped.y - t * 0.6, warped.z);
    let nn = simplex3d_fbm(scroll * 2.5, 4) * 0.5 + 0.5;
    return max(nn * shape - density_floor, 0.0) * 1.5;
}

fn mat_smoke(wp: vec3<f32>, n: vec3<f32>, ep: vec3<f32>, t: f32) -> MaterialResult {
    var r: MaterialResult;
    // Tunable params
    let p_density_s  = max(mp(6u, 0u), 0.0);
    let p_speed      = max(mp(6u, 1u), 0.0);
    let p_brightness = max(mp(6u, 2u), 0.0);
    let p_detail     = max(mp(6u, 3u), 0.1);
    let tt = t * 0.5 * p_speed;

    // Ray-sphere intersection in world space for volumetric march
    let view_dir = normalize(wp - ep);

    let span = march_span(ep, view_dir, 1.0);
    if span.y <= span.x { return empty_volume(n); }
    let t_near = span.x;
    let t_far = span.y;
    let march_dist = t_far - t_near;

    let steps = 32;
    let step_size = march_dist / f32(steps);
    var transmittance = 1.0;
    var accum_color = vec3<f32>(0.0);
    let absorption = 5.0;
    let light_dir = normalize(vec3<f32>(0.3, 1.0, 0.5));
    let base_col = vec3<f32>(0.12, 0.13, 0.18);
    let scatter_col = vec3<f32>(0.22, 0.25, 0.35);
    let highlight_col = vec3<f32>(0.45, 0.48, 0.6);

    for (var i = 0; i < 32; i++) {
        let ray_t = t_near + (f32(i) + 0.5) * step_size;
        let local_pos = ep + view_dir * ray_t;

        let d = smoke_density(local_pos * p_detail, tt) * p_density_s;
        if d > 0.001 {
            let extinct = d * absorption * step_size;
            let tr_step = exp(-extinct);

            let ls1 = smoke_density((local_pos + light_dir * 0.12) * p_detail, tt) * p_density_s;
            let ls2 = smoke_density((local_pos + light_dir * 0.25) * p_detail, tt) * p_density_s;
            let light_atten = exp(-(ls1 + ls2 * 0.5) * 2.5);

            let lit_color = mix(base_col, mix(scatter_col, highlight_col, light_atten), light_atten * 0.8);
            accum_color += lit_color * d * step_size * transmittance * 4.0 * p_brightness;
            transmittance *= tr_step;
        }
        if transmittance < 0.02 { break; }
    }

    let alpha = (1.0 - transmittance) * 0.95;

    r.albedo = vec3(0.0);
    r.emission = accum_color;
    r.metallic = 0.0;
    r.roughness = 0.9;
    r.alpha = clamp(alpha, 0.0, 1.0);
    r.normal = n;
    r.is_emissive_only = true;
    r.is_premultiplied = true;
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
    let vert_mask = smoothstep(0.0, 0.15, y) * smoothstep(1.0, 0.7, y);

    var intensity = 0.0; var cmix = 0.0;
    let b1c = 0.5 + aurora_band(x, tt, 3.0, 0.0, 1.0, 0.18);
    let b1d = abs(y - b1c); let b1w = 0.18 + aurora_n1d(x * 3.0 + tt * 0.4) * 0.10;
    let b1 = smoothstep(b1w, 0.0, b1d); intensity += b1 * 0.8; cmix += b1 * 0.3;
    let b2c = 0.45 + aurora_band(x, tt, 4.5, 2.1, 0.7, 0.15);
    let b2d = abs(y - b2c); let b2w = 0.14 + aurora_n1d(x * 4.0 + tt * 0.6 + 3.0) * 0.08;
    let b2 = smoothstep(b2w, 0.0, b2d); intensity += b2 * 0.6; cmix += b2 * 0.7;
    let b3c = 0.55 + aurora_band(x, tt, 6.0, 4.5, 1.3, 0.12);
    let b3d = abs(y - b3c); let b3w = 0.08 + aurora_n1d(x * 5.0 + tt * 0.8 + 7.0) * 0.05;
    let b3 = smoothstep(b3w, 0.0, b3d); intensity += b3 * 0.9; cmix += b3 * 0.5;
    let b4c = 0.48 + aurora_band(x, tt, 2.0, 1.3, 0.5, 0.20);
    let b4d = abs(y - b4c); let b4w = 0.25 + aurora_n1d(x * 2.0 + tt * 0.2 + 5.0) * 0.12;
    let b4 = smoothstep(b4w, 0.0, b4d); intensity += b4 * 0.4; cmix += b4 * 0.9;
    let b5c = 0.42 + aurora_band(x, tt, 2.5, 3.7, 0.8, 0.16);
    let b5d = abs(y - b5c); let b5w = 0.20 + aurora_n1d(x * 2.5 + tt * 0.3 + 9.0) * 0.08;
    let b5 = smoothstep(b5w, 0.0, b5d); intensity += b5 * 0.3; cmix += b5 * 0.6;

    cmix = clamp(cmix / max(intensity, 0.001), 0.0, 1.0);
    let shimmer = vnoise(vec2<f32>(x * 20.0 + tt * 2.0, y * 30.0 + tt * 0.5));
    intensity *= 0.85 + shimmer * 0.15;
    let ray = 0.7 + 0.3 * sin(x * 40.0 + tt * 0.3) * sin(x * 17.0 - tt * 0.7);
    intensity *= ray;

    let col1 = hue_color(p_hue);
    let col2 = hue_color(fract(p_hue + 0.33));
    let col3 = hue_color(fract(p_hue + 0.66));
    let pos_shift = sin(x * 5.0 * p_bands + tt * 0.3) * 0.3 + 0.5;
    let final_t = mix(cmix, pos_shift, 0.4);
    var aurora_col = mix(col1, col2, final_t);
    aurora_col = mix(aurora_col, col3, smoothstep(0.6, 1.0, intensity) * 0.25);
    aurora_col += vec3<f32>(pow(max(intensity, 0.0), 0.5) * 0.35);
    aurora_col *= 2.0 * p_intensity;

    let glow = pow(max(intensity, 0.0), 0.6);
    let h_fade = smoothstep(0.0, 0.05, x) * smoothstep(1.0, 0.95, x);
    let alpha = clamp(glow * vert_mask * h_fade, 0.0, 1.0);

    r.albedo = vec3(0.0);
    r.emission = aurora_col * glow;
    r.metallic = 0.0;
    r.roughness = 0.4;
    r.alpha = alpha;
    r.normal = n;
    r.is_emissive_only = true;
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
    color = clamp(color, vec3<f32>(0.0), vec3<f32>(5.0));
    let alpha = 0.7 * (0.5 + 0.5 * scan_mask) * flicker;

    r.albedo = vec3(0.0);
    r.emission = color;
    r.metallic = 0.5;
    r.roughness = 0.2;
    r.alpha = alpha;
    r.normal = n;
    r.is_emissive_only = true;
    return r;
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
    let env = env_reflect(refl_dir, t);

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
    let env = env_reflect(refl_dir, t) * 1.5;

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
    color *= flicker * p_bright;

    let lum = dot(color, vec3<f32>(0.2126, 0.7152, 0.0722));

    r.albedo = vec3(0.0);
    r.emission = color;
    r.metallic = 0.0;
    r.roughness = 0.1;
    r.alpha = clamp(lum, 0.0, 1.0);
    r.normal = n;
    r.is_emissive_only = true;
    return r;
}

// ── 12: Shield ──

fn hex_distance(p: vec2<f32>, scale: f32) -> vec2<f32> {
    let s = vec2<f32>(1.0, 1.7320508); let ps = p * scale; let half_s = s * 0.5;
    let a = ps - s * floor(ps / s + 0.5); let b = ps - half_s - s * floor((ps - half_s) / s + 0.5);
    let da = abs(a); let db = abs(b);
    let d_a = max(da.x * 1.5 + da.y * s.y, da.y * s.y * 2.0);
    let d_b = max(db.x * 1.5 + db.y * s.y, db.y * s.y * 2.0);
    return vec2<f32>(min(d_a, d_b), min(length(a), length(b)));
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

    let sphere_uv = vec2<f32>(atan2(n.x, n.z) / TAU + 0.5, n.y * 0.5 + 0.5);
    let hex = hex_distance(sphere_uv, p_density);
    let edge_glow = 1.0 - smoothstep(0.42, 0.5, hex.x);
    let pulse = sin(ts * 2.0 + sphere_uv.y * 12.0) * 0.5 + 0.5;
    let pulse_glow = edge_glow * (0.3 + 0.7 * pulse) * p_glow;

    let fresnel = pow(1.0 - n_dot_v, 3.0);
    let cell_id = floor(sphere_uv * p_density);
    let ch = hash21(cell_id);
    let cell_flicker = smoothstep(0.7, 1.0, sin(ts * 3.0 + ch * TAU) * 0.5 + 0.5) * 0.3;

    let hit_phase = fract(ts * 0.3);
    let hit_n = vec2<f32>(sin(ts * 0.7) * 0.3, cos(ts * 0.5) * 0.3);
    let hit_dist = length(n.xy - hit_n);
    let ripple_r = hit_phase * 0.8;
    let ripple = (1.0 - smoothstep(0.0, 0.1, abs(hit_dist - ripple_r))) * (1.0 - hit_phase) * 1.5 * p_ripple;

    let base_col = hue_color(p_hue);
    let energy = pulse_glow + fresnel * 1.5 + ripple + cell_flicker;

    let shield_refl_dir = reflect(-view_dir, n);
    let shield_env = env_reflect(shield_refl_dir, t);

    r.albedo = vec3(0.0);
    r.emission = base_col * energy + shield_env * edge_glow * 0.2;
    r.metallic = 0.3;
    r.roughness = 0.2;
    r.alpha = clamp((edge_glow * 0.4 + fresnel * 0.5 + ripple * 0.6 + cell_flicker) * 0.8, 0.0, 1.0);
    r.normal = n;
    r.is_emissive_only = true;
    return r;
}

// ── 13: Dissolve ──

fn warped_fbm(p: vec2<f32>, t: f32) -> f32 {
    let q = vec2<f32>(fbm5(p), fbm5(p + vec2<f32>(5.2, 1.3)));
    let rr = vec2<f32>(fbm5(p + 4.0 * q + vec2<f32>(1.7 + t * 0.1, 9.2)), fbm5(p + 4.0 * q + vec2<f32>(8.3, 2.8 + t * 0.12)));
    return fbm5(p + 4.0 * rr);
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
    let noise_uv = uv * 4.0;
    let noise_val = warped_fbm(noise_uv, t);
    let dir = normalize(vec2<f32>(1.0, 0.5));
    let dir_bias = dot(uv - 0.5, dir) * 0.5 + 0.5;
    let biased = noise_val * 0.6 + dir_bias * 0.4;
    let threshold = progress;
    let dist_to_edge = biased - threshold;

    if dist_to_edge < 0.0 {
        r.albedo = vec3(0.0);
        r.emission = vec3(0.0);
        r.metallic = 0.0;
        r.roughness = 0.5;
        r.alpha = 0.0;
        r.normal = n;
        r.is_emissive_only = true;
        return r;
    }

    let edge_width = p_edge_w;
    let edge_zone = smoothstep(0.0, edge_width, dist_to_edge);
    let edge_intensity = 1.0 - edge_zone;

    let edge_col = hue_color(p_hue);
    let hot_core = vec3<f32>(1.0, 1.0, 0.8);
    let glow_color = mix(hot_core, edge_col, smoothstep(0.0, 0.6, edge_intensity * edge_width * 20.0));
    let glow_brightness = edge_intensity * (p_edge_glow + sin(t * 10.0 + noise_val * 20.0) * 0.3);

    let base_color = vec3<f32>(0.8, 0.85, 0.9);
    let surface_detail = vnoise(uv * 20.0 + t * 0.5) * 0.1;
    let surface = base_color + surface_detail;

    let ember_noise = vnoise(uv * 40.0 + vec2<f32>(t * 2.0, t * 1.5));
    let ember = smoothstep(0.85, 0.95, ember_noise) * edge_intensity * 1.5;

    r.albedo = surface * edge_zone;
    r.emission = glow_color * glow_brightness * edge_intensity + edge_col * ember;
    r.metallic = 0.0;
    r.roughness = 0.5;
    r.alpha = 1.0;
    r.normal = n;
    r.is_emissive_only = false;
    return r;
}

// ── 15: Lightning ──

fn lightning_offset(y: f32, seed: f32, ts: f32) -> f32 {
    var offset = 0.0; var amp = 0.2; var freq = 2.0;
    for (var i = 0; i < 6; i++) {
        let phase = hash11(seed * 7.13 + f32(i) * 3.7 + ts) * TAU;
        offset += sin(y * freq * PI + phase) * amp; amp *= 0.6; freq *= 1.9;
    }
    let jitter_seed = floor(y * 16.0);
    let jitter = (hash11(jitter_seed * 13.7 + seed + ts) - 0.5) * 0.06;
    return offset + jitter;
}

fn arc_brightness(p: vec2<f32>, s_y: f32, e_y: f32, seed: f32, ts: f32, thick: f32, xc: f32) -> f32 {
    let y_norm = (p.y - s_y) / (e_y - s_y);
    if y_norm < 0.0 || y_norm > 1.0 { return 0.0; }
    let arc_x = xc + lightning_offset(y_norm, seed, ts);
    let d = abs(p.x - arc_x);
    let core = exp(-d * d / (thick * thick * 0.3)) * 1.5;
    let glow = exp(-d * d / (thick * thick * 4.0)) * 0.6;
    let outer = exp(-d * d / (thick * thick * 16.0)) * 0.2;
    let end_fade = smoothstep(0.0, 0.05, y_norm) * smoothstep(1.0, 0.95, y_norm);
    return (core + glow + outer) * end_fade;
}

// 3D arc sample: distance from sample point p (object-local) to a vertical
// arc whose axis is at (xc, zc), with x/z perturbation along the y axis.
// `y_extent` is half the active vertical range (e.g. 0.85 = arcs in y ∈ [-0.85, 0.85]).
fn arc_brightness_3d(p: vec3<f32>, seed: f32, ts: f32, thick: f32, xc: f32, zc: f32, y_extent: f32, glow: f32) -> f32 {
    let y_norm = (p.y + y_extent) / (2.0 * y_extent);
    if y_norm < 0.0 || y_norm > 1.0 { return 0.0; }
    let ox = lightning_offset(y_norm, seed, ts);
    let oz = lightning_offset(y_norm, seed * 1.71 + 3.3, ts);
    let dx = p.x - xc - ox;
    let dz = p.z - zc - oz;
    let d2 = dx * dx + dz * dz;
    let core = exp(-d2 / (thick * thick * 0.25)) * 1.4;
    let g    = exp(-d2 / (thick * thick * 3.0))  * glow;
    let end_fade = smoothstep(0.0, 0.18, y_norm) * smoothstep(1.0, 0.82, y_norm);
    return (core + g) * end_fade;
}

fn mat_lightning(wp: vec3<f32>, n: vec3<f32>, ep: vec3<f32>, t: f32) -> MaterialResult {
    var r: MaterialResult;

    // ── Tunable params (kind = 14) ──
    let p_thick      = mp(14u, 0u);
    let p_glow       = mp(14u, 1u);
    let p_arc_count  = clamp(mp(14u, 2u), 1.0, 6.0);
    let p_branch     = mp(14u, 3u);
    let p_y_range    = clamp(mp(14u, 4u), 0.3, 1.0);
    let p_speed      = max(mp(14u, 5u), 0.05);
    let p_hue        = clamp(mp(14u, 6u), 0.0, 1.0);
    let p_brightness = max(mp(14u, 7u), 0.0);

    let arc_n = i32(p_arc_count + 0.5);

    let view_dir = normalize(wp - ep);
    let span = march_span(ep, view_dir, 1.0);
    if span.y <= span.x { return empty_volume(n); }
    let t_near = span.x;
    let t_far = span.y;
    let march_dist = t_far - t_near;

    let tt = t * p_speed;
    let ts = floor(tt * 4.0) * 0.1;

    // 軸位置をシード生成 (最大 6 本だが arc_n まで使用)
    var arc_xc: array<f32, 6>;
    var arc_zc: array<f32, 6>;
    var arc_seed: array<f32, 6>;
    for (var i = 0; i < 6; i++) {
        let s = f32(i) * 17.31 + 5.7;
        arc_seed[i] = s;
        arc_xc[i] = (hash11(s + 0.1) - 0.5) * 0.55;
        arc_zc[i] = (hash11(s + 0.27) - 0.5) * 0.55;
    }

    let steps = 40;
    let step_size = march_dist / f32(steps);
    var transmittance = 1.0;
    var accum = vec3<f32>(0.0);

    for (var i = 0; i < 40; i++) {
        let ray_t = t_near + (f32(i) + 0.5) * step_size;
        let p = ep + view_dir * ray_t;

        var total = 0.0;
        for (var a = 0; a < 6; a++) {
            if a >= arc_n { break; }
            total += arc_brightness_3d(p, arc_seed[a], ts, p_thick, arc_xc[a], arc_zc[a], p_y_range, p_glow);
            // 分岐 (枝)
            for (var bi = 0; bi < 2; bi++) {
                let bs = arc_seed[a] + f32(bi) * 23.17;
                let bc = hash11(bs + ts * 3.0);
                if bc < p_branch {
                    let by = (hash11(bs + 1.0 + ts) - 0.5) * (p_y_range * 1.4);
                    let by_norm = (by + p_y_range) / (2.0 * p_y_range);
                    if by_norm > 0.1 && by_norm < 0.9 {
                        let bx = arc_xc[a] + lightning_offset(by_norm, arc_seed[a], ts);
                        let bz = arc_zc[a] + lightning_offset(by_norm, arc_seed[a] * 1.71 + 3.3, ts);
                        let dx = p.x - bx;
                        let dy = p.y - by;
                        let dz = p.z - bz;
                        let bd2 = dx * dx + dy * dy * 0.6 + dz * dz;
                        total += exp(-bd2 / (p_thick * p_thick * 1.2)) * 0.5;
                    }
                }
            }
        }

        if total > 0.001 {
            // Hue: 0 = warm violet, 0.5 = blue, 1 = teal cyan
            let col_a = vec3<f32>(0.7, 0.3, 1.0);   // hue=0
            let col_b = vec3<f32>(0.35, 0.55, 1.0); // hue=0.5
            let col_c = vec3<f32>(0.4, 1.0, 0.95);  // hue=1
            var base_col: vec3<f32>;
            if p_hue < 0.5 {
                base_col = mix(col_a, col_b, p_hue * 2.0);
            } else {
                base_col = mix(col_b, col_c, (p_hue - 0.5) * 2.0);
            }
            let white_mix = smoothstep(0.6, 2.5, total);
            let core_col = mix(base_col, vec3<f32>(1.0), white_mix);

            let extinct = total * 8.0 * step_size;
            accum += core_col * total * step_size * transmittance * (5.0 * p_brightness);
            transmittance *= exp(-extinct);
        }
        if transmittance < 0.02 { break; }
    }

    let flicker = 0.8 + 0.2 * sin(tt * 30.0) * sin(tt * 17.0 + 1.3);
    accum *= flicker;

    r.albedo = vec3(0.0);
    r.emission = accum;
    r.metallic = 0.0;
    r.roughness = 0.3;
    r.alpha = clamp((1.0 - transmittance) * 1.5, 0.0, 1.0);
    r.normal = n;
    r.is_emissive_only = true;
    r.is_premultiplied = true;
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

fn eval_rock(n: vec3<f32>, scale: f32) -> RockSurface {
    var rs = eval_rock_unbumped(n, scale);
    rs.normal = normalize(n + rock_bump(n, scale));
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
    r.emission = vec3(0.0);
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
        simplex3d(n * 1.5 + vec3(tt, 0.0, 3.7)) * 0.25,
        simplex3d(n * 1.5 + vec3(0.0, tt * 0.8, 7.1)) * 0.25,
        simplex3d(n * 1.5 + vec3(5.2, tt * 0.6, 0.0)) * 0.25
    );
    let p = n * 2.5 * p_crack + flow_warp;

    let v1 = voronoi3d(p);
    let v2 = voronoi3d(p * 2.0 + vec3(5.0));

    let edge1 = v1.y - v1.x;
    let edge2 = v2.y - v2.x;
    let crack = smoothstep(0.14, 0.02, edge1) * 0.7 + smoothstep(0.12, 0.02, edge2) * 0.3;

    let pulse = sin(n.x * 3.0 + n.y * 5.0 + t * 0.4) * 0.25 + 0.75;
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

    let p = n * 5.0 * p_frost;
    let frost = simplex3d(p + vec3<f32>(t * 0.02)) * 0.5 + 0.5;
    let frost2 = simplex3d(p * 3.0 + vec3<f32>(3.7, 1.2, 8.4)) * 0.5 + 0.5;
    let frost_pattern = frost * 0.6 + frost2 * 0.4;

    let sss = pow(1.0 - n_dot_v, 2.0) * 0.4 * p_sss;
    let tint = hue_color(p_hue);
    let sss_color = tint * sss;

    let cool = mix(vec3<f32>(0.7, 0.85, 0.95), vec3<f32>(0.9, 0.95, 1.0), frost_pattern);
    let base = mix(cool, mix(cool, tint, 0.5), 0.4);

    r.albedo = base;
    r.emission = sss_color;
    r.metallic = 0.1;
    r.roughness = mix(p_rough * 0.4, p_rough, frost_pattern);
    r.alpha = 1.0;
    r.normal = n;
    r.is_emissive_only = false;
    return r;
}

// ── 17: Cloud (volumetric) ──

fn cloud_density(p: vec3<f32>, t: f32) -> f32 {
    // Shape first — see fire_density
    let density_floor = 0.2;
    let shape = smoothstep(1.0, 0.3, length(p));
    if shape <= density_floor { return 0.0; }

    let wind = vec3<f32>(t * 0.1, 0.0, t * 0.05);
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

fn explosion_density(p: vec3<f32>, t: f32) -> vec2<f32> {
    // Looping explosion: expand then fade
    let phase = fract(t * 0.25);
    let expand = 0.15 + phase * 0.8;
    let fade = smoothstep(0.9, 1.0, phase);

    // Shape first — see fire_density. `noise` below peaks at 0.93 + 0.5.
    let density_floor = 0.08;
    let noise_max = 1.43;
    let radial = length(p);
    let shell = smoothstep(expand + 0.15, expand * 0.3, radial)
              * (1.0 - fade);
    if shell * noise_max <= density_floor { return vec2(0.0); }

    // Scale position by expansion
    let pp = p / max(expand, 0.01);

    // Heavy turbulence — explosions are chaotic
    let warp = vec3<f32>(
        simplex3d(pp * 1.8 + vec3(t * 0.6, 0.0, 3.7)),
        simplex3d(pp * 1.8 + vec3(0.0, t * 0.5, 7.1)),
        simplex3d(pp * 1.8 + vec3(5.2, t * 0.4, 0.0))
    );
    let warped = pp + warp * 0.6;

    // FBM noise
    let n1 = simplex3d(warped * 1.5) * 0.5;
    let n2 = simplex3d(warped * 3.0 + vec3(5.2, 1.3, 2.8)) * 0.25;
    let n3 = simplex3d(warped * 6.0 + vec3(1.7, 9.2, 4.1)) * 0.12;
    let n4 = simplex3d(warped * 12.0) * 0.06;
    let noise = n1 + n2 + n3 + n4 + 0.5;

    let density = max(noise * shell - density_floor, 0.0) * 3.0;

    // Temperature: hot core, cool edges, cools over time
    let core_heat = exp(-radial * radial / (expand * expand) * 2.0);
    let temp = core_heat * (1.0 - phase * 0.7) * noise;

    return vec2(density, temp);
}

fn mat_explosion(wp: vec3<f32>, n: vec3<f32>, ep: vec3<f32>, t: f32) -> MaterialResult {
    var r: MaterialResult;
    // Tunable params
    let p_force = max(mp(18u, 0u), 0.1);
    let p_heat  = max(mp(18u, 1u), 0.0);
    let p_speed = max(mp(18u, 2u), 0.0);
    let p_smoke = clamp(mp(18u, 3u), 0.0, 2.0);
    let ts = t * p_speed;

    let view_dir = normalize(wp - ep);
    let span = march_span(ep, view_dir, 1.0);
    if span.y <= span.x { return empty_volume(n); }
    let t_near = span.x;
    let t_far = span.y;
    let steps = 40;
    let step_size = (t_far - t_near) / f32(steps);
    var transmittance = 1.0;
    var accum = vec3<f32>(0.0);

    for (var i = 0; i < 40; i++) {
        let ray_t = t_near + (f32(i) + 0.5) * step_size;
        let local = (ep + view_dir * ray_t) / p_force;
        let dt = explosion_density(local, ts);
        let d = dt.x;
        let temp = dt.y * p_heat;
        if d > 0.001 {
            var col: vec3<f32>;
            if temp > 0.8 { col = mix(vec3(1.0, 0.85, 0.3), vec3(1.0, 0.98, 0.9), clamp((temp - 0.8) / 0.3, 0.0, 1.0)); }
            else if temp > 0.5 { col = mix(vec3(1.0, 0.4, 0.0), vec3(1.0, 0.85, 0.3), (temp - 0.5) / 0.3); }
            else if temp > 0.2 { col = mix(vec3(0.6, 0.08, 0.0), vec3(1.0, 0.4, 0.0), (temp - 0.2) / 0.3); }
            else {
                // Cool = dark smoke
                col = mix(vec3(0.03, 0.02, 0.02) * p_smoke, vec3(0.6, 0.08, 0.0), temp / 0.2);
            }

            accum += col * d * step_size * transmittance * 5.0;
            transmittance *= exp(-d * 7.0 * step_size);
        }
        if transmittance < 0.02 { break; }
    }

    let flicker = 0.9 + 0.1 * sin(ts * 20.0) * sin(ts * 13.0 + 2.1);
    accum *= flicker;

    r.albedo = vec3(0.0);
    r.emission = accum;
    r.metallic = 0.0;
    r.roughness = 0.8;
    r.alpha = clamp((1.0 - transmittance) * 1.1, 0.0, 1.0);
    r.normal = n;
    r.is_emissive_only = true;
    r.is_premultiplied = true;
    return r;
}

// ── 19: Tornado (volumetric) ──

fn tornado_density(p: vec3<f32>, t: f32) -> f32 {
    let height = (p.y + 1.0) * 0.5; // 0=bottom, 1=top
    let radial = length(vec2(p.x, p.z));
    let angle_val = atan2(p.z, p.x);

    // Funnel: wide at bottom (ground), narrow at top (cloud)
    let funnel_r = mix(0.6, 0.06, pow(height, 1.5));

    // Spiraling twist — increases with height
    let twist_speed = t * 4.0;
    let twist = angle_val + twist_speed + height * 12.0;

    // Multiple spiral arms with noise
    let arm1 = sin(twist * 2.0) * 0.5 + 0.5;
    let arm2 = sin(twist * 3.0 + 2.0) * 0.5 + 0.5;
    let spiral = max(arm1, arm2);

    // Distance from funnel wall
    let wall_dist = abs(radial - funnel_r);
    let wall_thick = 0.08 + spiral * 0.12;
    let wall = exp(-wall_dist * wall_dist / (wall_thick * wall_thick));

    // Inner debris/dust
    let inner = smoothstep(funnel_r, funnel_r * 0.2, radial) * 0.3;

    // Rising debris noise
    let debris = simplex3d(vec3(p.x * 5.0, p.y * 3.0 - t * 3.0, p.z * 5.0)) * 0.5 + 0.5;
    let debris2 = simplex3d(vec3(p.x * 10.0, p.y * 6.0 - t * 5.0, p.z * 10.0)) * 0.3;

    // Edge noise to break up the shape
    let edge_noise = simplex3d(vec3(p.x * 3.0, p.y * 2.0 - t * 2.0, p.z * 3.0)) * 0.15;

    let shape = smoothstep(-0.05, 0.08, height) * smoothstep(1.05, 0.85, height);
    let density = (wall + inner) * (debris + 0.4 + debris2) * shape;

    return max(density + edge_noise - 0.1, 0.0) * 2.0;
}

fn mat_tornado(wp: vec3<f32>, n: vec3<f32>, ep: vec3<f32>, t: f32) -> MaterialResult {
    var r: MaterialResult;
    // Tunable params
    let p_speed      = max(mp(19u, 0u), 0.0);
    let p_density_s  = max(mp(19u, 1u), 0.0);
    let p_twist      = max(mp(19u, 2u), 0.1);
    let p_brightness = max(mp(19u, 3u), 0.0);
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
    let light_dir = normalize(vec3<f32>(0.3, 1.0, 0.5));
    let dust_col = vec3<f32>(0.35, 0.3, 0.25);
    let dark_col = vec3<f32>(0.15, 0.12, 0.1);

    for (var i = 0; i < 32; i++) {
        let ray_t = t_near + (f32(i) + 0.5) * step_size;
        var local = ep + view_dir * ray_t;
        // Twist horizontally to vary spiral tightness
        let twist_a = local.y * p_twist * 1.5;
        let cs = cos(twist_a); let sn = sin(twist_a);
        local = vec3<f32>(local.x * cs - local.z * sn, local.y, local.x * sn + local.z * cs);

        let d = tornado_density(local, ts) * p_density_s;
        if d > 0.001 {
            let ls = tornado_density(local + light_dir * 0.12, ts) * p_density_s;
            let light_atten = exp(-ls * 2.0);
            let lit = mix(dark_col, dust_col, light_atten);
            accum += lit * d * step_size * transmittance * 4.0 * p_brightness;
            transmittance *= exp(-d * 5.0 * step_size);
        }
        if transmittance < 0.02 { break; }
    }

    r.albedo = vec3(0.0);
    r.emission = accum;
    r.metallic = 0.0;
    r.roughness = 0.7;
    r.alpha = clamp((1.0 - transmittance) * 1.0, 0.0, 1.0);
    r.normal = n;
    r.is_emissive_only = true;
    r.is_premultiplied = true;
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

        let core = exp(-(dy_i * dy_i) / (p_thickness * p_thickness * 0.5));
        let glow = exp(-(dy_i * dy_i) / (p_thickness * p_thickness * 4.0)) * 0.35;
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
    return r;
}

// ── 24: Blood — spraying / spurting droplets (volumetric) ──
//
// Particles emanate from origin in a cone of `spread` half-angle, with
// velocity `speed` and gravity pulling them down. Each particle is a
// small drop with a thin trail along its velocity direction. The bounding
// sphere is a fixed radius; particles fade out beyond it or when they age.

fn mat_blood(wp: vec3<f32>, n: vec3<f32>, ep: vec3<f32>, t: f32) -> MaterialResult {
    var r: MaterialResult;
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
    if span.y <= span.x { return empty_volume(n); }
    let t_near = span.x;
    let t_far = span.y;
    let march_dist = t_far - t_near;

    let steps = 28;
    let step_size = march_dist / f32(steps);
    var transmittance = 1.0;
    var accum = vec3<f32>(0.0);

    let base_col   = hue_sat(p_hue) * vec3<f32>(0.5, 0.04, 0.05);
    let bright_col = hue_sat(p_hue);

    // Each jet draws a continuous line from origin to its current "head" along
    // a parabolic trajectory. Two overlapping streams per jet (phase-offset by
    // 0.5) keep visuals smooth across resets — one fading, one growing.
    let jets = 6;
    let life_t = 1.4;
    let v_init = p_speed * 1.6;
    let g = p_gravity * 3.5;
    // Trail shapes the stream: 0=narrow whip, 1=fat sausage
    let connect = mix(0.7, 1.6, p_trail);
    // Subtle heartbeat pulsing
    let pulse = 0.85 + 0.15 * sin(t * p_speed * 5.0);

    for (var i = 0; i < 28; i++) {
        let ray_t = t_near + (f32(i) + 0.5) * step_size;
        let p = ep + view_dir * ray_t;

        var density = 0.0;
        for (var j = 0; j < 6; j++) {
            let fj = f32(j);
            let theta = hash11(fj * 7.13) * TAU;
            let cos_max = cos(p_spread * 1.45);
            let cosp = mix(1.0, cos_max, hash11(fj * 11.7 + 0.31));
            let sinp = sqrt(max(1.0 - cosp * cosp, 0.0));
            let dir = vec3<f32>(cos(theta) * sinp, cosp, sin(theta) * sinp);

            let jet_offset = fj * 0.137;

            // Two overlapping streams per jet (staggered by 0.5 in phase)
            for (var s = 0; s < 2; s++) {
                let phase = fract(t * p_speed * 0.5 + jet_offset + f32(s) * 0.5);
                let age = phase * life_t;
                let head = dir * v_init * age
                         - vec3<f32>(0.0, g * age * age * 0.5, 0.0);

                // Distance from p to the line segment (origin → head)
                let ab = head;
                let ap = p;
                let denom = max(dot(ab, ab), 1e-6);
                let proj_t = clamp(dot(ap, ab) / denom, 0.0, 1.0);
                let closest = ab * proj_t;
                let d_vec = ap - closest;
                let d2 = dot(d_vec, d_vec);

                // Stream radius: thicker near origin, thin near the head;
                // breaks up further out (smaller radius).
                let along_norm = proj_t;  // 0 at origin, 1 at head
                let radius_along = mix(p_drop * 1.3, p_drop * 0.5, along_norm) * connect;
                let intensity = exp(-d2 / (radius_along * radius_along));

                // Stream lifetime envelope: visible while phase 0.05..0.85
                let env = smoothstep(0.0, 0.06, phase)
                        * (1.0 - smoothstep(0.7, 1.0, phase));

                density += intensity * env;
            }
        }

        density = density * p_density * pulse;
        if density > 0.001 {
            let core_mix = smoothstep(0.5, 2.5, density);
            let col = mix(base_col, bright_col, core_mix);
            let extinct = density * 7.0 * step_size;
            accum += col * density * step_size * transmittance * 4.0 * p_brightness;
            transmittance *= exp(-extinct);
        }
        if transmittance < 0.02 { break; }
    }

    r.albedo = vec3<f32>(0.0);
    r.emission = accum;
    r.metallic = 0.0;
    r.roughness = 0.3;
    r.alpha = clamp((1.0 - transmittance) * 1.4, 0.0, 1.0);
    r.normal = n;
    r.is_emissive_only = true;
    r.is_premultiplied = true;
    return r;
}

// ── 25: Summon — magic circle (UV plane, top-down) ──

fn mat_summon(wp: vec3<f32>, n: vec3<f32>, ep: vec3<f32>, t: f32, uv: vec2<f32>) -> MaterialResult {
    var r: MaterialResult;
    let p_hue        = clamp(mp(25u, 0u), 0.0, 1.0);
    let p_rings_f    = clamp(mp(25u, 1u), 1.0, 6.0);
    let p_rotation   = mp(25u, 2u);
    let p_runes_f    = clamp(mp(25u, 3u), 1.0, 32.0);
    let p_pulse      = max(mp(25u, 4u), 0.0);
    let p_brightness = max(mp(25u, 5u), 0.0);
    let p_beam       = max(mp(25u, 6u), 0.0);
    let p_glow       = max(mp(25u, 7u), 0.0);

    let pc = uv - 0.5;
    let dist = length(pc) * 2.0;
    let angle = atan2(pc.y, pc.x);

    let disk = smoothstep(1.0, 0.95, dist);

    let rings_n = floor(p_rings_f + 0.5);
    let ring_phase = dist * rings_n;
    let ring_d = abs(fract(ring_phase) - 0.5);
    let ring_line = smoothstep(0.05, 0.0, ring_d) * smoothstep(1.0, 0.95, dist);

    let rotated_angle = angle + t * p_rotation;
    let rune_phase = (rotated_angle / TAU + 0.5) * p_runes_f;
    let rune_id = floor(rune_phase);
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

    let halo = exp(-pow(dist - 0.95, 2.0) / 0.005) * 0.7 * p_glow;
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
    return r;
}

// ── 26: Aura — radiant surrounding energy (volumetric) ──

fn aura_density(p: vec3<f32>, t: f32, p_density: f32, p_wave: f32) -> f32 {
    let r2 = dot(p, p);
    let r = sqrt(r2);
    let shell = smoothstep(1.4, 0.85, r) * smoothstep(0.5, 0.85, r);

    let phi = atan2(p.x, p.z);
    let height = p.y;
    let streak = sin(phi * 6.0 + t * 3.0 + height * 8.0) * 0.5 + 0.5;
    let stream_mask = mix(1.0, streak, clamp(p_wave * 0.3, 0.0, 1.0));

    // Shape first — see fire_density
    let density_floor = 0.05;
    let shape = shell * stream_mask * p_density;
    if shape <= density_floor { return 0.0; }

    let warp = vec3<f32>(
        simplex3d(p * 1.5 + vec3<f32>(t * 0.3, 0.0, 1.7)),
        simplex3d(p * 1.5 + vec3<f32>(0.0, t * 0.4, 4.7)),
        simplex3d(p * 1.5 + vec3<f32>(3.1, t * 0.2, 0.0)),
    );
    let nn = simplex3d(p * 3.0 + warp * 0.5 + vec3<f32>(0.0, -t * 1.2, 0.0)) * 0.5 + 0.5;

    return max(nn * shape - density_floor, 0.0) * 2.0;
}

fn mat_aura(wp: vec3<f32>, n: vec3<f32>, ep: vec3<f32>, t: f32) -> MaterialResult {
    var r: MaterialResult;
    let p_hue        = clamp(mp(26u, 0u), 0.0, 1.0);
    let p_intensity  = max(mp(26u, 1u), 0.0);
    let p_speed      = max(mp(26u, 2u), 0.0);
    let p_radius     = clamp(mp(26u, 3u), 0.5, 1.5);
    let p_density    = max(mp(26u, 4u), 0.0);
    let p_pulse      = max(mp(26u, 5u), 0.0);
    let p_wave       = max(mp(26u, 6u), 0.0);
    let p_brightness = max(mp(26u, 7u), 0.0);
    let ts = t * p_speed;

    let view_dir = normalize(wp - ep);
    let span = march_span(ep, view_dir, p_radius);
    if span.y <= span.x { return empty_volume(n); }
    let t_near = span.x;
    let t_far = span.y;
    let march_dist = t_far - t_near;

    let steps = 28;
    let step_size = march_dist / f32(steps);
    var transmittance = 1.0;
    var accum = vec3<f32>(0.0);

    let main_col = hue_sat(p_hue);
    let bright_col = mix(main_col, vec3<f32>(1.0), 0.5);

    let pulse = 0.85 + 0.15 * sin(ts * 4.0 * p_pulse) * sin(ts * 2.7 * p_pulse + 1.3);

    for (var i = 0; i < 28; i++) {
        let ray_t = t_near + (f32(i) + 0.5) * step_size;
        let p = ep + view_dir * ray_t;
        let d = aura_density(p, ts, p_density, p_wave);
        if d > 0.001 {
            let r_local = length(p);
            let inner = smoothstep(1.0, 0.7, r_local);
            let col = mix(main_col, bright_col, inner);
            accum += col * d * step_size * transmittance * 4.5 * p_intensity * pulse;
            transmittance *= exp(-d * 4.0 * step_size);
        }
        if transmittance < 0.02 { break; }
    }

    accum *= p_brightness;

    r.albedo = vec3<f32>(0.0);
    r.emission = accum;
    r.metallic = 0.0;
    r.roughness = 0.5;
    r.alpha = clamp((1.0 - transmittance) * 1.3, 0.0, 1.0);
    r.normal = n;
    r.is_emissive_only = true;
    r.is_premultiplied = true;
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
        case 4u:  { mat = mat_water(wp, wn, ep, t); }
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

    let is_landscape = in.material.w > 0.5;
    var wn: vec3<f32>;
    if is_landscape {
        wn = normalize(vec3<f32>(wp.x * 0.3, wp.z * 0.3, wp.y * 0.3 + 0.5));
    } else {
        wn = raw_normal;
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

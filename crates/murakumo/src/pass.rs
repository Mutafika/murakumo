//! MaterialPass — Seimei Renderer 上のプロシージャルマテリアル描画パス
//!
//! ギャラリーや他のアプリから `MaterialPass::new(&renderer)` で生成し、
//! `render()` でカスタムシェーダーマテリアルを描画する。

use seimei::{CameraUniform, GpuVertex, InstanceData, LightUniform, MeshInstance, Renderer};
use glam::{Vec3, Vec4};
use wgpu::util::DeviceExt;

use crate::params::{self, PARAMS_PER_MATERIAL};

// ── Constants ──

pub const MATERIAL_COUNT: usize = 27;
const MAT_PARAMS_VEC4S: usize = MATERIAL_COUNT * 2;

pub const MATERIAL_NAMES: [&str; MATERIAL_COUNT] = [
    "Bubble", "Glass", "Portal", "Grid",
    "Water", "Fire", "Smoke", "Aurora",
    "Hologram", "Crystal", "Metal", "Neon",
    "Shield", "Dissolve", "Lightning", "Lava",
    "Ice", "Cloud", "Explosion", "Tornado",
    "Skin", "Rock", "Field",
    "Slash", "Blood", "Summon", "Aura",
];

/// 透明マテリアルか判定（depth write 無効で描画）
pub fn is_transparent(material_index: usize) -> bool {
    // Bubble, Glass, Portal, Grid, Fire, Smoke, Aurora, Hologram, Neon, Shield,
    // Lightning, Cloud, Explosion, Tornado, Slash, Blood, Summon, Aura
    matches!(
        material_index,
        0..=3 | 5..=8 | 11 | 12 | 14 | 17..=19 | 23..=26
    )
}

/// 体積マテリアルが広がる半径 (mesh の半径 = 1)。 体積でなければ `None`。
///
/// 体積の mesh は「どこを塗るか」の枠でしかないので、 1 を超える物は枠の方を広げて描く。
fn volume_reach(material_index: usize) -> Option<f32> {
    match material_index {
        // Fire, Smoke, Lightning, Cloud, Explosion, Tornado
        5 | 6 | 14 | 17 | 18 | 19 => Some(1.0),
        24 => Some(1.4), // Blood: 飛沫が外へ飛ぶ
        26 => Some(1.5), // Aura: "Radius" の最大値
        _ => None,
    }
}

/// 目が体積の表面からこの割合だけ外にいても「中」とみなす。 near 平面が
/// 手前の面を切り始める前に、 奥の面で描く方へ移るための余裕。
const INSIDE_MARGIN: f32 = 0.1;

/// インスタンスの中心。
fn center(instance: &InstanceData) -> Vec3 {
    Vec4::from(instance.model[3]).truncate()
}

/// 目が半径 `reach` の体積の中にあるか。 シェーダと同じく、 回転は見ず軸ごとの拡大率だけで測る。
fn is_eye_inside(eye: Vec3, instance: &InstanceData, reach: f32) -> bool {
    let radii = Vec3::from_array([0, 1, 2].map(|axis| Vec4::from(instance.model[axis]).truncate().length()));
    ((eye - center(instance)) / radii.max(Vec3::splat(f32::EPSILON))).length() < reach * (1.0 + INSIDE_MARGIN)
}

// ── Secondary layer instance data ──

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct LayerInstance {
    pub layer2: [f32; 4],
}

impl LayerInstance {
    pub fn none() -> Self {
        Self { layer2: [-1.0, 0.0, 0.0, 0.0] }
    }

    pub fn with_layer(kind: usize, alpha: f32) -> Self {
        Self { layer2: [kind as f32, alpha.clamp(0.0, 1.0), 0.0, 0.0] }
    }
}

/// seimei の `InstanceData` に載らない、 murakumo だけのインスタンスデータ。
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DrawExtras {
    /// `layer2.z` = 1 なら `params` を使う。 `layer2.w` = 体積が広がる半径。
    layer: LayerInstance,
    params: [f32; PARAMS_PER_MATERIAL],
    /// 0..1。
    seed: f32,
}

impl DrawExtras {
    fn new(draw: &MaterialDraw<'_>) -> Self {
        let mut layer = draw.layer;
        layer.layer2[2] = if draw.params.is_some() { 1.0 } else { 0.0 };
        layer.layer2[3] = volume_reach(draw.material_index).unwrap_or(1.0);
        Self { layer, params: draw.params.unwrap_or_default(), seed: spread_seed(draw.seed) }
    }

    fn layout() -> wgpu::VertexBufferLayout<'static> {
        // seimei 0.3 claimed location 11 for InstanceData's `model_id`, and both
        // layouts feed the same pipeline — sharing a location is a
        // create_render_pipeline validation error. seimei occupies 0..=11, so
        // 12 is the first free slot.
        const ATTRIBUTES: [wgpu::VertexAttribute; 4] =
            wgpu::vertex_attr_array![12 => Float32x4, 13 => Float32x4, 14 => Float32x4, 15 => Float32];
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &ATTRIBUTES,
        }
    }
}

/// 渡された種を 0..1 に散らす。 1 違いの番号でも離れた値になり、 0 は 0 のまま。
fn spread_seed(seed: f32) -> f32 {
    const GOLDEN_RATIO: f64 = 0.618_033_988_749_895;
    (f64::from(seed) * GOLDEN_RATIO).rem_euclid(1.0) as f32
}

// ── Material params uniform ──

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MatParamsUniform {
    pub values: [[f32; 4]; MAT_PARAMS_VEC4S],
}

impl MatParamsUniform {
    pub fn from_values(per_mat: &[[f32; PARAMS_PER_MATERIAL]; MATERIAL_COUNT]) -> Self {
        let mut out = Self { values: [[0.0; 4]; MAT_PARAMS_VEC4S] };
        for k in 0..MATERIAL_COUNT {
            let p = &per_mat[k];
            out.values[k * 2]     = [p[0], p[1], p[2], p[3]];
            out.values[k * 2 + 1] = [p[4], p[5], p[6], p[7]];
        }
        out
    }
}

// ── Draw command ──

/// 1 回の描画命令
pub struct MaterialDraw<'a> {
    /// マテリアルインデックス (0..22)
    pub material_index: usize,
    /// 描画メッシュ
    pub mesh: &'a MeshInstance,
    /// インスタンスデータ（transform, color, material.z = kind）
    pub instance: InstanceData,
    /// セカンダリレイヤー（省略時は無効）
    pub layer: LayerInstance,
    /// この 1 個だけに使うパラメータ (並びは [`material_params`](crate::material_params))。
    /// `None` なら `set_param` したマテリアル共通の値。 同じ炎を違う色で同時に出す時は、
    /// [`default_values`](crate::default_values) を元に変えたい所だけ書き換えて渡す。
    /// セカンダリレイヤーには効かない。
    pub params: Option<[f32; PARAMS_PER_MATERIAL]>,
    /// 体積 (炎・煙・爆発など) の模様を変える種。 番号でも乱数でもよい。
    ///
    /// 模様は経過時間だけで決まるので、 同時に出した物は同じ種だと揃って動く。
    /// 描いている間は同じ値を渡し続けること (変えると模様が飛ぶ)。
    pub seed: f32,
}

// ── MaterialPass ──

pub struct MaterialPass {
    // Pipelines
    opaque_pipeline: wgpu::RenderPipeline,
    transparent_pipeline: wgpu::RenderPipeline,
    inside_volume_pipeline: wgpu::RenderPipeline,
    // Group 0: Camera
    camera_buffer: wgpu::Buffer,
    camera_bind_group: wgpu::BindGroup,
    // Group 1: Lights + MatParams
    light_buffer: wgpu::Buffer,
    mat_params_buffer: wgpu::Buffer,
    light_bind_group: wgpu::BindGroup,
    // Group 2: Texture (dummy white)
    texture_bind_group: wgpu::BindGroup,
    // Group 3: Shadow (dummy)
    shadow_bind_group: wgpu::BindGroup,
    shadow_light_vp_buffer: wgpu::Buffer,
    // Instance buffer
    instance_buffer: wgpu::Buffer,
    instance_capacity: usize,
    // Layer + per-instance params
    extras_buffer: wgpu::Buffer,
    // State
    eye: Vec3,
    coverage: f32,
    /// 描画先が sRGB 形式 (書き込む時に自分で変換する) か。 シェーダ側で二重に変換しないために要る。
    target_encodes: bool,
    material_params: [[f32; PARAMS_PER_MATERIAL]; MATERIAL_COUNT],
}

impl MaterialPass {
    /// Seimei Renderer から必要な情報を取得して生成
    pub fn new(renderer: &Renderer) -> Self {
        let device = renderer.device();
        let queue = renderer.queue();
        let surface_format = renderer.surface_format();
        let initial_capacity = MATERIAL_COUNT;

        let shader_src = concat!(include_str!("../shaders/scenery.wgsl"), include_str!("../shaders/pbr_material.wgsl"));
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("murakumo_pbr_material_shader"),
            source: wgpu::ShaderSource::Wgsl(shader_src.into()),
        });

        // ── Group 0: Camera ─���
        let camera_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("murakumo_camera_buffer"),
            size: std::mem::size_of::<CameraUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let camera_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("murakumo_camera_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let camera_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("murakumo_camera_bg"),
            layout: &camera_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_buffer.as_entire_binding(),
            }],
        });

        // ── Group 1: Lights (binding 0) + MatParams (binding 1) ──
        let light_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("murakumo_light_buffer"),
            size: std::mem::size_of::<LightUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mat_params_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("murakumo_mat_params_buffer"),
            size: std::mem::size_of::<MatParamsUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let light_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("murakumo_light_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let light_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("murakumo_light_bg"),
            layout: &light_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: light_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: mat_params_buffer.as_entire_binding(),
                },
            ],
        });

        // ── Group 2: Texture (1x1 white dummy) ──
        let white_data = [255u8, 255, 255, 255];
        let tex = device.create_texture_with_data(
            queue,
            &wgpu::TextureDescriptor {
                label: Some("murakumo_white_tex"),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            &white_data,
        );
        let tex_view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let tex_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("murakumo_tex_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let texture_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("murakumo_texture_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let texture_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("murakumo_texture_bg"),
            layout: &texture_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&tex_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&tex_sampler),
                },
            ],
        });

        // ── Group 3: Shadow (dummy) ──
        // 影は未対応。1x1 を最遠 (1.0) で塗り、どこも遮られていない扱いにする。
        // 塗らないと 0 (最も手前) のままで、主光源が常に遮られる。
        let shadow_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("murakumo_shadow_tex"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shadow_view = shadow_tex.create_view(&wgpu::TextureViewDescriptor::default());
        clear_depth(device, queue, &shadow_view, 1.0);
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("murakumo_shadow_sampler"),
            compare: Some(wgpu::CompareFunction::LessEqual),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let shadow_light_vp_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("murakumo_shadow_lvp"),
            contents: bytemuck::bytes_of(&glam::Mat4::IDENTITY.to_cols_array()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let shadow_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("murakumo_shadow_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Depth,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let shadow_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("murakumo_shadow_bg"),
            layout: &shadow_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&shadow_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: shadow_light_vp_buffer.as_entire_binding(),
                },
            ],
        });

        // ── Pipeline Layout ──
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("murakumo_pipeline_layout"),
            bind_group_layouts: &[Some(&camera_bgl), Some(&light_bgl), Some(&texture_bgl), Some(&shadow_bgl)],
            immediate_size: 0,
        });

        // ── Instance Buffers ──
        let instance_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("murakumo_instance_buffer"),
            size: (std::mem::size_of::<InstanceData>() * initial_capacity) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let extras_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("murakumo_extras_buffer"),
            size: (std::mem::size_of::<DrawExtras>() * initial_capacity) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // ── Pipelines ──
        let pipeline = |label, cull_mode, depth_write, depth_compare| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: &[Some(GpuVertex::layout()), Some(InstanceData::layout()), Some(DrawExtras::layout())],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: surface_format,
                        blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: Some(cull_mode),
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(depth_write),
                    depth_compare: Some(depth_compare),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let less = wgpu::CompareFunction::Less;
        let opaque_pipeline = pipeline("murakumo_opaque_pipeline", wgpu::Face::Back, true, less);
        let transparent_pipeline = pipeline("murakumo_transparent_pipeline", wgpu::Face::Back, false, less);
        // 中からは手前の面が見えないので奥の面で塗る。 奥の面の深度で比べると
        // 中にある物の所だけ体積が抜けるので、 深度は見ない。
        let inside_volume_pipeline =
            pipeline("murakumo_inside_volume_pipeline", wgpu::Face::Front, false, wgpu::CompareFunction::Always);

        // ── Default params ──
        let mut material_params = [[0.0f32; PARAMS_PER_MATERIAL]; MATERIAL_COUNT];
        for i in 0..MATERIAL_COUNT {
            material_params[i] = params::default_values(i);
        }

        Self {
            opaque_pipeline,
            transparent_pipeline,
            inside_volume_pipeline,
            camera_buffer,
            camera_bind_group: camera_bg,
            light_buffer,
            mat_params_buffer,
            light_bind_group: light_bg,
            texture_bind_group: texture_bg,
            shadow_bind_group: shadow_bg,
            shadow_light_vp_buffer,
            instance_buffer,
            instance_capacity: initial_capacity,
            extras_buffer,
            eye: Vec3::ZERO,
            coverage: 0.0,
            target_encodes: surface_format.is_srgb(),
            material_params,
        }
    }

    // ── 更新メソッド ──

    /// 光の明るさに応じて下をどれだけ隠すか (0 = 隠さない (既定)、 1 = 見た目の明るさと同じだけ)。
    ///
    /// sRGB の透明ウィンドウに描く時に上げる。 合成が sRGB の値のまま行われるので、
    /// 0 だと泡やガラスのような薄い光が明るい背景の上で白く飛ぶ。 黒い背景の上では
    /// 値によらず同じ絵になる。 次の [`update_camera`](Self::update_camera) から効く。
    pub fn set_coverage(&mut self, coverage: f32) {
        self.coverage = coverage.clamp(0.0, 1.0);
    }

    /// カメラ + 時刻を更新（position.w に time を格納）
    pub fn update_camera(&mut self, queue: &wgpu::Queue, camera_uniform: &CameraUniform, time: f32) {
        let mut u = *camera_uniform;
        self.eye = Vec4::from(u.position).truncate();
        u.position[3] = time;
        // シェーダは clip を読まないので、 空いている欄で渡す。
        u.clip_min[0] = self.coverage;
        u.clip_min[1] = if self.target_encodes { 1.0 } else { 0.0 };
        queue.write_buffer(&self.camera_buffer, 0, bytemuck::bytes_of(&u));
    }

    /// ライトを��新
    pub fn update_lights(&self, queue: &wgpu::Queue, lights: &LightUniform) {
        queue.write_buffer(&self.light_buffer, 0, bytemuck::bytes_of(lights));
    }

    /// マテリアルパラメータを1つ設定
    pub fn set_param(&mut self, material_index: usize, param_index: usize, value: f32) {
        if material_index < MATERIAL_COUNT && param_index < PARAMS_PER_MATERIAL {
            self.material_params[material_index][param_index] = value;
        }
    }

    /// マテリアルパラメータを取得
    pub fn get_param(&self, material_index: usize, param_index: usize) -> f32 {
        self.material_params[material_index][param_index]
    }

    /// パラメータ配列への直接参照（スライダーUI等で使用）
    pub fn params_mut(&mut self) -> &mut [[f32; PARAMS_PER_MATERIAL]; MATERIAL_COUNT] {
        &mut self.material_params
    }

    /// パラメータ配列への参照
    pub fn params(&self) -> &[[f32; PARAMS_PER_MATERIAL]; MATERIAL_COUNT] {
        &self.material_params
    }

    /// デフォルト値にリセット
    pub fn reset_params(&mut self, material_index: usize) {
        if material_index < MATERIAL_COUNT {
            self.material_params[material_index] = params::default_values(material_index);
        }
    }

    /// 全マテリアルパラメータを GPU にア���プロード
    pub fn upload_params(&self, queue: &wgpu::Queue) {
        let uniform = MatParamsUniform::from_values(&self.material_params);
        queue.write_buffer(&self.mat_params_buffer, 0, bytemuck::bytes_of(&uniform));
    }

    /// インスタンスバッファ
    pub fn instance_buffer(&self) -> &wgpu::Buffer { &self.instance_buffer }

    /// シャドウライト VP バッファ
    pub fn shadow_light_vp_buffer(&self) -> &wgpu::Buffer { &self.shadow_light_vp_buffer }

    // ── 描画 ──

    /// インスタンスバッファを必要に応じて再確保
    fn ensure_capacity(&mut self, device: &wgpu::Device, count: usize) {
        if count <= self.instance_capacity {
            return;
        }
        let new_cap = count.next_power_of_two().max(MATERIAL_COUNT);
        self.instance_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("murakumo_instance_buffer"),
            size: (std::mem::size_of::<InstanceData>() * new_cap) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.extras_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("murakumo_extras_buffer"),
            size: (std::mem::size_of::<DrawExtras>() * new_cap) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.instance_capacity = new_cap;
    }

    /// 描く順の `(draws の番号, パイプライン)`。 不透明は渡された順、 続けて半透明を奥から手前へ。
    fn draw_order(&self, draws: &[MaterialDraw<'_>]) -> Vec<(usize, &wgpu::RenderPipeline)> {
        let (mut transparent, opaque): (Vec<usize>, Vec<usize>) =
            (0..draws.len()).partition(|&i| is_transparent(draws[i].material_index));
        let distance = |&i: &usize| self.eye.distance_squared(center(&draws[i].instance));
        transparent.sort_by(|a, b| distance(b).total_cmp(&distance(a)));

        let transparent = transparent.into_iter().map(|i| {
            let draw = &draws[i];
            let inside = volume_reach(draw.material_index)
                .is_some_and(|reach| is_eye_inside(self.eye, &draw.instance, reach));
            (i, if inside { &self.inside_volume_pipeline } else { &self.transparent_pipeline })
        });
        opaque.into_iter().map(|i| (i, &self.opaque_pipeline)).chain(transparent).collect()
    }

    /// プロシージャルマテリアルを描画する。
    ///
    /// `draws` の各要素が1つの描画コマンド。 不透明 → 半透明 (奥から手前) に
    /// 並べ替えて描くので、 渡す順は問わない。 奥行きは最後の
    /// [`update_camera`](Self::update_camera) の位置で測る。
    pub fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pass: &mut wgpu::RenderPass<'_>,
        draws: &[MaterialDraw<'_>],
    ) {
        if draws.is_empty() {
            return;
        }

        // Ensure capacity
        self.ensure_capacity(device, draws.len());

        // Upload per-instance data
        let instances: Vec<InstanceData> = draws.iter().map(|d| d.instance).collect();
        queue.write_buffer(&self.instance_buffer, 0, bytemuck::cast_slice(&instances));
        let extras: Vec<DrawExtras> = draws.iter().map(DrawExtras::new).collect();
        queue.write_buffer(&self.extras_buffer, 0, bytemuck::cast_slice(&extras));

        let inst_stride = std::mem::size_of::<InstanceData>() as u64;
        let extras_stride = std::mem::size_of::<DrawExtras>() as u64;

        // Bind groups (shared by every pipeline)
        pass.set_bind_group(0, &self.camera_bind_group, &[]);
        pass.set_bind_group(1, &self.light_bind_group, &[]);
        pass.set_bind_group(2, &self.texture_bind_group, &[]);
        pass.set_bind_group(3, &self.shadow_bind_group, &[]);

        for (idx, pipeline) in self.draw_order(draws) {
            let mesh = draws[idx].mesh;
            pass.set_pipeline(pipeline);
            pass.set_vertex_buffer(0, mesh.vertex_slice());
            pass.set_vertex_buffer(1, self.instance_buffer.slice(idx as u64 * inst_stride..));
            pass.set_vertex_buffer(2, self.extras_buffer.slice(idx as u64 * extras_stride..));
            pass.set_index_buffer(mesh.index_slice(), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..mesh.index_count, 0, 0..1);
        }
    }
}

/// 深度テクスチャ全体を `depth` で塗る。
fn clear_depth(device: &wgpu::Device, queue: &wgpu::Queue, view: &wgpu::TextureView, depth: f32) {
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("murakumo_clear_depth"),
        color_attachments: &[],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view,
            depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(depth), store: wgpu::StoreOp::Store }),
            stencil_ops: None,
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    queue.submit([encoder.finish()]);
}

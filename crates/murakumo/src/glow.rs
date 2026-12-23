//! GlowPass — 光を上限なしで貯めて、 にじませ、 画面の明るさへ現像する
//!
//! 画面へ直に描くと、 重なった光は 1.0 で切られて平らな点になる。 いったん
//! 16bit 浮動小数の面に足し込み、 強い光ほど広くにじませてから、 フィルムのように
//! 頭打ちにする。 使い方は [`EmberPass`](crate::EmberPass)。

const SHADER_SRC: &str = concat!(include_str!("../shaders/srgb.wgsl"), include_str!("../shaders/glow.wgsl"));
/// 光を貯める面の形式。
pub const LIGHT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// にじみの段数。 1 段で半径が倍になる。
const LEVELS: u32 = 6;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    bloom: f32,
    exposure: f32,
    coverage: f32,
    srgb: f32,
    whiten: f32,
    _pad: [f32; 3],
}

/// 大きさに合わせて作り直す面一式。
struct Targets {
    size: (u32, u32),
    light: wgpu::TextureView,
    /// 半分・1/4・… の面。
    levels: Vec<wgpu::TextureView>,
    /// 貯めた面 / 各段を読むための bind group (`[0]` が貯めた面)。
    read: Vec<wgpu::BindGroup>,
    composite: wgpu::BindGroup,
}

pub struct GlowPass {
    down: wgpu::RenderPipeline,
    up: wgpu::RenderPipeline,
    composite: wgpu::RenderPipeline,
    read_layout: wgpu::BindGroupLayout,
    composite_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    uniform: wgpu::Buffer,
    params: Params,
    targets: Option<Targets>,
}

impl GlowPass {
    /// `color_format` / `depth_format` は [`composite`](Self::composite) で描き込む
    /// render pass に合わせる。
    pub fn new(
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
        depth_format: Option<wgpu::TextureFormat>,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("murakumo_glow_shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER_SRC.into()),
        });
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty,
            count: None,
        };
        let texture = wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        };
        let read_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("murakumo_glow_read_bgl"),
            entries: &[
                entry(0, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
                entry(1, texture),
            ],
        });
        let composite_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("murakumo_glow_composite_bgl"),
            entries: &[
                entry(0, texture),
                entry(1, wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                }),
            ],
        });
        let add = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        };
        let pipeline = |entry_point, layouts: &[Option<&wgpu::BindGroupLayout>], format, blend, depth: Option<wgpu::TextureFormat>| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("murakumo_glow_layout"),
                bind_group_layouts: layouts,
                immediate_size: 0,
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry_point),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(entry_point),
                    targets: &[Some(wgpu::ColorTargetState { format, blend, write_mask: wgpu::ColorWrites::ALL })],
                    compilation_options: Default::default(),
                }),
                primitive: Default::default(),
                depth_stencil: depth.map(|format| wgpu::DepthStencilState {
                    format,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::Always),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let read = [Some(&read_layout)];
        Self {
            down: pipeline("fs_down", &read, LIGHT_FORMAT, None, None),
            up: pipeline("fs_up", &read, LIGHT_FORMAT, Some(wgpu::BlendState { color: add, alpha: add }), None),
            composite: pipeline(
                "fs_composite",
                &[Some(&read_layout), Some(&composite_layout)],
                color_format,
                Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                depth_format,
            ),
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("murakumo_glow_sampler"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            uniform: create_buffer(device, "murakumo_glow_params", std::mem::size_of::<Params>(), wgpu::BufferUsages::UNIFORM),
            read_layout,
            composite_layout,
            params: Params {
                bloom: 0.25,
                exposure: 1.0,
                coverage: 1.0,
                srgb: if color_format.is_srgb() { 1.0 } else { 0.0 },
                whiten: 1.0,
                _pad: [0.0; 3],
            },
            targets: None,
        }
    }

    /// にじみの強さ (0 = なし)。
    pub fn set_bloom(&mut self, bloom: f32) {
        self.params.bloom = bloom.max(0.0);
    }

    /// 現像の明るさ。
    pub fn set_exposure(&mut self, exposure: f32) {
        self.params.exposure = exposure.max(0.0);
    }

    /// 強い光がどれだけ色を失って白へ寄るか (0 = 明るくても元の色のまま、 1 = 写真の
    /// ように白く飛ぶ)。 違う色が重なって白くなる分は変わらない。
    pub fn set_whiten(&mut self, whiten: f32) {
        self.params.whiten = whiten.clamp(0.0, 1.0);
    }

    /// 光の明るさに応じて下をどれだけ隠すか (0 = 純粋な加算、 1 = 明るさと同じだけ)。
    /// 1 だと、 明るい背景の上でも色が残り、 背景より暗く汚れることもない。
    pub fn set_coverage(&mut self, coverage: f32) {
        self.params.coverage = coverage.clamp(0.0, 1.0);
    }

    /// 光を貯める面を空にして開く。 ここに [`LIGHT_FORMAT`] のパイプラインで加算する。
    pub fn begin<'e>(
        &mut self,
        device: &wgpu::Device,
        encoder: &'e mut wgpu::CommandEncoder,
        size: (u32, u32),
    ) -> wgpu::RenderPass<'e> {
        let size = (size.0.max(1), size.1.max(1));
        if self.targets.as_ref().is_none_or(|t| t.size != size) {
            self.targets = Some(self.create_targets(device, size));
        }
        let light = &self.targets.as_ref().expect("直前に作った").light;
        begin_pass(encoder, "murakumo_glow_light", light, wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT))
    }

    /// 貯めた光をにじませる。 [`begin`](Self::begin) の pass を閉じてから呼ぶ。
    pub fn blur(&self, encoder: &mut wgpu::CommandEncoder) {
        let Some(t) = &self.targets else { return };
        let mut step = |label, pipeline, from: usize, to: usize, load| {
            let mut pass = begin_pass(encoder, label, &t.levels[to], load);
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &t.read[from], &[]);
            pass.draw(0..3, 0..1);
        };
        // read[0] は貯めた面なので、 read[i + 1] が levels[i]。
        for i in 0..t.levels.len() {
            step("murakumo_glow_down", &self.down, i, i, wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT));
        }
        for i in (1..t.levels.len()).rev() {
            step("murakumo_glow_up", &self.up, i + 1, i - 1, wgpu::LoadOp::Load);
        }
    }

    /// 現像して、 開いている render pass に重ねる。
    pub fn composite(&self, queue: &wgpu::Queue, pass: &mut wgpu::RenderPass<'_>) {
        let Some(t) = &self.targets else { return };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&self.params));
        pass.set_pipeline(&self.composite);
        pass.set_bind_group(0, &t.read[0], &[]);
        pass.set_bind_group(1, &t.composite, &[]);
        pass.draw(0..3, 0..1);
    }

    /// 面を手放す (画面と同じ大きさの 16bit 浮動小数なので軽くない)。 次の
    /// [`begin`](Self::begin) で作り直す。
    pub fn release(&mut self) {
        self.targets = None;
    }

    fn create_targets(&self, device: &wgpu::Device, size: (u32, u32)) -> Targets {
        let view = |label, (width, height): (u32, u32)| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: LIGHT_FORMAT,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let light = view("murakumo_glow_light", size);
        let levels: Vec<_> = (1..=LEVELS)
            .map(|i| view("murakumo_glow_level", ((size.0 >> i).max(1), (size.1 >> i).max(1))))
            .collect();
        let read = std::iter::once(&light)
            .chain(&levels)
            .map(|v| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("murakumo_glow_read_bg"),
                    layout: &self.read_layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(v) },
                    ],
                })
            })
            .collect();
        let composite = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("murakumo_glow_composite_bg"),
            layout: &self.composite_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&levels[0]) },
                wgpu::BindGroupEntry { binding: 1, resource: self.uniform.as_entire_binding() },
            ],
        });
        Targets { size, light, levels, read, composite }
    }
}

/// 1 枚の面だけに描く pass を開く。
pub(crate) fn begin_pass<'e>(
    encoder: &'e mut wgpu::CommandEncoder,
    label: &str,
    view: &wgpu::TextureView,
    load: wgpu::LoadOp<wgpu::Color>,
) -> wgpu::RenderPass<'e> {
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            resolve_target: None,
            depth_slice: None,
            ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
        })],
        depth_stencil_attachment: None,
        occlusion_query_set: None,
        timestamp_writes: None,
        multiview_mask: None,
    })
}

/// 毎フレーム書き換える buffer。
pub(crate) fn create_buffer(device: &wgpu::Device, label: &str, size: usize, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size as u64,
        usage: usage | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

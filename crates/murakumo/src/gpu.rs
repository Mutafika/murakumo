//! 描画パスが共通で使う、 GPU 資源を作る手順。

use std::marker::PhantomData;

/// 毎フレーム書き換える buffer。
pub(crate) fn create_buffer(device: &wgpu::Device, label: &str, size: usize, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size as u64,
        usage: usage | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// 描き込めて、 後から読める面。
pub(crate) fn create_target(device: &wgpu::Device, label: &str, size: (u32, u32), format: wgpu::TextureFormat) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

/// 深度を使わずに、 `views` へ描く pass を開く。
pub(crate) fn begin_pass<'e>(
    encoder: &'e mut wgpu::CommandEncoder,
    label: &str,
    views: &[&wgpu::TextureView],
    load: wgpu::LoadOp<wgpu::Color>,
) -> wgpu::RenderPass<'e> {
    let attachments: Vec<_> = views
        .iter()
        .map(|view| {
            Some(wgpu::RenderPassColorAttachment {
                view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
            })
        })
        .collect();
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &attachments,
        depth_stencil_attachment: None,
        occlusion_query_set: None,
        timestamp_writes: None,
        multiview_mask: None,
    })
}

/// 板を並べて描く、 または画面全体を 1 回塗るパイプラインの中身。
pub(crate) struct Pipeline<'a> {
    pub label: &'a str,
    pub shader: &'a wgpu::ShaderModule,
    /// 頂点とフラグメントの入口。
    pub entries: (&'a str, &'a str),
    pub layouts: &'a [&'a wgpu::BindGroupLayout],
    /// 板 1 枚ぶんのデータの並び。 `None` なら画面全体を覆う三角形 1 つ。
    pub instance: Option<wgpu::VertexBufferLayout<'a>>,
    /// 描き込む面の形式と、 そこへの重ね方。
    pub targets: &'a [(wgpu::TextureFormat, wgpu::BlendState)],
    /// 描き込む render pass が深度を持つ時の形式。 深度は見ない。
    pub depth: Option<wgpu::TextureFormat>,
}

impl Pipeline<'_> {
    pub fn create(self, device: &wgpu::Device) -> wgpu::RenderPipeline {
        let layouts: Vec<_> = self.layouts.iter().map(|l| Some(*l)).collect();
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(self.label),
            bind_group_layouts: &layouts,
            immediate_size: 0,
        });
        let targets: Vec<_> = self
            .targets
            .iter()
            .map(|&(format, blend)| {
                Some(wgpu::ColorTargetState { format, blend: Some(blend), write_mask: wgpu::ColorWrites::ALL })
            })
            .collect();
        let topology = match self.instance {
            Some(_) => wgpu::PrimitiveTopology::TriangleStrip,
            None => wgpu::PrimitiveTopology::TriangleList,
        };
        let buffers: Vec<_> = self.instance.into_iter().map(Some).collect();
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(self.label),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: self.shader,
                entry_point: Some(self.entries.0),
                buffers: &buffers,
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: self.shader,
                entry_point: Some(self.entries.1),
                targets: &targets,
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState { topology, ..Default::default() },
            depth_stencil: self.depth.map(|format| wgpu::DepthStencilState {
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
    }
}

/// 同じ式で両方の成分 (色と alpha) を重ねる。
pub(crate) const fn blend(operation: wgpu::BlendOperation) -> wgpu::BlendState {
    let part = wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::One,
        operation,
    };
    wgpu::BlendState { color: part, alpha: part }
}

pub(crate) fn shader(device: &wgpu::Device, label: &str, source: &str) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    })
}

/// ★ shaders/camera.wgsl の `Camera` と同じ並び。
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CameraUniform {
    view_proj: [[f32; 4]; 4],
    screen: [f32; 4],
}

/// `@group(0)` に置くカメラ (shaders/camera.wgsl)。
pub(crate) struct ScreenCamera {
    pub layout: wgpu::BindGroupLayout,
    pub bind_group: wgpu::BindGroup,
    buffer: wgpu::Buffer,
    srgb: bool,
}

impl ScreenCamera {
    /// `srgb` = 最後に描き込む先が sRGB 形式か。
    pub fn new(device: &wgpu::Device, srgb: bool) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("murakumo_camera_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let buffer = create_buffer(device, "murakumo_camera", std::mem::size_of::<CameraUniform>(), wgpu::BufferUsages::UNIFORM);
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("murakumo_camera_bg"),
            layout: &layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: buffer.as_entire_binding() }],
        });
        Self { layout, bind_group, buffer, srgb }
    }

    /// `proj_scale_y` は射影行列の `[1][1]` (= 1 / tan(縦の画角 / 2))。
    pub fn update(&self, queue: &wgpu::Queue, view_proj: [[f32; 4]; 4], proj_scale_y: f32, size: (u32, u32)) {
        let (w, h) = (size.0 as f32, size.1 as f32);
        let srgb = if self.srgb { 1.0 } else { 0.0 };
        let uniform = CameraUniform { view_proj, screen: [w, h, proj_scale_y * h * 0.5, srgb] };
        queue.write_buffer(&self.buffer, 0, bytemuck::bytes_of(&uniform));
    }
}

/// 毎フレーム詰め直す、 板 1 枚ぶんずつのデータの列。 足りなければ広げる。
pub(crate) struct Instances<T> {
    buffer: wgpu::Buffer,
    label: &'static str,
    len: u32,
    kind: PhantomData<T>,
}

impl<T: bytemuck::Pod> Instances<T> {
    pub fn new(device: &wgpu::Device, label: &'static str, capacity: usize) -> Self {
        Self { buffer: Self::allocate(device, label, capacity), label, len: 0, kind: PhantomData }
    }

    fn allocate(device: &wgpu::Device, label: &str, capacity: usize) -> wgpu::Buffer {
        create_buffer(device, label, capacity * std::mem::size_of::<T>(), wgpu::BufferUsages::VERTEX)
    }

    pub fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, items: &[T]) {
        let bytes: &[u8] = bytemuck::cast_slice(items);
        if bytes.len() as u64 > self.buffer.size() {
            self.buffer = Self::allocate(device, self.label, items.len().next_power_of_two());
        }
        if !bytes.is_empty() {
            queue.write_buffer(&self.buffer, 0, bytes);
        }
        self.len = items.len() as u32;
    }

    /// `pipeline` で全部を 1 回の描画命令で描く。 カメラは `@group(0)`。
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, pipeline: &wgpu::RenderPipeline, camera: &ScreenCamera) {
        if self.len == 0 {
            return;
        }
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &camera.bind_group, &[]);
        pass.set_vertex_buffer(0, self.buffer.slice(..));
        pass.draw(0..4, 0..self.len);
    }
}

/// `T` を 1 枚ごとに読む並び。
pub(crate) fn per_instance<T>(attributes: &[wgpu::VertexAttribute]) -> wgpu::VertexBufferLayout<'_> {
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<T>() as u64,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes,
    }
}

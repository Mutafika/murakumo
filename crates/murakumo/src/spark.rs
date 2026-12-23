//! SparkPass — 軽い火花 (光の帯) をまとめて加算で描くパス
//!
//! [`MaterialPass`](crate::MaterialPass) の 27 種は 1 球ごとに ray-march する
//! 重いマテリアルで、 数十個が限度。 こちらは 1 粒 = 1 インスタンスの帯で、
//! 全部を 1 回の描画命令で出すので、 花火のように何百・何千粒を撒ける。
//!
//! ```rust,ignore
//! let mut sparks = murakumo::SparkPass::new(&device, surface_format, Some(depth_format));
//! sparks.update_camera(&queue, view_proj, eye);
//! sparks.render(&device, &queue, &mut render_pass, &instances);
//! ```

/// 帯 1 本の分割数。 ★spark.wgsl の `SEGMENTS` と同じ値にする。
const SEGMENTS: u32 = 8;
/// 帯の行 (分割 + 1) に、 両端の丸みの行を足した triangle strip。
const VERTICES: u32 = 2 * (SEGMENTS + 3);
const INITIAL_CAPACITY: usize = 256;
/// `coverage` の既定。 暗い場面で重なりがよく光る値。 明るい物の上に描くなら上げる。
pub const DEFAULT_COVERAGE: f32 = 0.35;

const SHADER_SRC: &str = include_str!("../shaders/spark.wgsl");

/// 火花 1 粒。 `head` → `mid` → `tail` を通る曲線の帯になる。
/// 3 点が同じなら丸い光の粒になる。
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Spark {
    pub head: [f32; 3],
    /// にじみまで含めた頭の半幅 (world 単位)。 見た目の芯はこの 1/4 ほど。
    pub width: f32,
    pub mid: [f32; 3],
    pub _pad0: f32,
    pub tail: [f32; 3],
    pub _pad1: f32,
    /// rgb = 頭の色 (linear)、 a = 明るさ (1 を超えてよい)。
    pub color: [f32; 4],
    /// rgb = 尾の色 (linear)。 a は使わない。
    pub tail_color: [f32; 4],
}

impl Spark {
    /// 曲がった帯。 `points` は新しい順 `[頭, 中間, 尾]`。
    pub fn streak(points: [[f32; 3]; 3], width: f32, rgb: [f32; 3], tail_rgb: [f32; 3], brightness: f32) -> Self {
        let [head, mid, tail] = points;
        Self {
            head,
            width,
            mid,
            _pad0: 0.0,
            tail,
            _pad1: 0.0,
            color: [rgb[0], rgb[1], rgb[2], brightness],
            tail_color: [tail_rgb[0], tail_rgb[1], tail_rgb[2], 0.0],
        }
    }

    /// 尾の無い丸い光。
    pub fn dot(pos: [f32; 3], width: f32, rgb: [f32; 3], brightness: f32) -> Self {
        Self::streak([pos; 3], width, rgb, rgb, brightness)
    }

    fn layout() -> wgpu::VertexBufferLayout<'static> {
        const ATTRIBUTES: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![
            0 => Float32x4, 1 => Float32x4, 2 => Float32x4, 3 => Float32x4, 4 => Float32x4
        ];
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &ATTRIBUTES,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SparkUniform {
    view_proj: [[f32; 4]; 4],
    eye: [f32; 4],
    params: [f32; 4],
}

pub struct SparkPass {
    pipeline: wgpu::RenderPipeline,
    uniform_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    instance_buffer: wgpu::Buffer,
    capacity: usize,
    coverage: f32,
}

impl SparkPass {
    /// `depth_format` は描き込む render pass の深度に合わせる。 深度は読むだけで
    /// 書かないので、 先に描いた不透明物の後ろには隠れ、 火花どうしは全部重なる。
    pub fn new(
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
        depth_format: Option<wgpu::TextureFormat>,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("murakumo_spark_shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER_SRC.into()),
        });
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("murakumo_spark_uniform"),
            size: std::mem::size_of::<SparkUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("murakumo_spark_bgl"),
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
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("murakumo_spark_bg"),
            layout: &bgl,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: uniform_buffer.as_entire_binding() }],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("murakumo_spark_layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("murakumo_spark_pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(Spark::layout())],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    // rgb をそのまま足し、 shader が出す alpha (= coverage 分) だけ下を隠す。
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                ..Default::default()
            },
            depth_stencil: depth_format.map(|format| wgpu::DepthStencilState {
                format,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        Self {
            pipeline,
            uniform_buffer,
            bind_group,
            instance_buffer: create_instance_buffer(device, INITIAL_CAPACITY),
            capacity: INITIAL_CAPACITY,
            coverage: DEFAULT_COVERAGE,
        }
    }

    /// 下をどれだけ隠すか (0 = 純粋な加算、 1 = 普通の重ね)。 次の
    /// [`Self::update_camera`] から効く。
    pub fn set_coverage(&mut self, coverage: f32) {
        self.coverage = coverage.clamp(0.0, 1.0);
    }

    pub fn update_camera(&self, queue: &wgpu::Queue, view_proj: [[f32; 4]; 4], eye: [f32; 3]) {
        let uniform = SparkUniform {
            view_proj,
            eye: [eye[0], eye[1], eye[2], 1.0],
            params: [self.coverage, 0.0, 0.0, 0.0],
        };
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniform));
    }

    /// 全部を 1 回の描画命令で出す。 1 フレームに 1 回だけ呼ぶこと
    /// (インスタンスのバッファを使い回すので、 2 回目が 1 回目を上書きする)。
    pub fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pass: &mut wgpu::RenderPass<'_>,
        sparks: &[Spark],
    ) {
        if sparks.is_empty() {
            return;
        }
        if sparks.len() > self.capacity {
            self.capacity = sparks.len().next_power_of_two();
            self.instance_buffer = create_instance_buffer(device, self.capacity);
        }
        queue.write_buffer(&self.instance_buffer, 0, bytemuck::cast_slice(sparks));
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.set_vertex_buffer(0, self.instance_buffer.slice(..));
        pass.draw(0..VERTICES, 0..sparks.len() as u32);
    }
}

fn create_instance_buffer(device: &wgpu::Device, capacity: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("murakumo_spark_instances"),
        size: (std::mem::size_of::<Spark>() * capacity) as u64,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn 分割数が_shader_と揃っている() {
        assert!(SHADER_SRC.contains(&format!("const SEGMENTS: u32 = {SEGMENTS}u;")));
    }

    #[test]
    fn インスタンスは_vec4_五つぶん() {
        // shader は location 0..=4 を隙間なく vec4 で読む。
        assert_eq!(std::mem::size_of::<Spark>(), 5 * 16);
    }
}

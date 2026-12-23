//! EmberPass — 燃える粒と、 それがこぼす大量の火の粉
//!
//! CPU は燃えている粒 ([`Emitter`]) だけを渡す。 火の粉の位置・色・またたきは
//! 頂点シェーダが粒の番号から毎フレーム求めるので、 何万粒でも状態を持たない。
//! 光を上限なしで足すので、 [`GlowPass`](crate::GlowPass) が開いた面に描く:
//!
//! ```rust,ignore
//! {
//!     let mut pass = glow.begin(&device, &mut encoder, (width, height));
//!     embers.update_camera(&queue, view_proj, proj_scale_y, (width, height));
//!     embers.render(&device, &queue, &mut pass, &emitters);
//! }
//! glow.blur(&mut encoder);
//! glow.composite(&queue, &mut main_pass);
//! ```

use crate::glow::LIGHT_FORMAT;
use crate::gpu::create_buffer;

const SHADER_SRC: &str = include_str!("../shaders/ember.wgsl");
const INITIAL_EMITTERS: usize = 256;
const INITIAL_SPARKS: usize = 8192;
/// 1 回に描く粒の上限の既定。 超えそうなら全体を同じ割合で間引く。
pub const DEFAULT_MAX_SPARKS: usize = 120_000;

/// 燃えている粒 1 つ。 `origin` から `velocity` で飛び出し、 空気抵抗と重力を
/// 受けて動きながら、 `burn_s` 秒光り、 `shed_s` 秒のあいだ火の粉をこぼす。
/// 長さは world 単位。
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Emitter {
    pub origin: [f32; 3],
    /// 空気抵抗 (1/s)。 0 でもよい。
    pub drag: f32,
    pub velocity: [f32; 3],
    /// 飛び出してからの時間。
    pub age: f32,
    pub gravity: [f32; 3],
    /// 頭が光っている長さ。
    pub burn_s: f32,
    /// 頭の光 (linear、 1 を超えてよい)。
    pub head_color: [f32; 3],
    /// 頭の半径。 0 なら頭を描かない。
    pub head_width: f32,
    /// 火の粉の、 こぼれた直後の光 (linear、 1 を超えてよい)。
    pub ember_color: [f32; 3],
    pub ember_width: f32,
    /// 1 秒にこぼす数。 0 ならこぼさない。
    pub rate: f32,
    /// 火の粉の寿命 (一番長い粒)。
    pub life: f32,
    /// 頭の勢いを火の粉がどれだけ引き継ぐか。
    pub inherit: f32,
    /// 火の粉が落ちていく速さ。
    pub fall: f32,
    /// ばらばらに散る勢い。
    pub scatter: f32,
    /// 風で揺れる強さ。
    pub turbulence: f32,
    /// またたきの強さ (0..1)。
    pub glitter: f32,
    /// 動きのぶれとして引く長さ (秒)。
    pub blur_s: f32,
    /// 火の粉をこぼす長さ。 過ぎた後も、 こぼした粒は `life` まで残る。
    pub shed_s: f32,
    /// 火の粉の乱数の種。
    pub seed: u32,
    /// 頭の光り方 (0..1)。 0 は一様に光る玉、 1 は小さくまぶしい芯と色の濃い縁。
    pub core: f32,
    /// 頭が自分の色で引く、 先細りの光の筋の長さ (秒)。 0 なら引かない。
    pub streak_s: f32,
    /// 火の粉が元の色を保つ割合 (0..1)。 0 は冷めるにつれて赤く沈む (炭や鉄の火の粉)、
    /// 1 は色を変えずに薄れる (色の付いた炎)。
    pub hold: f32,
    pub _pad: [f32; 3],
}

impl Emitter {
    /// 今見えうる火の粉の番号 (生まれた順)。
    fn visible(&self) -> std::ops::Range<u32> {
        if self.rate <= 0.0 || self.age <= 0.0 {
            return 0..0;
        }
        let first = ((self.age - self.life).max(0.0) * self.rate) as u32;
        let last = (self.age.min(self.shed_s) * self.rate) as u32;
        first..(last + 1).max(first)
    }

    fn burning(&self) -> bool {
        self.head_width > 0.0 && self.age < self.burn_s
    }

    /// 頭も火の粉も消えたか。
    pub fn is_out(&self) -> bool {
        self.age >= self.burn_s && (self.rate <= 0.0 || self.age >= self.shed_s + self.life)
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Camera {
    view_proj: [[f32; 4]; 4],
    screen: [f32; 4],
}

pub struct EmberPass {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    camera: wgpu::Buffer,
    emitters: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    /// 描く粒の列: (Emitter の番号, 0 = 頭 / n = n-1 番目の火の粉)。
    sparks: wgpu::Buffer,
    spark_ids: Vec<[u32; 2]>,
    max_sparks: usize,
}

impl EmberPass {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("murakumo_ember_shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER_SRC.into()),
        });
        let buffer_entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("murakumo_ember_bgl"),
            entries: &[
                buffer_entry(0, wgpu::BufferBindingType::Uniform),
                buffer_entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("murakumo_ember_layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let add = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        };
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("murakumo_ember_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<[u32; 2]>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &wgpu::vertex_attr_array![0 => Uint32x2],
                })],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: LIGHT_FORMAT,
                    blend: Some(wgpu::BlendState { color: add, alpha: add }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let camera = create_buffer(device, "murakumo_ember_camera", std::mem::size_of::<Camera>(), wgpu::BufferUsages::UNIFORM);
        let emitters = emitter_buffer(device, INITIAL_EMITTERS);
        let bind_group = bind(device, &layout, &camera, &emitters);
        Self {
            pipeline,
            layout,
            camera,
            emitters,
            bind_group,
            sparks: spark_buffer(device, INITIAL_SPARKS),
            spark_ids: Vec::new(),
            max_sparks: DEFAULT_MAX_SPARKS,
        }
    }

    /// 1 回に描く粒の上限 (頭を含む)。
    pub fn set_max_sparks(&mut self, max: usize) {
        self.max_sparks = max.max(1);
    }

    /// `proj_scale_y` は射影行列の `[1][1]` (= 1 / tan(縦の画角 / 2))。
    pub fn update_camera(&self, queue: &wgpu::Queue, view_proj: [[f32; 4]; 4], proj_scale_y: f32, size: (u32, u32)) {
        let (w, h) = (size.0 as f32, size.1 as f32);
        let camera = Camera { view_proj, screen: [w, h, proj_scale_y * h * 0.5, 0.0] };
        queue.write_buffer(&self.camera, 0, bytemuck::bytes_of(&camera));
    }

    /// 全部を 1 回の描画命令で出す。 1 フレームに 1 回だけ呼ぶこと。
    pub fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pass: &mut wgpu::RenderPass<'_>,
        emitters: &[Emitter],
    ) {
        list_sparks(emitters, self.max_sparks, &mut self.spark_ids);
        if self.spark_ids.is_empty() {
            return;
        }
        let bytes: &[u8] = bytemuck::cast_slice(emitters);
        if bytes.len() as u64 > self.emitters.size() {
            self.emitters = emitter_buffer(device, emitters.len().next_power_of_two());
            self.bind_group = bind(device, &self.layout, &self.camera, &self.emitters);
        }
        let ids: &[u8] = bytemuck::cast_slice(&self.spark_ids);
        if ids.len() as u64 > self.sparks.size() {
            self.sparks = spark_buffer(device, self.spark_ids.len().next_power_of_two());
        }
        queue.write_buffer(&self.emitters, 0, bytes);
        queue.write_buffer(&self.sparks, 0, ids);
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.set_vertex_buffer(0, self.sparks.slice(..));
        pass.draw(0..4, 0..self.spark_ids.len() as u32);
    }
}

/// 描く粒を並べる。 頭は必ず残し、 火の粉は `max` に収まる割合まで間引く。
/// 残す粒は番号だけで決めるので、 次のフレームでも同じ粒が残る。
fn list_sparks(emitters: &[Emitter], max: usize, out: &mut Vec<[u32; 2]>) {
    out.clear();
    let heads = emitters.iter().filter(|e| e.burning()).count();
    let embers: usize = emitters.iter().map(|e| e.visible().len()).sum();
    let room = max.saturating_sub(heads);
    // u32 の全域に散る番号がこの値未満なら残す。
    let keep = if embers <= room { u32::MAX } else { (room as f64 / embers as f64 * u32::MAX as f64) as u32 };
    for (i, e) in emitters.iter().enumerate() {
        let i = i as u32;
        for k in e.visible() {
            if keep == u32::MAX || scramble(e.seed ^ k.wrapping_mul(0x9E37_79B1)) < keep {
                out.push([i, k + 1]);
            }
        }
        if e.burning() {
            out.push([i, 0]);
        }
    }
}

fn scramble(mut h: u32) -> u32 {
    h = (h ^ (h >> 16)).wrapping_mul(0x85EB_CA6B);
    h = (h ^ (h >> 13)).wrapping_mul(0xC2B2_AE35);
    h ^ (h >> 16)
}

fn emitter_buffer(device: &wgpu::Device, n: usize) -> wgpu::Buffer {
    create_buffer(device, "murakumo_ember_emitters", n * std::mem::size_of::<Emitter>(), wgpu::BufferUsages::STORAGE)
}

fn spark_buffer(device: &wgpu::Device, n: usize) -> wgpu::Buffer {
    create_buffer(device, "murakumo_ember_sparks", n * std::mem::size_of::<[u32; 2]>(), wgpu::BufferUsages::VERTEX)
}

fn bind(device: &wgpu::Device, layout: &wgpu::BindGroupLayout, camera: &wgpu::Buffer, emitters: &wgpu::Buffer) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("murakumo_ember_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: camera.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: emitters.as_entire_binding() },
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn emitter(age: f32) -> Emitter {
        Emitter { age, burn_s: 1.0, shed_s: 1.0, head_width: 1.0, rate: 100.0, life: 0.5, seed: 9, ..Default::default() }
    }

    #[test]
    fn shader_の並びと大きさが揃う() {
        // vec4 が 8 つ。 storage buffer の配列は 16 バイト境界で並ぶ。
        assert_eq!(std::mem::size_of::<Emitter>(), 9 * 16);
    }

    #[test]
    fn 見えうる火の粉だけを並べる() {
        let count = |age: f32| {
            let mut out = Vec::new();
            list_sparks(&[emitter(age)], usize::MAX, &mut out);
            (out.iter().filter(|s| s[1] == 0).count(), out.iter().filter(|s| s[1] > 0).count())
        };
        let (head, embers) = count(0.8);
        assert_eq!(head, 1);
        assert!((50..=52).contains(&embers), "直近 0.5 秒ぶん {embers}");
        let (head, embers) = count(1.3);
        assert_eq!(head, 0, "燃え尽きたら頭は無い");
        assert!((20..=22).contains(&embers), "燃え尽きる前の 0.2 秒ぶん {embers}");
        assert!(emitter(1.5).is_out() && !emitter(1.49).is_out());
    }

    #[test]
    fn 上限を超えたら火の粉だけを間引き_残る粒は変わらない() {
        let many: Vec<Emitter> = (0..40).map(|i| Emitter { seed: i * 77, ..emitter(0.8) }).collect();
        let (mut a, mut b) = (Vec::new(), Vec::new());
        list_sparks(&many, 500, &mut a);
        assert!((350..=600).contains(&a.len()), "{}", a.len());
        assert_eq!(a.iter().filter(|s| s[1] == 0).count(), 40, "頭は全部残る");
        list_sparks(&many, 500, &mut b);
        assert_eq!(a, b);
    }
}

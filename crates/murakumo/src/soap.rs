//! SoapPass — シャボン玉
//!
//! 膜の厚さから光の干渉の色を求め、 窓と空を表と裏の膜に映す。 割れる時は穴が
//! 広がって飛沫になる。 1 個が 1 枚の板なので、 何百個でも 1 回の描画命令で描ける。
//!
//! 玉どうしはいったん専用の面で重ねる。 sRGB 形式の描画先に直に重ねると、 GPU が
//! linear で混ぜるせいで、 透明ウィンドウの下が明るい時に重なりが黒ずむ。
//!
//! ```rust,ignore
//! soap.draw(&device, &queue, &mut encoder, view, proj, (width, height), &bubbles);
//! // 描画先の render pass を開いて
//! soap.composite(&mut render_pass);
//! ```

use crate::glow::{begin_pass, create_buffer};

const SHADER_SRC: &str = concat!(include_str!("../shaders/srgb.wgsl"), include_str!("../shaders/soap.wgsl"));
/// 玉どうしを重ねる面の形式。 画面の値をそのまま持つので sRGB 形式にしない。
const SHEET_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const INITIAL_BUBBLES: usize = 64;
const INITIAL_DRAWS: usize = 1024;
/// 膜が割れきるまで (秒)。 本物は 1/100 秒もかからないが、 目で追える長さにする。
const BURST_S: f32 = 0.07;
/// 飛沫が消えるまで (秒)。
const SPRAY_S: f32 = 0.45;
/// 割れた玉 1 個が散らす飛沫の数。
const DROPLETS: u32 = 90;

/// シャボン玉 1 個。 長さは world 単位で、 重力は world の -y。
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SoapBubble {
    pub center: [f32; 3],
    pub radius: f32,
    /// 映り込みに掛ける色。 白なら膜の色のまま。
    pub tint: [f32; 3],
    /// 濃さ (1 = 物理に近い)。 上げるほど映り込みと色が強く出る。
    pub opacity: f32,
    /// 膨らんでからの時間 (秒)。 膜の流れと揺れに使う。
    pub age: f32,
    /// 割れてからの時間 (秒)。 負なら割れていない。
    pub popped_s: f32,
    /// 膜の一番厚い所 (nm)。 1000 前後で淡い縞、 500 前後で鮮やか、 200 を切ると
    /// 色が消えて透明になる (割れる直前)。
    pub thickness: f32,
    /// 形の揺れの大きさ (半径に対する比)。
    pub wobble: f32,
    /// 模様と割れ方の種。
    pub seed: u32,
    pub _pad: [f32; 3],
}

impl Default for SoapBubble {
    fn default() -> Self {
        Self {
            center: [0.0; 3],
            radius: 1.0,
            tint: [1.0; 3],
            opacity: 1.0,
            age: 0.0,
            popped_s: -1.0,
            thickness: 700.0,
            wobble: 0.0,
            seed: 0,
            _pad: [0.0; 3],
        }
    }
}

impl SoapBubble {
    /// 割れてから飛沫が全部消えるまでの長さ (秒)。
    pub const GONE_S: f32 = BURST_S + SPRAY_S;

    /// 飛沫まで消えたか。
    pub fn is_gone(&self) -> bool {
        self.popped_s >= Self::GONE_S
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Camera {
    view: [[f32; 4]; 4],
    proj: [[f32; 4]; 4],
    screen: [f32; 4],
    burst: [f32; 4],
}

/// 玉どうしを重ねる面。 描画先の大きさに合わせて作り直す。
struct Sheet {
    size: (u32, u32),
    view: wgpu::TextureView,
    read: wgpu::BindGroup,
}

pub struct SoapPass {
    pipeline: wgpu::RenderPipeline,
    composite: wgpu::RenderPipeline,
    sheet_layout: wgpu::BindGroupLayout,
    sheet: Option<Sheet>,
    layout: wgpu::BindGroupLayout,
    camera: wgpu::Buffer,
    bubbles: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    /// 描く物の列: (玉の番号, 0 = 膜 / n = n 番目の飛沫)。
    draws: wgpu::Buffer,
    draw_ids: Vec<[u32; 2]>,
    srgb: f32,
}

impl SoapPass {
    /// `color_format` / `depth_format` は [`composite`](Self::composite) で描き込む
    /// render pass に合わせる。
    pub fn new(
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
        depth_format: Option<wgpu::TextureFormat>,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("murakumo_soap_shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER_SRC.into()),
        });
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("murakumo_soap_bgl"),
            entries: &[
                entry(0, wgpu::BufferBindingType::Uniform),
                entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
            ],
        });
        let sheet_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("murakumo_soap_sheet_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let draw_ids = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<[u32; 2]>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &wgpu::vertex_attr_array![0 => Uint32x2],
        };
        let pipeline = |entries: (&str, &str), layouts: &[Option<&wgpu::BindGroupLayout>], buffers: &[Option<wgpu::VertexBufferLayout>], topology, format, depth: Option<wgpu::TextureFormat>| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("murakumo_soap_layout"),
                bind_group_layouts: layouts,
                immediate_size: 0,
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("murakumo_soap_pipeline"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(entries.0),
                    buffers,
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(entries.1),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState { topology, ..Default::default() },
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
        let camera = create_buffer(device, "murakumo_soap_camera", std::mem::size_of::<Camera>(), wgpu::BufferUsages::UNIFORM);
        let bubbles = bubble_buffer(device, INITIAL_BUBBLES);
        let bind_group = bind(device, &layout, &camera, &bubbles);
        Self {
            pipeline: pipeline(
                ("vs_main", "fs_main"),
                &[Some(&layout)],
                &[Some(draw_ids)],
                wgpu::PrimitiveTopology::TriangleStrip,
                SHEET_FORMAT,
                None,
            ),
            composite: pipeline(
                ("vs_composite", "fs_composite"),
                &[Some(&layout), Some(&sheet_layout)],
                &[],
                wgpu::PrimitiveTopology::TriangleList,
                color_format,
                depth_format,
            ),
            sheet_layout,
            sheet: None,
            layout,
            camera,
            bubbles,
            bind_group,
            draws: draw_buffer(device, INITIAL_DRAWS),
            draw_ids: Vec::new(),
            srgb: if color_format.is_srgb() { 1.0 } else { 0.0 },
        }
    }

    /// 玉どうしを重ねた絵を作る。 1 フレームに 1 回、 描画先の pass を開く前に呼ぶ。
    #[allow(clippy::too_many_arguments)]
    pub fn draw(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        view: [[f32; 4]; 4],
        proj: [[f32; 4]; 4],
        size: (u32, u32),
        bubbles: &[SoapBubble],
    ) {
        let size = (size.0.max(1), size.1.max(1));
        let camera = Camera {
            view,
            proj,
            screen: [size.0 as f32, size.1 as f32, self.srgb, 0.0],
            burst: [BURST_S, SPRAY_S, 0.0, 0.0],
        };
        queue.write_buffer(&self.camera, 0, bytemuck::bytes_of(&camera));
        list_draws(bubbles, [view[0][2], view[1][2], view[2][2]], &mut self.draw_ids);
        let bytes: &[u8] = bytemuck::cast_slice(bubbles);
        if bytes.len() as u64 > self.bubbles.size() {
            self.bubbles = bubble_buffer(device, bubbles.len().next_power_of_two());
            self.bind_group = bind(device, &self.layout, &self.camera, &self.bubbles);
        }
        let ids: &[u8] = bytemuck::cast_slice(&self.draw_ids);
        if ids.len() as u64 > self.draws.size() {
            self.draws = draw_buffer(device, self.draw_ids.len().next_power_of_two());
        }
        queue.write_buffer(&self.bubbles, 0, bytes);
        queue.write_buffer(&self.draws, 0, ids);
        if self.sheet.as_ref().is_none_or(|s| s.size != size) {
            self.sheet = Some(self.create_sheet(device, size));
        }
        let sheet = &self.sheet.as_ref().expect("直前に作った").view;
        let mut pass = begin_pass(encoder, "murakumo_soap", sheet, wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT));
        if self.draw_ids.is_empty() {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.set_vertex_buffer(0, self.draws.slice(..));
        pass.draw(0..4, 0..self.draw_ids.len() as u32);
    }

    /// [`draw`](Self::draw) で作った絵を、 開いている render pass に重ねる。
    pub fn composite(&self, pass: &mut wgpu::RenderPass<'_>) {
        let Some(sheet) = &self.sheet else { return };
        pass.set_pipeline(&self.composite);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.set_bind_group(1, &sheet.read, &[]);
        pass.draw(0..3, 0..1);
    }

    /// 面を手放す (描画先と同じ大きさなので軽くない)。 次の [`draw`](Self::draw) で作り直す。
    pub fn release(&mut self) {
        self.sheet = None;
    }

    fn create_sheet(&self, device: &wgpu::Device, size: (u32, u32)) -> Sheet {
        let view = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("murakumo_soap_sheet"),
                size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: SHEET_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let read = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("murakumo_soap_sheet_bg"),
            layout: &self.sheet_layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) }],
        });
        Sheet { size, view, read }
    }
}

/// 奥の玉から順に、 膜と (割れていれば) 飛沫を並べる。
fn list_draws(bubbles: &[SoapBubble], depth_axis: [f32; 3], out: &mut Vec<[u32; 2]>) {
    out.clear();
    let depth = |b: &SoapBubble| -> f32 { b.center.iter().zip(depth_axis).map(|(c, a)| c * a).sum() };
    let mut order: Vec<usize> = (0..bubbles.len()).filter(|&i| bubbles[i].radius > 0.0 && !bubbles[i].is_gone()).collect();
    // view 空間は手前ほど z が大きい。
    order.sort_by(|&a, &b| depth(&bubbles[a]).total_cmp(&depth(&bubbles[b])));
    for i in order {
        let popped_s = bubbles[i].popped_s;
        if popped_s < BURST_S {
            out.push([i as u32, 0]);
        }
        if popped_s >= 0.0 {
            out.extend((1..=DROPLETS).map(|k| [i as u32, k]));
        }
    }
}

fn bubble_buffer(device: &wgpu::Device, n: usize) -> wgpu::Buffer {
    create_buffer(device, "murakumo_soap_bubbles", n * std::mem::size_of::<SoapBubble>(), wgpu::BufferUsages::STORAGE)
}

fn draw_buffer(device: &wgpu::Device, n: usize) -> wgpu::Buffer {
    create_buffer(device, "murakumo_soap_draws", n * std::mem::size_of::<[u32; 2]>(), wgpu::BufferUsages::VERTEX)
}

fn bind(device: &wgpu::Device, layout: &wgpu::BindGroupLayout, camera: &wgpu::Buffer, bubbles: &wgpu::Buffer) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("murakumo_soap_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: camera.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: bubbles.as_entire_binding() },
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shader_の並びと大きさが揃う() {
        // vec4 が 4 つ。 storage buffer の配列は 16 バイト境界で並ぶ。
        assert_eq!(std::mem::size_of::<SoapBubble>(), 4 * 16);
    }

    #[test]
    fn 奥から並べ_割れたら飛沫に変わる() {
        let at = |z: f32, popped_s: f32| SoapBubble { center: [0.0, 0.0, z], popped_s, ..Default::default() };
        let list = |b: &[SoapBubble]| {
            let mut out = Vec::new();
            list_draws(b, [0.0, 0.0, 1.0], &mut out);
            out
        };
        assert_eq!(list(&[at(1.0, -1.0), at(-2.0, -1.0), at(0.0, -1.0)]), [[1, 0], [2, 0], [0, 0]]);
        assert_eq!(list(&[at(0.0, BURST_S * 0.5)]).len(), 1 + DROPLETS as usize, "割れている途中は膜と飛沫");
        let after = list(&[at(0.0, BURST_S * 1.5)]);
        assert!(after.len() == DROPLETS as usize && after.iter().all(|d| d[1] > 0), "割れきったら飛沫だけ");
        assert!(list(&[at(0.0, SoapBubble::GONE_S)]).is_empty(), "最後は何も残らない");
    }
}

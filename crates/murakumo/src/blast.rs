//! BlastPass — 爆発の火の玉と、 その後に残る煙
//!
//! もくもくした塊の中を画素ごとに進んで、 炎の光と煙の影を貯める。 膨らみ・冷め・
//! 崩れは渡す側が [`Blast`] の値で動かす。 重いので半分の大きさで描いてから、
//! [`GlowPass`](crate::GlowPass) が開いた面へ、 光を足す物より先に移す。 煙が下を隠す
//! 量は、 その面の alpha に入る。
//!
//! ```rust,ignore
//! blasts.draw(&device, &queue, &mut encoder, (width, height), &list);
//! let mut pass = glow.begin(&device, &mut encoder, (width, height));
//! blasts.composite(&mut pass);
//! embers.render(&device, &queue, &mut pass, &emitters);
//! ```

use crate::glow::LIGHT_FORMAT;
use crate::gpu::{begin_pass, create_target, per_instance, shader, Instances, Pipeline, ScreenCamera};

const SHADER_SRC: &str = concat!(include_str!("../shaders/camera.wgsl"), include_str!("../shaders/blast.wgsl"));
const BILLOW_SRC: &str = include_str!("../shaders/billow.wgsl");
const INITIAL_BLASTS: usize = 16;
/// 描く大きさを縦横ともこの分の 1 にする。
const SHRINK: u32 = 2;
/// 凹凸の表の一辺と、 1 度に計算する一辺。
const BILLOW_SIZE: u32 = 128;
const BILLOW_GROUP: u32 = 4;
const BILLOW_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// 爆発 1 つ。 長さは world 単位。
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Blast {
    pub center: [f32; 3],
    pub radius: f32,
    /// 炎の熱さ (1 = 白く輝く、 0 = 煙だけ)。
    pub heat: f32,
    /// 煙の崩れ具合 (0 = 塊、 1 = 千切れて消える)。
    pub worn: f32,
    /// 濃さ (1 = 中が見えない)。
    pub density: f32,
    /// 内側から湧き上がる動きの進み。 増やし続けると、 もくもくと動く。
    pub churn: f32,
    /// 形の種。
    pub seed: f32,
}

struct Target {
    size: (u32, u32),
    view: wgpu::TextureView,
    read: wgpu::BindGroup,
}

/// 煙の凹凸の表。
struct Billow {
    view: wgpu::TextureView,
    /// まだ計算していなければ、 計算の手順。
    bake: Option<(wgpu::ComputePipeline, wgpu::BindGroup)>,
}

pub struct BlastPass {
    pipeline: wgpu::RenderPipeline,
    composite: wgpu::RenderPipeline,
    camera: ScreenCamera,
    blasts: Instances<Blast>,
    billow: Billow,
    billow_read: wgpu::BindGroup,
    sampler: wgpu::Sampler,
    read_layout: wgpu::BindGroupLayout,
    target: Option<Target>,
}

impl BlastPass {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = shader(device, "murakumo_blast_shader", SHADER_SRC);
        let camera = ScreenCamera::new(device, false);
        let texture = |binding, view_dimension| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension,
                multisampled: false,
            },
            count: None,
        };
        let sampled = wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        };
        let layout = |label, image| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries: &[image, sampled] })
        };
        let billow_layout = layout("murakumo_blast_billow_bgl", texture(0, wgpu::TextureViewDimension::D3));
        let read_layout = layout("murakumo_blast_read_bgl", texture(2, wgpu::TextureViewDimension::D2));

        let attributes = wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4, 2 => Float32];
        let pipeline = |entries, layouts: &[&wgpu::BindGroupLayout], instance| {
            Pipeline {
                label: "murakumo_blast",
                shader: &shader,
                entries,
                layouts,
                instance,
                targets: &[(LIGHT_FORMAT, wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING)],
                depth: None,
            }
            .create(device)
        };
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("murakumo_blast_sampler"),
            // 凹凸の表は繰り返して読む。
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let billow = Billow::new(device);
        Self {
            pipeline: pipeline(
                ("vs_main", "fs_main"),
                &[&camera.layout, &billow_layout],
                Some(per_instance::<Blast>(&attributes)),
            ),
            composite: pipeline(("vs_composite", "fs_composite"), &[&camera.layout, &read_layout], None),
            billow_read: bind(device, &billow_layout, 0, &billow.view, &sampler),
            camera,
            blasts: Instances::new(device, "murakumo_blasts", INITIAL_BLASTS),
            billow,
            sampler,
            read_layout,
            target: None,
        }
    }

    /// `proj_scale_y` は射影行列の `[1][1]` (= 1 / tan(縦の画角 / 2))。 `size` は最後に
    /// 重ねる面の大きさ。
    pub fn update_camera(&self, queue: &wgpu::Queue, view_proj: [[f32; 4]; 4], proj_scale_y: f32, size: (u32, u32)) {
        self.camera.update(queue, view_proj, proj_scale_y, shrunk(size));
    }

    /// 渡した順に重ねた絵を作る。 1 フレームに 1 回、 光を貯める面を開く前に呼ぶ。
    pub fn draw(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        size: (u32, u32),
        blasts: &[Blast],
    ) {
        self.billow.bake(encoder);
        self.blasts.upload(device, queue, blasts);
        let size = shrunk(size);
        if self.target.as_ref().is_none_or(|t| t.size != size) {
            let view = create_target(device, "murakumo_blast_small", size, LIGHT_FORMAT);
            let read = bind(device, &self.read_layout, 2, &view, &self.sampler);
            self.target = Some(Target { size, view, read });
        }
        let view = &self.target.as_ref().expect("直前に作った").view;
        let mut pass = begin_pass(encoder, "murakumo_blast", &[view], wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT));
        pass.set_bind_group(1, &self.billow_read, &[]);
        self.blasts.draw(&mut pass, &self.pipeline, &self.camera);
    }

    /// [`draw`](Self::draw) で作った絵を、 光を貯める面に重ねる。
    pub fn composite(&self, pass: &mut wgpu::RenderPass<'_>) {
        let Some(t) = &self.target else { return };
        pass.set_pipeline(&self.composite);
        pass.set_bind_group(0, &self.camera.bind_group, &[]);
        pass.set_bind_group(1, &t.read, &[]);
        pass.draw(0..3, 0..1);
    }

    /// 面を手放す。 次の [`draw`](Self::draw) で作り直す。
    pub fn release(&mut self) {
        self.target = None;
    }
}

impl Billow {
    fn new(device: &wgpu::Device) -> Self {
        let view = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("murakumo_blast_billow"),
                size: wgpu::Extent3d { width: BILLOW_SIZE, height: BILLOW_SIZE, depth_or_array_layers: BILLOW_SIZE },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: BILLOW_FORMAT,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("murakumo_blast_bake"),
            layout: None,
            module: &shader(device, "murakumo_billow_shader", BILLOW_SRC),
            entry_point: Some("bake"),
            compilation_options: Default::default(),
            cache: None,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("murakumo_blast_bake_bg"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) }],
        });
        Self { view, bake: Some((pipeline, group)) }
    }

    /// 最初の 1 回だけ計算する。
    fn bake(&mut self, encoder: &mut wgpu::CommandEncoder) {
        let Some((pipeline, group)) = self.bake.take() else { return };
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        let groups = BILLOW_SIZE / BILLOW_GROUP;
        pass.dispatch_workgroups(groups, groups, groups);
    }
}

fn shrunk(size: (u32, u32)) -> (u32, u32) {
    (size.0.div_ceil(SHRINK).max(1), size.1.div_ceil(SHRINK).max(1))
}

fn bind(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    image: u32,
    view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("murakumo_blast_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: image, resource: wgpu::BindingResource::TextureView(view) },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(sampler) },
        ],
    })
}

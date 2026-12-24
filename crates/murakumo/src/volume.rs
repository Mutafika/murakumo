//! 煙や炎を、 中を進みながら描くパスの共通部分: 凹凸の表と、 小さく描いて引き伸ばす手順。

use crate::glow::LIGHT_FORMAT;
use crate::gpu::{begin_pass, create_target, per_instance, shader, Instances, Pipeline, ScreenCamera};

/// 共通部品を前に付けたシェーダ。 入口は `vs_main` / `fs_main`。
macro_rules! volume_shader {
    ($file:literal) => {
        concat!(
            include_str!("../shaders/srgb.wgsl"),
            include_str!("../shaders/camera.wgsl"),
            include_str!("../shaders/volume.wgsl"),
            include_str!($file)
        )
    };
}
pub(crate) use volume_shader;

const BAKE_SRC: &str = include_str!("../shaders/billow.wgsl");
/// 表の一辺と、 1 度に計算する一辺。
const SIZE: u32 = 128;
const GROUP: u32 = 4;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
/// 描く大きさを縦横ともこの分の 1 にする。
const SHRINK: u32 = 2;

/// 煙の凹凸の表。 `@group(1)` に置く。
struct Billow {
    layout: wgpu::BindGroupLayout,
    read: wgpu::BindGroup,
    /// まだ計算していなければ、 計算の手順。
    bake: Option<(wgpu::ComputePipeline, wgpu::BindGroup)>,
}

impl Billow {
    fn new(device: &wgpu::Device) -> Self {
        let view = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("murakumo_billow"),
                size: wgpu::Extent3d { width: SIZE, height: SIZE, depth_or_array_layers: SIZE },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: FORMAT,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("murakumo_billow_bake"),
            layout: None,
            module: &shader(device, "murakumo_billow_shader", BAKE_SRC),
            entry_point: Some("bake"),
            compilation_options: Default::default(),
            cache: None,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("murakumo_billow_bake_bg"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) }],
        });
        let layout = image_layout(device, "murakumo_billow_bgl", 0, wgpu::TextureViewDimension::D3);
        // 表は繰り返して読む。
        let read = bind(device, &layout, 0, &view, &sampler(device, wgpu::AddressMode::Repeat));
        Self { layout, read, bake: Some((pipeline, group)) }
    }

    /// 最初の 1 回だけ計算する。
    fn bake(&mut self, encoder: &mut wgpu::CommandEncoder) {
        let Some((pipeline, group)) = self.bake.take() else { return };
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        let groups = SIZE / GROUP;
        pass.dispatch_workgroups(groups, groups, groups);
    }
}

/// 重い煙を描いておく、 縦横とも半分の面。 後から `@group(1)` で読む
/// (`@binding(1)` = sampler、 `@binding(2)` = 絵)。
struct SmallTarget {
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    format: wgpu::TextureFormat,
    made: Option<((u32, u32), wgpu::TextureView, wgpu::BindGroup)>,
}

impl SmallTarget {
    fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        Self {
            layout: image_layout(device, "murakumo_small_bgl", 2, wgpu::TextureViewDimension::D2),
            sampler: sampler(device, wgpu::AddressMode::ClampToEdge),
            format,
            made: None,
        }
    }

    /// `size` に重ねる絵を描く時の、 面の大きさ。
    fn shrunk(size: (u32, u32)) -> (u32, u32) {
        (size.0.div_ceil(SHRINK).max(1), size.1.div_ceil(SHRINK).max(1))
    }

    /// 透明にして描き始める。 大きさが変わっていたら作り直す。
    fn begin<'e>(
        &mut self,
        device: &wgpu::Device,
        encoder: &'e mut wgpu::CommandEncoder,
        label: &str,
        size: (u32, u32),
    ) -> wgpu::RenderPass<'e> {
        let size = Self::shrunk(size);
        if self.made.as_ref().is_none_or(|(made, ..)| *made != size) {
            let view = create_target(device, label, size, self.format);
            let read = bind(device, &self.layout, 2, &view, &self.sampler);
            self.made = Some((size, view, read));
        }
        let (_, view, _) = self.made.as_ref().expect("直前に作った");
        begin_pass(encoder, label, &[view], wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT))
    }

    /// 描いた絵 (まだ無ければ `None`)。
    fn read(&self) -> Option<&wgpu::BindGroup> {
        self.made.as_ref().map(|(.., read)| read)
    }

    fn release(&mut self) {
        self.made = None;
    }
}

/// 小さく描いた絵を重ねる先。
pub(crate) enum Onto {
    /// [`GlowPass`](crate::GlowPass) が開いた、 光を貯める面。
    Light,
    /// 画面。 形式は描き込む render pass に合わせる。
    Screen { color: wgpu::TextureFormat, depth: Option<wgpu::TextureFormat> },
}

/// 煙や炎の塊 `T` を、 縦横とも半分の面に描いてから重ねる。
pub(crate) struct Volume<T> {
    label: &'static str,
    pipeline: wgpu::RenderPipeline,
    composite: wgpu::RenderPipeline,
    /// 半分の面へ描く時と、 重ねる時のカメラ。
    small_camera: ScreenCamera,
    pub camera: ScreenCamera,
    items: Instances<T>,
    billow: Billow,
    small: SmallTarget,
}

impl<T: bytemuck::Pod> Volume<T> {
    /// `shader` は [`volume_shader!`] で作った物、 `attributes` は `T` の並び。
    pub fn new(
        device: &wgpu::Device,
        label: &'static str,
        shader: &wgpu::ShaderModule,
        attributes: &[wgpu::VertexAttribute],
        onto: Onto,
        capacity: usize,
    ) -> Self {
        let (entry, color, depth) = match onto {
            Onto::Light => ("fs_onto_light", LIGHT_FORMAT, None),
            Onto::Screen { color, depth } => ("fs_onto_screen", color, depth),
        };
        let (small_camera, camera) = (ScreenCamera::new(device, false), ScreenCamera::new(device, color.is_srgb()));
        let (billow, small) = (Billow::new(device), SmallTarget::new(device, LIGHT_FORMAT));
        let pipeline = |entries, layouts: &[&wgpu::BindGroupLayout], instance, format, depth| {
            let targets = &[(format, wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING)];
            Pipeline { label, shader, entries, layouts, instance, targets, depth }.create(device)
        };
        Self {
            label,
            pipeline: pipeline(
                ("vs_main", "fs_main"),
                &[&small_camera.layout, &billow.layout],
                Some(per_instance::<T>(attributes)),
                LIGHT_FORMAT,
                None,
            ),
            composite: pipeline(("vs_composite", entry), &[&camera.layout, &small.layout], None, color, depth),
            small_camera,
            camera,
            items: Instances::new(device, label, capacity),
            billow,
            small,
        }
    }

    pub fn update_camera(&self, queue: &wgpu::Queue, view_proj: [[f32; 4]; 4], proj_scale_y: f32, size: (u32, u32)) {
        self.small_camera.update(queue, view_proj, proj_scale_y, SmallTarget::shrunk(size));
        self.camera.update(queue, view_proj, proj_scale_y, size);
    }

    pub fn draw(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder, size: (u32, u32), items: &[T]) {
        self.billow.bake(encoder);
        self.items.upload(device, queue, items);
        let mut pass = self.small.begin(device, encoder, self.label, size);
        pass.set_bind_group(1, &self.billow.read, &[]);
        self.items.draw(&mut pass, &self.pipeline, &self.small_camera);
    }

    pub fn composite(&self, pass: &mut wgpu::RenderPass<'_>) {
        let Some(small) = self.small.read() else { return };
        pass.set_pipeline(&self.composite);
        pass.set_bind_group(0, &self.camera.bind_group, &[]);
        pass.set_bind_group(1, small, &[]);
        pass.draw(0..3, 0..1);
    }

    pub fn release(&mut self) {
        self.small.release();
    }
}

fn sampler(device: &wgpu::Device, address: wgpu::AddressMode) -> wgpu::Sampler {
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("murakumo_smoke_sampler"),
        address_mode_u: address,
        address_mode_v: address,
        address_mode_w: address,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    })
}

/// 絵 1 枚と、 `@binding(1)` の sampler。
fn image_layout(device: &wgpu::Device, label: &str, image: u32, view_dimension: wgpu::TextureViewDimension) -> wgpu::BindGroupLayout {
    let entry = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::FRAGMENT, ty, count: None };
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &[
            entry(
                image,
                wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension,
                    multisampled: false,
                },
            ),
            entry(1, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
        ],
    })
}

fn bind(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    image: u32,
    view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("murakumo_smoke_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: image, resource: wgpu::BindingResource::TextureView(view) },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(sampler) },
        ],
    })
}

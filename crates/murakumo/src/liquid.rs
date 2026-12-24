//! LiquidPass — 水しぶきと、 血や塗料のような濃いしぶき
//!
//! 粒を直に描かず、 「水がある度合い」をいったん専用の面に足し込んでから、 1 枚の水面と
//! して陰影を付ける。 近い粒は自然につながって膜や糸になり、 離れると千切れて玉になる。
//!
//! ```rust,ignore
//! liquid.update_camera(&queue, view_proj, proj_scale_y, (width, height));
//! liquid.draw(&device, &queue, &mut encoder, (width, height), &drops, &ripples);
//! // 描画先の render pass を開いて
//! liquid.composite(&mut render_pass);
//! ```

use crate::gpu::{begin_pass, blend, create_target, per_instance, shader, Instances, Pipeline, ScreenCamera};

const SHADER_SRC: &str = concat!(
    include_str!("../shaders/srgb.wgsl"),
    include_str!("../shaders/scenery.wgsl"),
    include_str!("../shaders/camera.wgsl"),
    include_str!("../shaders/liquid.wgsl")
);
/// 水がある度合いを足し込む面の形式。
const FIELD_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const INITIAL_DROPS: usize = 1024;
const INITIAL_RIPPLES: usize = 32;

/// 水の粒 1 つ。 長さは world 単位。
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Drop {
    pub center: [f32; 3],
    /// 太さ (短い方の半径)。
    pub radius: f32,
    /// 引き伸ばされる向きと長さ。 0 なら丸い粒。
    pub smear: [f32; 3],
    /// 水の色 (linear)。
    pub tint: [f32; 3],
    /// 濃さ (0..1)。
    pub opacity: f32,
}

/// 水面に広がる輪 1 つ。 長さは world 単位。
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Ripple {
    pub center: [f32; 3],
    pub radius: f32,
    /// 波 1 つの長さ。
    pub wavelength: f32,
    /// 強さ (0..1)。
    pub strength: f32,
    /// 見下ろす角度で縦につぶれる割合 (1 = 真上から見た円)。
    pub squash: f32,
}

struct Targets {
    size: (u32, u32),
    views: [wgpu::TextureView; 2],
    read: wgpu::BindGroup,
}

pub struct LiquidPass {
    drops: wgpu::RenderPipeline,
    ripples: wgpu::RenderPipeline,
    composite: wgpu::RenderPipeline,
    camera: ScreenCamera,
    read_layout: wgpu::BindGroupLayout,
    drop_list: Instances<Drop>,
    ripple_list: Instances<Ripple>,
    targets: Option<Targets>,
}

impl LiquidPass {
    /// `color_format` / `depth_format` は [`composite`](Self::composite) で描き込む
    /// render pass に合わせる。
    pub fn new(
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
        depth_format: Option<wgpu::TextureFormat>,
    ) -> Self {
        Self::shaded(device, color_format, depth_format, "fs_composite")
    }

    /// 血や塗料のように、 向こうが透けない濃い液体。 [`Drop::tint`] がそのまま液の色になる。
    pub fn thick(
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
        depth_format: Option<wgpu::TextureFormat>,
    ) -> Self {
        Self::shaded(device, color_format, depth_format, "fs_composite_thick")
    }

    fn shaded(
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
        depth_format: Option<wgpu::TextureFormat>,
        composite: &str,
    ) -> Self {
        let shader = shader(device, "murakumo_liquid_shader", SHADER_SRC);
        let camera = ScreenCamera::new(device, color_format.is_srgb());
        let map = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let read_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("murakumo_liquid_read_bgl"),
            entries: &[map(0), map(1)],
        });
        let drop_attributes = wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x3, 2 => Float32x4];
        let ripple_attributes = wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x3];
        let field = [(FIELD_FORMAT, blend(wgpu::BlendOperation::Add)); 2];
        let into_field = |label, entries, instance| {
            Pipeline { label, shader: &shader, entries, layouts: &[&camera.layout], instance: Some(instance), targets: &field, depth: None }
                .create(device)
        };
        Self {
            drops: into_field("murakumo_liquid_drops", ("vs_drop", "fs_drop"), per_instance::<Drop>(&drop_attributes)),
            ripples: into_field("murakumo_liquid_ripples", ("vs_ripple", "fs_ripple"), per_instance::<Ripple>(&ripple_attributes)),
            composite: Pipeline {
                label: "murakumo_liquid_composite",
                shader: &shader,
                entries: ("vs_composite", composite),
                layouts: &[&camera.layout, &read_layout],
                instance: None,
                targets: &[(color_format, wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING)],
                depth: depth_format,
            }
            .create(device),
            camera,
            read_layout,
            drop_list: Instances::new(device, "murakumo_liquid_drops", INITIAL_DROPS),
            ripple_list: Instances::new(device, "murakumo_liquid_ripples", INITIAL_RIPPLES),
            targets: None,
        }
    }

    /// `proj_scale_y` は射影行列の `[1][1]` (= 1 / tan(縦の画角 / 2))。
    pub fn update_camera(&self, queue: &wgpu::Queue, view_proj: [[f32; 4]; 4], proj_scale_y: f32, size: (u32, u32)) {
        self.camera.update(queue, view_proj, proj_scale_y, size);
    }

    /// 粒と波紋を足し込む。 1 フレームに 1 回、 描画先の pass を開く前に呼ぶ。
    pub fn draw(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        size: (u32, u32),
        drops: &[Drop],
        ripples: &[Ripple],
    ) {
        let size = (size.0.max(1), size.1.max(1));
        self.drop_list.upload(device, queue, drops);
        self.ripple_list.upload(device, queue, ripples);
        if self.targets.as_ref().is_none_or(|t| t.size != size) {
            self.targets = Some(self.create_targets(device, size));
        }
        let [body, tint] = &self.targets.as_ref().expect("直前に作った").views;
        let clear = wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT);
        let mut pass = begin_pass(encoder, "murakumo_liquid", &[body, tint], clear);
        self.ripple_list.draw(&mut pass, &self.ripples, &self.camera);
        self.drop_list.draw(&mut pass, &self.drops, &self.camera);
    }

    /// 水面として陰影を付けて、 開いている render pass に重ねる。
    pub fn composite(&self, pass: &mut wgpu::RenderPass<'_>) {
        let Some(t) = &self.targets else { return };
        pass.set_pipeline(&self.composite);
        pass.set_bind_group(0, &self.camera.bind_group, &[]);
        pass.set_bind_group(1, &t.read, &[]);
        pass.draw(0..3, 0..1);
    }

    /// 面を手放す (描画先と同じ大きさなので軽くない)。 次の [`draw`](Self::draw) で作り直す。
    pub fn release(&mut self) {
        self.targets = None;
    }

    fn create_targets(&self, device: &wgpu::Device, size: (u32, u32)) -> Targets {
        let views = ["murakumo_liquid_body", "murakumo_liquid_tint"].map(|label| create_target(device, label, size, FIELD_FORMAT));
        let entry = |binding: u32| wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::TextureView(&views[binding as usize]),
        };
        let read = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("murakumo_liquid_read_bg"),
            layout: &self.read_layout,
            entries: &[entry(0), entry(1)],
        });
        Targets { size, views, read }
    }
}

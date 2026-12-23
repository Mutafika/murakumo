//! BoltPass — 稲妻のような、 まぶしい折れ線
//!
//! 1 区間 = 1 枚の板。 つながった区間は強い方の光で合わせるので、 折れ目も枝分かれも
//! なめらかにつながる。 [`GlowPass`](crate::GlowPass) が開いた面に描く (使い方は
//! [`EmberPass`](crate::EmberPass) と同じ)。 足し算で描く物より先に描くこと。

use crate::glow::LIGHT_FORMAT;
use crate::gpu::{blend, per_instance, shader, Instances, Pipeline, ScreenCamera};

const SHADER_SRC: &str = concat!(include_str!("../shaders/camera.wgsl"), include_str!("../shaders/bolt.wgsl"));
const INITIAL_SEGMENTS: usize = 1024;

/// 折れ線の 1 区間。 長さは world 単位。
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BoltSegment {
    pub from: [f32; 3],
    /// 芯の半径。
    pub from_width: f32,
    pub to: [f32; 3],
    pub to_width: f32,
    /// 周りの空気の色 (linear)。 芯はこれより白い。
    pub color: [f32; 3],
    /// 両端の明るさ (1 を超えてよい)。
    pub from_light: f32,
    pub to_light: f32,
}

pub struct BoltPass {
    pipeline: wgpu::RenderPipeline,
    camera: ScreenCamera,
    segments: Instances<BoltSegment>,
}

impl BoltPass {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = shader(device, "murakumo_bolt_shader", SHADER_SRC);
        let camera = ScreenCamera::new(device, false);
        let attributes = wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4, 2 => Float32x3, 3 => Float32x2];
        let pipeline = Pipeline {
            label: "murakumo_bolt",
            shader: &shader,
            entries: ("vs_main", "fs_main"),
            layouts: &[&camera.layout],
            instance: Some(per_instance::<BoltSegment>(&attributes)),
            targets: &[(LIGHT_FORMAT, blend(wgpu::BlendOperation::Max))],
            depth: None,
        }
        .create(device);
        Self { pipeline, camera, segments: Instances::new(device, "murakumo_bolt_segments", INITIAL_SEGMENTS) }
    }

    /// `proj_scale_y` は射影行列の `[1][1]` (= 1 / tan(縦の画角 / 2))。
    pub fn update_camera(&self, queue: &wgpu::Queue, view_proj: [[f32; 4]; 4], proj_scale_y: f32, size: (u32, u32)) {
        self.camera.update(queue, view_proj, proj_scale_y, size);
    }

    /// 全部を 1 回の描画命令で出す。 1 フレームに 1 回だけ呼ぶこと。
    pub fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pass: &mut wgpu::RenderPass<'_>,
        segments: &[BoltSegment],
    ) {
        self.segments.upload(device, queue, segments);
        self.segments.draw(pass, &self.pipeline, &self.camera);
    }
}

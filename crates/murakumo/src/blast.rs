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

use crate::gpu::shader;
use crate::volume::{volume_shader, Onto, Volume};

const INITIAL_BLASTS: usize = 16;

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

pub struct BlastPass(Volume<Blast>);

impl BlastPass {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = shader(device, "murakumo_blast_shader", volume_shader!("../shaders/blast.wgsl"));
        let attributes = wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4, 2 => Float32];
        Self(Volume::new(device, "murakumo_blast", &shader, &attributes, Onto::Light, INITIAL_BLASTS))
    }

    /// `proj_scale_y` は射影行列の `[1][1]` (= 1 / tan(縦の画角 / 2))。
    pub fn update_camera(&self, queue: &wgpu::Queue, view_proj: [[f32; 4]; 4], proj_scale_y: f32, size: (u32, u32)) {
        self.0.update_camera(queue, view_proj, proj_scale_y, size);
    }

    /// 爆発の絵を作る。 1 フレームに 1 回、 描画先の pass を開く前に呼ぶ。 `size` は描画先の大きさ。
    pub fn draw(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder, size: (u32, u32), blasts: &[Blast]) {
        self.0.draw(device, queue, encoder, size, blasts);
    }

    /// [`GlowPass`](crate::GlowPass) が開いた render pass に重ねる。 光を足す物より先に呼ぶ。
    pub fn composite(&self, pass: &mut wgpu::RenderPass<'_>) {
        self.0.composite(pass);
    }

    /// 面を手放す。 次の [`draw`](Self::draw) で作り直す。
    pub fn release(&mut self) {
        self.0.release();
    }
}

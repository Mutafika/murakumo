//! FlamePass — 燃え上がる炎と、 輪から立ち上る気
//!
//! 揺れながら千切れて昇る炎の中を、 画素ごとに進んで光を貯める。 `hollow` を 1 にすると、
//! 真ん中が空いた筒の壁だけが燃える。 半分の大きさで描いてから、
//! [`GlowPass`](crate::GlowPass) が開いた面へ、 光を足す物より先に移す。
//!
//! ```rust,ignore
//! flames.update_camera(&queue, view_proj, proj_scale_y, (width, height));
//! flames.draw(&device, &queue, &mut encoder, (width, height), &list);
//! let mut pass = glow.begin(&device, &mut encoder, (width, height));
//! flames.composite(&mut pass);
//! ```

use crate::gpu::shader;
use crate::volume::{volume_shader, Onto, Volume};

const INITIAL_FLAMES: usize = 8;

/// 炎 1 つ。 長さは world 単位。
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Flame {
    /// 根元の真ん中。
    pub base: [f32; 3],
    /// 炎の先が届く高さ。
    pub height: f32,
    /// 根元の半径。
    pub radius: f32,
    /// 0 = 中まで燃える炎、 1 = 筒の壁だけ。
    pub hollow: f32,
    /// どこまで燃え上がったか (0 = まだ無い、 1 = 先まで)。
    pub grown: f32,
    /// 消え具合 (0 = 燃えている、 1 = 消えた)。 根元から先に消える。
    pub worn: f32,
    /// 昇る動きの進み。 増やし続けると燃え続ける。
    pub rise: f32,
    /// 形の種。
    pub seed: f32,
    /// 明るさ。
    pub gain: f32,
    /// 芯の色と、 縁や先の色 (linear)。
    pub hot: [f32; 3],
    pub cool: [f32; 3],
}

pub struct FlamePass(Volume<Flame>);

impl FlamePass {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = shader(device, "murakumo_flame_shader", volume_shader!("../shaders/flame.wgsl"));
        let attributes = wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4, 2 => Float32x3, 3 => Float32x3, 4 => Float32x3];
        Self(Volume::new(device, "murakumo_flame", &shader, &attributes, Onto::Light, INITIAL_FLAMES))
    }

    /// `proj_scale_y` は射影行列の `[1][1]` (= 1 / tan(縦の画角 / 2))。
    pub fn update_camera(&self, queue: &wgpu::Queue, view_proj: [[f32; 4]; 4], proj_scale_y: f32, size: (u32, u32)) {
        self.0.update_camera(queue, view_proj, proj_scale_y, size);
    }

    /// 炎の絵を作る。 1 フレームに 1 回、 描画先の pass を開く前に呼ぶ。 `size` は描画先の大きさ。
    pub fn draw(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder, size: (u32, u32), flames: &[Flame]) {
        self.0.draw(device, queue, encoder, size, flames);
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

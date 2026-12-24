//! VaporPass — 日の当たる煙と雲
//!
//! いくつかの塊 ([`Lobe`]) をなめらかにつないで 1 つのもくもくした体にし、 中を画素ごとに
//! 進んで光と影を貯める。 影は体全体で落ちるので、 玉の寄せ集めには見えない。 半分の
//! 大きさで描いてから、 画面へ直に重ねる。
//!
//! ```rust,ignore
//! vapors.update_camera(&queue, view_proj, proj_scale_y, (width, height));
//! vapors.draw(&device, &queue, &mut encoder, (width, height), &list);
//! // 描画先の render pass を開いて
//! vapors.composite(&mut render_pass);
//! ```

use crate::gpu::shader;
use crate::volume::{volume_shader, Onto, Volume};

/// 1 つの体を作る塊の数の上限。 ★vapor.wgsl の `LOBES` と同じ値にする。
pub const MAX_LOBES: usize = 10;
const INITIAL_VAPORS: usize = 8;

/// 体を作る塊 1 つ。 `radius` が 0 なら無い物として扱う。
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Lobe {
    /// [`Vapor::base`] からの位置 (右、 上)。
    pub at: [f32; 2],
    pub radius: f32,
    /// 濃さ (1 = 中が見えない)。
    pub density: f32,
}

/// 煙か雲 1 つ。 長さは world 単位。
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vapor {
    pub base: [f32; 3],
    /// もくもくの大きさ (塊の半径くらい)。
    pub grain: f32,
    /// 湧き上がる動きの進み (`grain` を 1 として)。
    pub churn: f32,
    /// 崩れ具合 (0 = 塊、 1 = 千切れて消える)。
    pub worn: f32,
    /// 形の種。
    pub seed: f32,
    /// 1 なら `base` の高さで底を平らに切る。
    pub flat: f32,
    /// 日の当たる所と、 影の色 (linear)。
    pub lit: [f32; 3],
    /// 0 = 雲のように輪郭のはっきりしたこぶ、 1 = 煙のようにほどけた筋。
    pub soft: f32,
    pub shade: [f32; 3],
    pub lobes: [Lobe; MAX_LOBES],
}

pub struct VaporPass(Volume<Vapor>);

impl VaporPass {
    /// `color_format` / `depth_format` は [`composite`](Self::composite) で描き込む
    /// render pass に合わせる。
    pub fn new(device: &wgpu::Device, color_format: wgpu::TextureFormat, depth_format: Option<wgpu::TextureFormat>) -> Self {
        let shader = shader(device, "murakumo_vapor_shader", volume_shader!("../shaders/vapor.wgsl"));
        let attributes = wgpu::vertex_attr_array![
            0 => Float32x4, 1 => Float32x4, 2 => Float32x4, 3 => Float32x3,
            4 => Float32x4, 5 => Float32x4, 6 => Float32x4, 7 => Float32x4, 8 => Float32x4,
            9 => Float32x4, 10 => Float32x4, 11 => Float32x4, 12 => Float32x4, 13 => Float32x4
        ];
        let onto = Onto::Screen { color: color_format, depth: depth_format };
        Self(Volume::new(device, "murakumo_vapor", &shader, &attributes, onto, INITIAL_VAPORS))
    }

    /// `proj_scale_y` は射影行列の `[1][1]` (= 1 / tan(縦の画角 / 2))。
    pub fn update_camera(&self, queue: &wgpu::Queue, view_proj: [[f32; 4]; 4], proj_scale_y: f32, size: (u32, u32)) {
        self.0.update_camera(queue, view_proj, proj_scale_y, size);
    }

    /// 煙の絵を作る。 1 フレームに 1 回、 描画先の pass を開く前に呼ぶ。 `size` は描画先の大きさ。
    pub fn draw(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder, size: (u32, u32), vapors: &[Vapor]) {
        self.0.draw(device, queue, encoder, size, vapors);
    }

    /// 開いている render pass に重ねる。
    pub fn composite(&self, pass: &mut wgpu::RenderPass<'_>) {
        self.0.composite(pass);
    }

    /// 面を手放す。 次の [`draw`](Self::draw) で作り直す。
    pub fn release(&mut self) {
        self.0.release();
    }
}

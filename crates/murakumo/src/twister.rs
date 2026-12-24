//! TwisterPass — 竜巻: 渦を巻く土煙の漏斗、 足元の砂ぼこり、 巻き上げられる破片
//!
//! 漏斗の中を画素ごとに進んで、 土煙の濃さと影を貯める。 縞は回る向きに引き伸ばした
//! 凹凸で、 `turns` を増やすと回りながら昇る。 重いので半分の大きさで描き、 破片は
//! 漏斗の奥と手前に分けて、 そのままの細かさで描く。
//!
//! ```rust,ignore
//! twisters.update_camera(&queue, view_proj, proj_scale_y, (width, height));
//! twisters.draw(&device, &queue, &mut encoder, (width, height), &twisters, &behind, &front);
//! // 描画先の render pass を開いて
//! twisters.composite(&mut render_pass);
//! ```

use crate::gpu::{per_instance, shader, Instances, Pipeline};
use crate::volume::{volume_shader, Onto, Volume};

const INITIAL_TWISTERS: usize = 4;
const INITIAL_DEBRIS: usize = 256;

/// 竜巻 1 つ。 長さは world 単位。
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Twister {
    /// 地面に着いている所。
    pub base: [f32; 3],
    pub height: f32,
    /// 上の端の半径。
    pub radius: f32,
    /// 地面からどこまで伸びたか (0 = まだ無い、 1 = 上まで)。
    pub grown: f32,
    /// ほどけ具合 (0 = しっかり巻いている、 1 = 消えた)。
    pub worn: f32,
    /// 濃さ (1 = 向こうがほとんど見えない)。
    pub density: f32,
    /// 今までに回った数。
    pub turns: f32,
    /// 幹のうねりの進み (rad)。
    pub sway: f32,
    /// 形の種。
    pub seed: f32,
    /// 足元の土の色と、 上の方の色 (linear)。
    pub dust: [f32; 3],
    pub smoke: [f32; 3],
}

/// 見下ろす角度の (sin, cos)。 ★volume.wgsl の `LEAN` と同じ値にする。
const LEAN: (f32, f32) = (0.2588, 0.9659);

impl Twister {
    /// 高さ `h` (0 = 地面、 1 = 上の端) での、 漏斗の半径。 ★twister.wgsl の `width` と同じ式。
    pub fn width(&self, h: f32) -> f32 {
        let h = h.max(0.0);
        self.radius * (0.11 + 0.89 * h.powf(1.7)) * (1.0 - 0.45 * self.worn)
    }

    /// 高さ `h` での、 真上からの幹のずれ (右、 手前)。 ★twister.wgsl の `axis` と同じ式。
    fn axis(&self, h: f32) -> (f32, f32) {
        let bend = self.height * 0.11 * h * (0.45 + 0.55 * h) * (1.0 + 1.2 * self.worn);
        let (a, b) = (h * 3.4 - self.sway + self.seed, h * 2.7 - self.sway * 0.8 + self.seed * 1.7);
        (bend * a.sin(), bend * b.cos())
    }

    /// 幹の周りの 1 点の world 位置と、 幹より手前か。 `h` は高さ、 `turn` は回った数、
    /// `out` は幹からの離れ (その高さの半径を 1 として)。
    pub fn around(&self, h: f32, turn: f32, out: f32) -> ([f32; 3], bool) {
        let (sin, cos) = (turn * std::f32::consts::TAU).sin_cos();
        let (right, near) = self.axis(h);
        let away = self.width(h) * out;
        let (x, y, z) = (right + cos * away, h * self.height, near + sin * away);
        let [bx, by, bz] = self.base;
        ([bx + x, by + y * LEAN.1 - z * LEAN.0, bz + z * LEAN.1], sin > 0.0)
    }
}

/// 巻き上げられた破片 1 つ。 長さは world 単位。
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Debris {
    pub center: [f32; 3],
    /// 短い方の半径。
    pub width: f32,
    /// 長い方の向きと半径。
    pub along: [f32; 3],
    /// 形 (0 = 四角い板切れ、 1 = 両端の尖った葉)。
    pub leaf: f32,
    /// 色 (linear)。
    pub color: [f32; 3],
    pub opacity: f32,
}

pub struct TwisterPass {
    funnels: Volume<Twister>,
    debris: wgpu::RenderPipeline,
    behind: Instances<Debris>,
    front: Instances<Debris>,
}

impl TwisterPass {
    /// `color_format` / `depth_format` は [`composite`](Self::composite) で描き込む
    /// render pass に合わせる。
    pub fn new(
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
        depth_format: Option<wgpu::TextureFormat>,
    ) -> Self {
        let shader = shader(device, "murakumo_twister_shader", volume_shader!("../shaders/twister.wgsl"));
        let twister = wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4, 2 => Float32x3, 3 => Float32x3, 4 => Float32x3];
        let chunk = wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4, 2 => Float32x4];
        let onto = Onto::Screen { color: color_format, depth: depth_format };
        let funnels = Volume::new(device, "murakumo_twister", &shader, &twister, onto, INITIAL_TWISTERS);
        Self {
            debris: Pipeline {
                label: "murakumo_debris",
                shader: &shader,
                entries: ("vs_debris", "fs_debris"),
                layouts: &[&funnels.camera.layout],
                instance: Some(per_instance::<Debris>(&chunk)),
                targets: &[(color_format, wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING)],
                depth: depth_format,
            }
            .create(device),
            funnels,
            behind: Instances::new(device, "murakumo_debris_behind", INITIAL_DEBRIS),
            front: Instances::new(device, "murakumo_debris_front", INITIAL_DEBRIS),
        }
    }

    /// `proj_scale_y` は射影行列の `[1][1]` (= 1 / tan(縦の画角 / 2))。
    pub fn update_camera(&self, queue: &wgpu::Queue, view_proj: [[f32; 4]; 4], proj_scale_y: f32, size: (u32, u32)) {
        self.funnels.update_camera(queue, view_proj, proj_scale_y, size);
    }

    /// 漏斗の絵を作る。 1 フレームに 1 回、 描画先の pass を開く前に呼ぶ。 `behind` は漏斗の
    /// 奥、 `front` は手前に見える破片 ([`Twister::around`] で分ける)。
    #[allow(clippy::too_many_arguments)]
    pub fn draw(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        size: (u32, u32),
        twisters: &[Twister],
        behind: &[Debris],
        front: &[Debris],
    ) {
        self.behind.upload(device, queue, behind);
        self.front.upload(device, queue, front);
        self.funnels.draw(device, queue, encoder, size, twisters);
    }

    /// 奥の破片、 漏斗、 手前の破片の順に、 開いている render pass へ重ねる。
    pub fn composite(&self, pass: &mut wgpu::RenderPass<'_>) {
        self.behind.draw(pass, &self.debris, &self.funnels.camera);
        self.funnels.composite(pass);
        self.front.draw(pass, &self.debris, &self.funnels.camera);
    }

    /// 面を手放す。 次の [`draw`](Self::draw) で作り直す。
    pub fn release(&mut self) {
        self.funnels.release();
    }
}

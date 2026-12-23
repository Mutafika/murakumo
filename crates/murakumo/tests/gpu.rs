//! 実 GPU でパイプラインを作って描き、 画素で確かめる。
//!
//! シェーダは実行時まで検証されないので、 これが無いと wgpu / seimei を上げた時の
//! 食い違いが「起動したら真っ黒」として出てくる。 GPU の無い環境では何もせず通す。

use murakumo::{LayerInstance, MATERIAL_COUNT, MATERIAL_NAMES, MaterialDraw, MaterialPass, Spark, SparkPass};
use std::sync::{Arc, LazyLock, Mutex};

const N: u32 = 128;
const COLOR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

struct Gpu {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
}

fn gpu() -> Option<Gpu> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())).ok();
    let Some(adapter) = adapter else {
        eprintln!("GPU アダプタが無いのでスキップ");
        return None;
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).ok()?;
    Some(Gpu { device: Arc::new(device), queue: Arc::new(queue) })
}

impl Gpu {
    /// 透明で始めた N×N に描いて RGBA を読み戻す。
    fn draw(&self, f: impl FnOnce(&mut wgpu::RenderPass<'_>)) -> Vec<[u8; 4]> {
        let texture = |format, usage| {
            self.device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d { width: N, height: N, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | usage,
                view_formats: &[],
            })
        };
        let color = texture(COLOR, wgpu::TextureUsages::COPY_SRC);
        let depth = texture(DEPTH, wgpu::TextureUsages::empty());
        let (color_view, depth_view) = (color.create_view(&Default::default()), depth.create_view(&Default::default()));
        // 1 行 = 128 * 4 = 512 バイトで、 256 バイト境界に揃っている。
        let row = N * 4;
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (row * N) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });
            f(&mut pass);
        }
        encoder.copy_texture_to_buffer(
            color.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None },
            },
            wgpu::Extent3d { width: N, height: N, depth_or_array_layers: 1 },
        );
        self.queue.submit([encoder.finish()]);
        readback.slice(..).map_async(wgpu::MapMode::Read, |r| r.expect("map"));
        self.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
        let data = readback.slice(..).get_mapped_range().expect("mapped");
        data.chunks_exact(4).map(|p| [p[0], p[1], p[2], p[3]]).collect()
    }

    fn sparks(&self, coverage: f32, sparks: &[Spark]) -> Vec<[u8; 4]> {
        let mut pass = SparkPass::new(&self.device, COLOR, Some(DEPTH));
        pass.set_coverage(coverage);
        let (view_proj, eye) = camera();
        pass.update_camera(&self.queue, view_proj.to_cols_array_2d(), eye.to_array());
        self.draw(|rp| pass.render(&self.device, &self.queue, rp, sparks))
    }
}

/// 原点を見る透視カメラ。 z=0 の平面で縦 4 world 単位が画面いっぱい。
fn camera() -> (glam::Mat4, glam::Vec3) {
    let eye = glam::vec3(0.0, 0.0, 2.0 / (std::f32::consts::FRAC_PI_6).tan());
    let proj = glam::Mat4::perspective_rh(std::f32::consts::FRAC_PI_3, 1.0, 0.1, 100.0);
    (proj * glam::Mat4::look_at_rh(eye, glam::Vec3::ZERO, glam::Vec3::Y), eye)
}

/// world (x, y) が写る画素。
fn at(img: &[[u8; 4]], x: f32, y: f32) -> [u8; 4] {
    let px = |v: f32| ((v / 4.0 + 0.5) * N as f32) as u32;
    img[(px(-y) * N + px(x)) as usize]
}

fn lit(img: &[[u8; 4]]) -> usize {
    img.iter().filter(|p| p[..3].iter().any(|&c| c > 8)).count()
}

const DIM_RED: [f32; 3] = [0.2, 0.0, 0.0];

/// マテリアルを描く一式。 pipeline の生成が重い (初回は数秒) ので、 全テストで 1 つを使い回す。
struct Materials {
    gpu: Gpu,
    renderer: seimei::Renderer,
    pass: MaterialPass,
}

fn materials() -> Option<std::sync::MutexGuard<'static, Materials>> {
    static SHARED: LazyLock<Option<Mutex<Materials>>> = LazyLock::new(|| {
        let gpu = gpu()?;
        let mut renderer =
            seimei::Renderer::new(gpu.device.clone(), gpu.queue.clone(), COLOR, N, N).expect("renderer");
        renderer.add_mesh("sphere", &seimei::procedural::icosphere(1.0, 3), None);
        let pass = MaterialPass::new(&renderer);
        Some(Mutex::new(Materials { gpu, renderer, pass }))
    });
    let mut shared = SHARED.as_ref()?.lock().unwrap_or_else(|e| e.into_inner());
    // 前のテストの設定を引き継がない。
    let Materials { gpu, pass, .. } = &mut *shared;
    pass.update_lights(&gpu.queue, &seimei::LightUniform::default_lighting());
    (0..MATERIAL_COUNT).for_each(|k| pass.reset_params(k));
    pass.upload_params(&gpu.queue);
    reset_view(gpu, pass, 0.0);
    Some(shared)
}

/// `coverage` を決めて、 いつものカメラに戻す。
fn reset_view(gpu: &Gpu, pass: &mut MaterialPass, coverage: f32) {
    let (view_proj, eye) = camera();
    pass.set_coverage(coverage);
    pass.update_camera(&gpu.queue, &camera_uniform(view_proj, eye), 0.0);
}

fn camera_uniform(view_proj: glam::Mat4, eye: glam::Vec3) -> seimei::CameraUniform {
    seimei::CameraUniform {
        view_proj: view_proj.to_cols_array_2d(),
        position: [eye.x, eye.y, eye.z, 1.0],
        ..bytemuck::Zeroable::zeroed()
    }
}

/// `material_index` = `k`、 時刻 `age` 秒、 フォグなしの球。
fn ball(k: usize, age: f32, color: [f32; 4]) -> seimei::InstanceData {
    let mut instance = seimei::InstanceData::identity(color);
    instance.material = [age, 0.4, k as f32, -1.0];
    instance
}

impl Materials {
    /// マテリアル共通のパラメータで描く。
    fn draw(&mut self, balls: &[seimei::InstanceData]) -> Vec<[u8; 4]> {
        self.draw_with(&balls.iter().map(|&b| (b, None)).collect::<Vec<_>>())
    }

    /// 1 個ずつ別のパラメータで描く。
    fn draw_with(&mut self, balls: &[(seimei::InstanceData, Option<Params>)]) -> Vec<[u8; 4]> {
        let Materials { gpu, renderer, pass } = self;
        let mesh = renderer.get_mesh("sphere").expect("mesh");
        let draws: Vec<_> = balls
            .iter()
            .map(|&(instance, params)| MaterialDraw {
                material_index: instance.material[2] as usize,
                mesh,
                instance,
                layer: LayerInstance::none(),
                params,
            })
            .collect();
        gpu.draw(|rp| pass.render(&gpu.device, &gpu.queue, rp, &draws))
    }

    /// マテリアル共通のパラメータを変える。
    fn set_shared(&mut self, k: usize, params: Params) {
        let Materials { gpu, pass, .. } = self;
        pass.params_mut()[k] = params;
        pass.upload_params(&gpu.queue);
    }
}

type Params = [f32; murakumo::PARAMS_PER_MATERIAL];

fn material(name: &str) -> usize {
    MATERIAL_NAMES.iter().position(|&n| n == name).expect("マテリアル名")
}

/// 時間で出たり消えたりする物があるので、 どこかの時刻で見えればよい。
const AGES: [f32; 3] = [0.15, 0.4, 0.8];

#[test]
fn 全マテリアルが描ける() {
    let Some(mut m) = materials() else { return };
    let blank: Vec<_> = (0..MATERIAL_COUNT)
        .filter(|&k| AGES.iter().all(|&age| lit(&m.draw(&[ball(k, age, [1.0; 4])])) == 0))
        .map(|k| MATERIAL_NAMES[k])
        .collect();
    assert!(blank.is_empty(), "何も描かれない: {blank:?}");
}

#[test]
fn color_の_alpha_で光ごと消える() {
    let Some(mut m) = materials() else { return };
    // rgb に掛け忘れると、 消え際に光だけが残る。
    for k in 0..MATERIAL_COUNT {
        let full = m.draw(&[ball(k, 0.4, [1.0; 4])]);
        let half = m.draw(&[ball(k, 0.4, [1.0, 1.0, 1.0, 0.5])]);
        let off = |(f, h): (&[u8; 4], &[u8; 4])| (0..4).any(|c| (f[c] / 2).abs_diff(h[c]) > 1);
        assert_eq!(full.iter().zip(&half).filter(|&p| off(p)).count(), 0, "{}: 半分にならない", MATERIAL_NAMES[k]);
        let gone = m.draw(&[ball(k, 0.4, [1.0, 1.0, 1.0, 0.0])]);
        assert!(gone.iter().all(|p| *p == [0; 4]), "{}: 消えきらない", MATERIAL_NAMES[k]);
    }
}

#[test]
fn 薄い発光が背景より暗くならない() {
    let Some(mut m) = materials() else { return };
    // 青白い稲妻を中間の灰色 (128) に重ねて、 青がどこも背景を下回らない。
    // 発光に alpha を二重に掛けると、 にじみが黒い縁取りになる。
    let bolt = m.draw(&[ball(material("Lightning"), 0.4, [1.0; 4])]);
    let over_grey = |p: &[u8; 4]| p[2] as f32 + 128.0 * (1.0 - p[3] as f32 / 255.0);
    let darkest = bolt.iter().map(over_grey).fold(f32::MAX, f32::min);
    assert!(darkest > 126.0, "背景 128 に対して {darkest}");
}

#[test]
fn 主光源が当たる() {
    let Some(mut m) = materials() else { return };
    // 環境光なし、 カメラ側からの平行光 1 つ。 影の既定値が「遮られている」だと真っ黒になる。
    let mut lights = seimei::LightUniform::default_lighting();
    lights.ambient_and_count = [0.0, 0.0, 0.0, 1.0];
    lights.lights[0].direction_or_position_and_type = [0.0, 0.0, 1.0, 0.0];
    let Materials { gpu, pass, .. } = &mut *m;
    pass.update_lights(&gpu.queue, &lights);
    let rock = m.draw(&[ball(material("Rock"), 0.4, [1.0; 4])]); // 自発光が無い物で見る
    assert!(at(&rock, 0.0, 0.0)[0] > 40, "{:?}", at(&rock, 0.0, 0.0));
}

/// 単位球の中をレイマーチするマテリアル。
const VOLUMES: [&str; 8] = ["Fire", "Smoke", "Lightning", "Cloud", "Explosion", "Tornado", "Blood", "Aura"];

#[test]
fn 体積は_mesh_の拡大縮小に付いてくる() {
    let Some(mut m) = materials() else { return };
    let (_, eye) = camera();
    // 全体を s 倍してカメラも s 倍離せば、 同じ絵になる。 0.05 は hanabifx の最小半径。
    let mut shot = |k, s: f32| {
        let proj = glam::Mat4::perspective_rh(std::f32::consts::FRAC_PI_3, 1.0, 0.1 * s, 100.0 * s);
        let view_proj = proj * glam::Mat4::look_at_rh(eye * s, glam::Vec3::ZERO, glam::Vec3::Y);
        let Materials { gpu, pass, .. } = &mut *m;
        pass.update_camera(&gpu.queue, &camera_uniform(view_proj, eye * s), 0.0);
        let mut instance = ball(k, 0.4, [1.0; 4]);
        instance.model = glam::Mat4::from_scale(glam::Vec3::splat(s)).to_cols_array_2d();
        m.draw(&[instance])
    };
    for name in VOLUMES {
        let one = shot(material(name), 1.0);
        for s in [0.05, 0.5, 4.0] {
            let scaled = shot(material(name), s);
            let off = one.iter().zip(&scaled).filter(|(a, b)| (0..4).any(|c| a[c].abs_diff(b[c]) > 8)).count();
            // 輪郭の画素は丸め誤差で揺れるので、 少しだけ許す。
            assert!(off * 100 < lit(&one).max(100), "{name} x{s}: {off} 画素が違う (見えている {} 画素)", lit(&one));
        }
    }
}

#[test]
fn 外へ広がる体積が_mesh_の輪郭で切れない() {
    let Some(mut m) = materials() else { return };
    // 半径 1 の mesh の輪郭より外 (画面の中心から測る) に描かれた画素の数。
    let (view_proj, eye) = camera();
    let edge = {
        let half_angle = (1.0 / eye.length()).asin();
        let tangent = eye.normalize() * half_angle.sin() + eye.any_orthonormal_vector() * half_angle.cos();
        let p = view_proj.project_point3(tangent);
        (p.x * p.x + p.y * p.y).sqrt() * N as f32 / 2.0
    };
    let mut outside = |name, slider: &str, value| {
        let k = material(name);
        let mut params = murakumo::default_values(k);
        params[murakumo::material_params(k).iter().position(|p| p.name == slider).expect("slider")] = value;
        let img = m.draw_with(&[(ball(k, 0.4, [1.0; 4]), Some(params))]);
        let far = |i: usize| {
            let (x, y) = ((i as u32 % N) as f32 + 0.5, (i as u32 / N) as f32 + 0.5);
            (x - N as f32 / 2.0).hypot(y - N as f32 / 2.0) > edge + 2.0
        };
        img.iter().enumerate().filter(|&(i, p)| far(i) && p[3] > 8).count()
    };
    assert!(outside("Aura", "Radius", 1.5) > 50, "Aura");
    assert!(outside("Blood", "Speed", 1.5) > 20, "Blood");
    assert_eq!(outside("Fire", "Height", 1.0), 0, "広がらない物は mesh の中");
}

#[test]
fn カメラが体積の中に入っても消えない() {
    let Some(mut m) = materials() else { return };
    let eye = glam::vec3(0.0, 0.1, 0.5);
    let proj = glam::Mat4::perspective_rh(std::f32::consts::FRAC_PI_3, 1.0, 0.1, 100.0);
    let view_proj = proj * glam::Mat4::look_at_rh(eye, glam::Vec3::ZERO, glam::Vec3::Y);
    let Materials { gpu, pass, .. } = &mut *m;
    pass.update_camera(&gpu.queue, &camera_uniform(view_proj, eye), 0.0);
    let gone: Vec<_> = VOLUMES
        .into_iter()
        .filter(|name| AGES.iter().all(|&age| lit(&m.draw(&[ball(material(name), age, [1.0; 4])])) == 0))
        .collect();
    assert!(gone.is_empty(), "中から見えない: {gone:?}");
}

#[test]
fn 半透明は渡した順によらず奥から描く() {
    let Some(mut m) = materials() else { return };
    let at_z = |z: f32, color| {
        let mut b = ball(material("Cloud"), 0.4, color);
        b.model = glam::Mat4::from_translation(glam::vec3(0.0, 0.0, z)).to_cols_array_2d();
        b
    };
    let (near_red, far_blue) = (at_z(0.8, [1.0, 0.1, 0.1, 1.0]), at_z(-0.8, [0.1, 0.1, 1.0, 1.0]));
    let img = m.draw(&[near_red, far_blue]);
    assert!(img == m.draw(&[far_blue, near_red]), "渡した順で絵が変わる");
    let [r, _, b, _] = at(&img, 0.0, 0.0);
    assert!(r > b, "手前の赤が勝つ (r {r} / b {b})");
}

#[test]
fn インスタンス別のパラメータは共通の設定と同じ絵になる() {
    let Some(mut m) = materials() else { return };
    for k in 0..MATERIAL_COUNT {
        let mut custom = murakumo::default_values(k);
        for (value, spec) in custom.iter_mut().zip(murakumo::material_params(k)) {
            *value = spec.min + (spec.max - spec.min) * 0.7;
        }
        let own = m.draw_with(&[(ball(k, 0.4, [1.0; 4]), Some(custom))]);
        m.set_shared(k, custom);
        assert!(own == m.draw(&[ball(k, 0.4, [1.0; 4])]), "{}", MATERIAL_NAMES[k]);
    }
}

#[test]
fn 同じ炎を違う色で同時に出せる() {
    let Some(mut m) = materials() else { return };
    let fire = material("Fire");
    let slot = murakumo::material_params(fire).iter().position(|p| p.name == "Hue").expect("Hue");
    let flame = |x: f32, hue| {
        let mut b = ball(fire, 0.4, [1.0; 4]);
        b.model = glam::Mat4::from_translation(glam::vec3(x, 0.0, 0.0)).to_cols_array_2d();
        let mut params = murakumo::default_values(fire);
        params[slot] = hue;
        (b, Some(params))
    };
    let img = m.draw_with(&[flame(-0.9, 0.0), flame(0.9, 0.66)]);
    let ([r, _, b, _], [r2, _, b2, _]) = (at(&img, -0.9, 0.0), at(&img, 0.9, 0.0));
    assert!(r > b && b2 > r2, "左 r{r} b{b} / 右 r{r2} b{b2}");
}

#[test]
fn coverage_は光の色を変えずに下を隠す() {
    let Some(mut m) = materials() else { return };
    for name in ["Bubble", "Glass", "Lightning", "Slash"] {
        let k = material(name);
        let mut shot = |coverage| {
            let Materials { gpu, pass, .. } = &mut *m;
            reset_view(gpu, pass, coverage);
            m.draw(&[ball(k, AGES[0], [1.0; 4])]) // Slash は早く消える
        };
        let (thin, covered) = (shot(0.0), shot(1.0));
        assert!(thin.iter().zip(&covered).all(|(a, b)| a[..3] == b[..3]), "{name}: 黒い背景での色が変わる");
        // sRGB の値で合成する窓では rgb がこの分だけ明るくなる。 隠す量が足りないと白く飛ぶ。
        let hidden = |p: &[u8; 4]| {
            // どちらも 8bit に丸めた後の値なので、 丸める前にあり得た下限どうしで比べる。
            let brightest = (p[..3].iter().copied().max().unwrap_or(0) as f32 - 0.5).max(0.0) / 255.0;
            (p[3] as f32 + 0.5) / 255.0 >= brightest.powf(1.0 / 2.2)
        };
        let short: Vec<_> = covered.iter().filter(|p| !hidden(p)).take(5).collect();
        assert!(short.is_empty(), "{name}: 隠す量が足りない {short:?}");
        assert!(!thin.iter().all(hidden), "{name}: 元から足りているなら、 この確認に意味がない");
    }
}

#[test]
fn 点の火花は丸く光って外へ薄れる() {
    let Some(gpu) = gpu() else { return };
    let img = gpu.sparks(0.0, &[Spark::dot([0.0; 3], 0.8, [1.0, 0.2, 0.2], 1.0)]);
    let (center, edge) = (at(&img, 0.0, 0.0)[0], at(&img, 0.0, 0.4)[0]);
    assert!(center > 200, "中心 {center}");
    assert!(edge > 0 && edge < center / 2, "縁 {edge}");
    // 上下左右で同じ明るさ = 半円に欠けていない (尾の側が暗くなっていない)。
    for (x, y) in [(0.4, 0.0), (-0.4, 0.0), (0.0, -0.4)] {
        assert!(at(&img, x, y)[0].abs_diff(edge) <= 6, "({x}, {y}) = {:?} / {edge}", at(&img, x, y));
    }
    assert_eq!(at(&img, 1.5, 1.5), [0; 4], "離れた所は透明のまま");
}

#[test]
fn 重なるほど明るくなる() {
    let Some(gpu) = gpu() else { return };
    let one = Spark::dot([0.0; 3], 0.8, DIM_RED, 0.3);
    let single = at(&gpu.sparks(0.0, &[one]), 0.0, 0.0)[0];
    let triple = at(&gpu.sparks(0.0, &[one; 3]), 0.0, 0.0)[0];
    assert!(single > 0);
    assert!(triple as u32 >= single as u32 * 3 - 4, "1 枚 {single} → 3 枚 {triple}");
}

#[test]
fn coverage_が_alpha_を決める() {
    let Some(gpu) = gpu() else { return };
    let spark = Spark::dot([0.0; 3], 0.8, [1.0; 3], 1.0);
    assert_eq!(at(&gpu.sparks(0.0, &[spark]), 0.0, 0.0)[3], 0, "加算だけなら下を隠さない");
    let half = at(&gpu.sparks(0.5, &[spark]), 0.0, 0.0)[3];
    assert!((118..=138).contains(&half), "{half}");
}

#[test]
fn 帯は曲がって尾へ向かって薄れる() {
    let Some(gpu) = gpu() else { return };
    // 頭が右、 中間が上に膨らみ、 尾が左。
    let spark = Spark::streak([[1.2, 0.0, 0.0], [0.0, 0.8, 0.0], [-1.2, 0.0, 0.0]], 0.3, [1.0; 3], [1.0; 3], 1.0);
    let img = gpu.sparks(0.0, &[spark]);
    let (head, mid, straight) = (at(&img, 1.2, 0.0)[0], at(&img, 0.0, 0.8)[0], at(&img, 0.0, 0.0)[0]);
    let near_tail = at(&img, -1.0, 0.24)[0];
    assert!(head > mid && mid > near_tail, "頭 {head} > 中 {mid} > 尾 {near_tail}");
    assert!(mid > 30, "中間点を通る ({mid})");
    assert_eq!(straight, 0, "頭と尾を直線で結ばない");
}

#[test]
fn 初期容量を超えても全部描く() {
    let Some(gpu) = gpu() else { return };
    // 初期容量 (256) より多い粒を格子に並べ、 最後の 1 粒まで光ること。
    const SIDE: usize = 20;
    let pos = |i: usize| [(i % SIDE) as f32 * 0.18 - 1.7, (i / SIDE) as f32 * 0.18 - 1.7, 0.0];
    let sparks: Vec<Spark> =
        (0..SIDE * SIDE).map(|i| Spark::dot(pos(i), 0.09, [1.0; 3], 2.0)).collect();
    let img = gpu.sparks(0.0, &sparks);
    for i in [0, 255, 256, SIDE * SIDE - 1] {
        let [x, y, _] = pos(i);
        assert!(at(&img, x, y)[0] > 40, "{i} 番目 {:?}", at(&img, x, y));
    }
}

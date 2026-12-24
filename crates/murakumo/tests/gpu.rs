//! 実 GPU でパイプラインを作って描き、 画素で確かめる。
//!
//! シェーダは実行時まで検証されないので、 これが無いと wgpu / seimei を上げた時の
//! 食い違いが「起動したら真っ黒」として出てくる。 GPU の無い環境では何もせず通す。

use murakumo::{
    Blast, BlastPass, BoltPass, BoltSegment, Debris, Drop, EmberPass, Emitter, Flame, FlamePass, GlowPass, LayerInstance, LiquidPass,
    Lobe, MaterialDraw,
    MaterialPass, Ripple, SoapBubble, SoapPass, Spark, SparkPass, Twister,
    TwisterPass, Vapor, VaporPass, MATERIAL_COUNT, MATERIAL_NAMES, MAX_LOBES,
};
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
        self.draw_to(COLOR, f)
    }

    /// [`draw`](Self::draw) の、 描画先の形式を選べる版。
    fn draw_to(&self, format: wgpu::TextureFormat, f: impl FnOnce(&mut wgpu::RenderPass<'_>)) -> Vec<[u8; 4]> {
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
        let color = texture(format, wgpu::TextureUsages::COPY_SRC);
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
    format: wgpu::TextureFormat,
    renderer: seimei::Renderer,
    pass: MaterialPass,
}

/// `format` に描く一式。 光・パラメータ・カメラは [`materials`] と同じ既定。
fn materials_for(format: wgpu::TextureFormat) -> Option<Materials> {
    let gpu = gpu()?;
    let mut renderer = seimei::Renderer::new(gpu.device.clone(), gpu.queue.clone(), format, N, N).expect("renderer");
    renderer.add_mesh("sphere", &seimei::procedural::icosphere(1.0, 3), None);
    renderer.add_mesh("card", &seimei::procedural::plane(CARD, CARD, 1, 1), None);
    let pass = MaterialPass::new(&renderer);
    let mut materials = Materials { gpu, format, renderer, pass };
    materials.reset();
    Some(materials)
}

fn materials() -> Option<std::sync::MutexGuard<'static, Materials>> {
    static SHARED: LazyLock<Option<Mutex<Materials>>> = LazyLock::new(|| materials_for(COLOR).map(Mutex::new));
    let mut shared = SHARED.as_ref()?.lock().unwrap_or_else(|e| e.into_inner());
    shared.reset(); // 前のテストの設定を引き継がない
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

/// 板の一辺。
const CARD: f32 = 3.0;

/// [`ball`] の、 こちらを向いて立つ板の版。 mesh は `"card"`。
fn card(k: usize, age: f32) -> seimei::InstanceData {
    let mut instance = ball(k, age, [1.0; 4]);
    instance.model = glam::Mat4::from_rotation_x(std::f32::consts::FRAC_PI_2).to_cols_array_2d();
    instance
}

/// `material_index` = `k`、 時刻 `age` 秒、 フォグなしの球。
fn ball(k: usize, age: f32, color: [f32; 4]) -> seimei::InstanceData {
    let mut instance = seimei::InstanceData::identity(color);
    instance.material = [age, 0.4, k as f32, -1.0];
    instance
}

impl Materials {
    fn reset(&mut self) {
        let Materials { gpu, pass, .. } = self;
        pass.update_lights(&gpu.queue, &seimei::LightUniform::default_lighting());
        (0..MATERIAL_COUNT).for_each(|k| pass.reset_params(k));
        pass.upload_params(&gpu.queue);
        reset_view(gpu, pass, 0.0);
    }

    /// マテリアル共通のパラメータで描く。
    fn draw(&mut self, balls: &[seimei::InstanceData]) -> Vec<[u8; 4]> {
        self.draw_with(&balls.iter().map(|&b| (b, None)).collect::<Vec<_>>())
    }

    /// 1 個ずつ別のパラメータで描く。
    fn draw_with(&mut self, balls: &[(seimei::InstanceData, Option<Params>)]) -> Vec<[u8; 4]> {
        self.draw_seeded(&balls.iter().map(|&(b, params)| (b, params, 0.0)).collect::<Vec<_>>())
    }

    /// 1 個ずつ別のパラメータと種で描く。
    fn draw_seeded(&mut self, balls: &[(seimei::InstanceData, Option<Params>, f32)]) -> Vec<[u8; 4]> {
        self.draw_mesh("sphere", balls)
    }

    fn draw_mesh(&mut self, mesh: &str, balls: &[(seimei::InstanceData, Option<Params>, f32)]) -> Vec<[u8; 4]> {
        let Materials { gpu, format, renderer, pass } = self;
        let mesh = renderer.get_mesh(mesh).expect("mesh");
        let draws: Vec<_> = balls
            .iter()
            .map(|&(instance, params, seed)| MaterialDraw {
                material_index: instance.material[2] as usize,
                mesh,
                instance,
                layer: LayerInstance::none(),
                params,
                seed,
            })
            .collect();
        gpu.draw_to(*format, |rp| pass.render(&gpu.device, &gpu.queue, rp, &draws))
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
        let img = m.draw_with(&[(ball(k, 0.4, [1.0; 4]), Some(with_slider(k, slider, value)))]);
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

/// `k` の `slider` だけを `value` にした既定値。
fn with_slider(k: usize, slider: &str, value: f32) -> Params {
    let mut params = murakumo::default_values(k);
    params[murakumo::material_params(k).iter().position(|p| p.name == slider).expect("slider")] = value;
    params
}

#[test]
fn 種が違えば同じ時刻でも違う形になる() {
    let Some(mut m) = materials() else { return };
    for name in VOLUMES {
        let k = material(name);
        // 時間で出たり消えたりする物があるので、 一番よく見える時刻で比べる。
        let age = AGES.into_iter().max_by_key(|&age| lit(&m.draw(&[ball(k, age, [1.0; 4])]))).unwrap();
        let mut shot = |seed| m.draw_seeded(&[(ball(k, age, [1.0; 4]), None, seed)]);
        let first = shot(1.0);
        assert!(first == shot(1.0), "{name}: 同じ種なのに絵が変わる");
        for seed in [0.0, 2.0] {
            let other = shot(seed);
            let off = first.iter().zip(&other).filter(|(a, b)| (0..4).any(|c| a[c].abs_diff(b[c]) > 8)).count();
            assert!(off * 10 > lit(&first), "{name}: 種 1 と {seed} が同じ形 ({off} 画素しか違わない)");
        }
    }
}

#[test]
fn 竜巻は地面で細く雲へ向かって開く() {
    let Some(mut m) = materials() else { return };
    let img = m.draw(&[ball(material("Tornado"), 0.4, [1.0; 4])]);
    // 高さ y で、 はっきり見える画素が横に何個並ぶか。
    let width = |y: f32| {
        let row = ((-y / 4.0 + 0.5) * N as f32) as usize;
        img[row * N as usize..][..N as usize].iter().filter(|p| p[3] > 60).count()
    };
    let (waist, top) = (width(-0.15), width(0.7));
    assert!(waist > 0 && waist * 2 < top, "腰 {waist} / 雲の下 {top}");
}

#[test]
fn 水の玉は上から見ても欠けない() {
    let Some(mut m) = materials() else { return };
    // 平らな池は縁で消えるが、 球には縁が無い。 球のてっぺんは面が水平なので、
    // 面の向きだけで池と見分けると、 原点から離れた球のてっぺんに穴が開く。
    for x in [-1.5, 0.0, 1.5] {
        let center = glam::vec3(x, 0.0, 0.0);
        let eye = center + glam::vec3(0.0, 3.4, 0.5);
        let proj = glam::Mat4::perspective_rh(std::f32::consts::FRAC_PI_3, 1.0, 0.1, 100.0);
        let view_proj = proj * glam::Mat4::look_at_rh(eye, center, glam::Vec3::Y);
        let Materials { gpu, pass, .. } = &mut *m;
        pass.update_camera(&gpu.queue, &camera_uniform(view_proj, eye), 0.0);
        let mut b = ball(material("Water"), 0.4, [1.0; 4]);
        b.model = glam::Mat4::from_translation(center).to_cols_array_2d();
        let top = at(&m.draw(&[b]), 0.0, 0.0);
        assert!(top[3] > 200, "x = {x}: {top:?}");
    }
}

#[test]
fn hue_は赤緑青の順に回る() {
    let Some(mut m) = materials() else { return };
    // Lightning は紫〜水色、 Blood は赤の周りだけを動かす別の目盛り。
    // Aurora は色相を 1/3 ずつずらした 3 色を混ぜるので、 回しても全体の色は変わらない。
    let skip = ["Lightning", "Blood", "Aurora"].map(material);
    let has_hue = |k: &usize| murakumo::material_params(*k).iter().any(|p| p.name == "Hue");
    for k in (0..MATERIAL_COUNT).filter(has_hue).filter(|k| !skip.contains(k)) {
        // 絵全体で、 緑が青よりどれだけ多いか。 Portal のように色相をずらした色を混ぜる
        // 物もあるので、 片方の絵だけでは決めない。
        let mut greener = |hue| {
            let img = m.draw_with(&[(ball(k, AGES[0], [1.0; 4]), Some(with_slider(k, "Hue", hue)))]);
            let sum = |c: usize| img.iter().map(|p| f64::from(p[c])).sum::<f64>();
            (sum(1) - sum(2)) / (sum(0) + sum(1) + sum(2))
        };
        let (green, blue) = (greener(1.0 / 3.0), greener(2.0 / 3.0));
        assert!(green > blue + 0.02, "{}: 緑 {green:.2} / 青 {blue:.2}", MATERIAL_NAMES[k]);
    }
}

#[test]
fn 光る模様は板の四角い端を見せない() {
    let Some(mut m) = materials() else { return };
    // 板の外周の内側ひと回り (画素の座標)。
    let px = |v: f32| ((v / 4.0 + 0.5) * N as f32) as u32;
    let (near, far) = (px(-CARD / 2.0) + 1, px(CARD / 2.0) - 2);
    let rim = |img: &[[u8; 4]]| {
        let on = |a: u32, b: u32| img[(a * N + b) as usize].into_iter().max().unwrap_or(0);
        (near..=far).flat_map(|i| [on(i, near), on(i, far), on(near, i), on(far, i)]).max().unwrap_or(0)
    };
    for name in ["Portal", "Grid", "Aurora", "Neon", "Slash", "Summon"] {
        let k = material(name);
        let params = (name == "Grid").then(|| with_slider(k, "Fade", 1.0));
        let shots = AGES.map(|age| m.draw_mesh("card", &[(card(k, age), params, 0.0)]));
        assert!(shots.iter().any(|img| lit(img) > 200), "{name}: 板に映っていない");
        let worst = shots.iter().map(|img| rim(img)).max();
        assert!(worst < Some(10), "{name}: 端に {worst:?} 残る");
    }
}

#[test]
fn ガラスは透けたまま光を映してきらめく() {
    let Some(mut m) = materials() else { return };
    let img = m.draw(&[ball(material("Glass"), 0.4, [1.0; 4])]);
    let glint = img.iter().filter(|p| p[..3].iter().all(|&c| c > 200)).count();
    assert!(glint > 10, "映り込みが {glint} 画素しか無い");
    assert!(at(&img, 0.0, 0.0)[3] < 128, "真ん中が透けない {:?}", at(&img, 0.0, 0.0));
}

#[test]
fn 紙は左下から赤く燃え広がる() {
    let Some(mut m) = materials() else { return };
    let k = material("Dissolve");
    let mut burnt = |threshold| {
        let mut params = with_slider(k, "Auto", 0.0);
        params[0] = threshold; // Threshold
        m.draw_mesh("card", &[(card(k, 0.4), Some(params), 0.0)])
    };
    let left = |img: &[[u8; 4]]| img.iter().filter(|p| p[3] > 128).count();
    let [early, half, late] = [0.2, 0.5, 0.8].map(&mut burnt);
    assert!(left(&early) > left(&half) && left(&half) > left(&late), "{} → {} → {}", left(&early), left(&half), left(&late));
    assert!(at(&half, -1.3, -1.3)[3] == 0 && at(&half, 1.3, 1.3)[3] == 255, "左下から右上へ燃える");
    let ember = half.iter().filter(|p| p[0] > 150 && p[1] < p[0] / 4 * 3 && p[2] < p[0] / 2).count();
    assert!(ember > 50, "燃え際の赤い所が {ember} 画素しか無い");
}

#[test]
fn 岩の模様は物と一緒に回る() {
    let Some(mut m) = materials() else { return };
    // 光の向きで変わらないよう、 環境光だけで見る。
    let mut lights = seimei::LightUniform::default_lighting();
    lights.ambient_and_count = [3.0, 3.0, 3.0, 0.0];
    let Materials { gpu, pass, .. } = &mut *m;
    pass.update_lights(&gpu.queue, &lights);
    let still = ball(material("Rock"), 0.4, [1.0; 4]);
    let mut turned = still;
    turned.model = glam::Mat4::from_rotation_z(std::f32::consts::FRAC_PI_2).to_cols_array_2d();
    let (still, turned) = (m.draw(&[still]), m.draw(&[turned]));
    // 絵のほうを 90° 回して重ねた時と、 回さずに重ねた時の差。
    let n = N as usize;
    let gap = |from: &dyn Fn(usize, usize) -> usize| -> u32 {
        (0..n * n).map(|i| u32::from(turned[i][0].abs_diff(still[from(i / n, i % n)][0]))).sum()
    };
    let (along, against) = (gap(&|row, col| col * n + n - 1 - row), gap(&|row, col| row * n + col));
    assert!(along * 2 < against, "一緒に回した差 {along} / 回さない差 {against}");
}

#[test]
fn 描画先が_srgb_形式でも同じ色に見える() {
    let Some(mut m) = materials() else { return };
    let Some(mut srgb) = materials_for(wgpu::TextureFormat::Rgba8UnormSrgb) else { return };
    // 重ねる相手が無い不透明な物なら、 画面に出る値がそのまま比べられる。
    // シェーダが変換してから描画先がもう一度変換すると、 中間の色が 50 以上明るくなる。
    for name in ["Rock", "Metal", "Ice", "Skin"] {
        let ball = [ball(material(name), 0.4, [1.0; 4])];
        let (plain, encoded) = (m.draw(&ball), srgb.draw(&ball));
        let worst = plain.iter().zip(&encoded).flat_map(|(a, b)| (0..3).map(|c| a[c].abs_diff(b[c]))).max();
        // 2.2 乗と sRGB の式の違いで、 暗い所は少しずれる。
        assert!(worst < Some(12), "{name}: {worst:?}");
    }
}

#[test]
fn 同じ炎を違う色で同時に出せる() {
    let Some(mut m) = materials() else { return };
    let fire = material("Fire");
    let flame = |x: f32, hue| {
        let mut b = ball(fire, 0.4, [1.0; 4]);
        b.model = glam::Mat4::from_translation(glam::vec3(x, 0.0, 0.0)).to_cols_array_2d();
        (b, Some(with_slider(fire, "Hue", hue)))
    };
    let img = m.draw_with(&[flame(-0.9, 0.0), flame(0.9, 0.66)]);
    let ([r, _, b, _], [r2, _, b2, _]) = (at(&img, -0.9, 0.0), at(&img, 0.9, 0.0));
    assert!(r > b && b2 > r2, "左 r{r} b{b} / 右 r{r2} b{b2}");
}

#[test]
fn coverage_は光の色を変えずに下を隠す() {
    // sRGB の値で合成する窓で起きる事なので、 描画先も sRGB 形式。
    let Some(mut m) = materials_for(wgpu::TextureFormat::Rgba8UnormSrgb) else { return };
    for name in ["Bubble", "Glass", "Lightning", "Slash"] {
        let k = material(name);
        let mut shot = |coverage| {
            let Materials { gpu, pass, .. } = &mut m;
            reset_view(gpu, pass, coverage);
            m.draw(&[ball(k, AGES[0], [1.0; 4])]) // Slash は早く消える
        };
        let (thin, covered) = (shot(0.0), shot(1.0));
        assert!(thin.iter().zip(&covered).all(|(a, b)| a[..3] == b[..3]), "{name}: 黒い背景での色が変わる");
        // 窓の合成は rgb + 下 * (1 - alpha)。 隠す量が光の明るさに足りないと白く飛ぶ。
        // 2.2 乗と sRGB の式の違いで少しずれる分を許す。
        let hidden = |p: &[u8; 4]| p[3].saturating_add(12) >= p[..3].iter().copied().max().unwrap_or(0);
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
fn 暗い粒は芯まで色を保つ() {
    let Some(gpu) = gpu() else { return };
    // 赤に対する緑の割合。 明るい粒の芯は白く飛び、 暗い粒は赤いまま。
    let green = |brightness: f32| {
        let p = at(&gpu.sparks(0.0, &[Spark::dot([0.0; 3], 0.8, [1.0, 0.0, 0.0], brightness)]), 0.0, 0.0);
        p[1] as f32 / p[0].max(1) as f32
    };
    let (dim, bright) = (green(0.1), green(1.0));
    assert!(dim < 0.4, "暗い粒 {dim}");
    assert!(bright > 0.5, "明るい粒 {bright}");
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

/// 花火の光: 貯めて、 にじませて、 `background` の上に現像した絵。
fn fireworks(gpu: &Gpu, format: wgpu::TextureFormat, bloom: f32, emitters: &[Emitter]) -> Vec<[u8; 4]> {
    let mut glow = GlowPass::new(&gpu.device, format, Some(DEPTH));
    glow.set_bloom(bloom);
    develop(gpu, format, glow, emitters)
}

fn develop(gpu: &Gpu, format: wgpu::TextureFormat, mut glow: GlowPass, emitters: &[Emitter]) -> Vec<[u8; 4]> {
    let mut embers = EmberPass::new(&gpu.device);
    let (view_proj, _) = camera();
    // view は回転を含まないので、 射影の [1][1] は view_proj からそのまま取れる。
    embers.update_camera(&gpu.queue, view_proj.to_cols_array_2d(), view_proj.y_axis.y, (N, N));
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    {
        let mut pass = glow.begin(&gpu.device, &mut encoder, (N, N));
        embers.render(&gpu.device, &gpu.queue, &mut pass, emitters);
    }
    glow.blur(&mut encoder);
    gpu.queue.submit([encoder.finish()]);
    gpu.draw_to(format, |pass| glow.composite(&gpu.queue, pass))
}

/// 動かずに光るだけの粒。
fn still(color: [f32; 3]) -> Emitter {
    Emitter { age: 0.1, burn_s: 1.0, head_color: color, head_width: 0.15, ..Default::default() }
}

#[test]
fn 重なった光は足されて白へ寄る() {
    let Some(gpu) = gpu() else { return };
    let red = still([1.0, 0.1, 0.05]);
    let one = fireworks(&gpu, COLOR, 0.0, &[red]);
    let many = fireworks(&gpu, COLOR, 0.0, &[red; 30]);
    let (a, b) = (at(&one, 0.0, 0.0), at(&many, 0.0, 0.0));
    assert!(a[0] > 120 && a[1] < a[0] / 2, "1 つなら赤い {a:?}");
    assert!(b[0] > 250 && b[1] > 200 && b[2] > 200, "重なれば白く飛ぶ {b:?}");
}

#[test]
fn 白へ寄る度合いを下げると_明るくても色が残る() {
    let Some(gpu) = gpu() else { return };
    let shot = |whiten| {
        let mut glow = GlowPass::new(&gpu.device, COLOR, Some(DEPTH));
        glow.set_bloom(0.0);
        glow.set_whiten(whiten);
        at(&develop(&gpu, COLOR, glow, &[still([1.0, 0.1, 0.05]); 30]), 0.0, 0.0)
    };
    let [none, half, full] = [0.0, 0.5, 1.0].map(shot);
    assert!(none[0] > 250 && half[0] > 250 && full[0] > 250, "明るさは変わらない {none:?} {half:?} {full:?}");
    assert!(none[1] < 110, "0 なら赤いまま {none:?}");
    assert!(none[1] + 20 < half[1] && half[1] + 20 < full[1], "上げるほど白い {none:?} {half:?} {full:?}");
}

#[test]
fn 強い光は周りににじむ() {
    let Some(gpu) = gpu() else { return };
    let sun = still([60.0, 40.0, 20.0]);
    let away = |img: &[[u8; 4]]| at(img, 0.5, 0.0)[0];
    let (sharp, soft) = (fireworks(&gpu, COLOR, 0.0, &[sun]), fireworks(&gpu, COLOR, 0.3, &[sun]));
    assert_eq!(away(&sharp), 0, "にじませなければ外は光らない");
    assert!(away(&soft) > 20, "にじむ {}", away(&soft));
}

#[test]
fn 明るい背景を暗く汚さない() {
    // 透明ウィンドウの合成 (画面の値のまま premultiplied) を再現して、 どの画素も
    // 背景の一番暗い成分を下回らないことを見る。 にじみの裾が特に危ない。
    let Some(gpu) = gpu() else { return };
    for format in [COLOR, wgpu::TextureFormat::Rgba8UnormSrgb] {
        let img = fireworks(&gpu, format, 0.3, &[still([20.0, 19.0, 18.0])]);
        assert!(lit(&img) > 200, "描けている");
        for p in &img {
            let shown = 240.0 * (1.0 - p[3] as f32 / 255.0) + p[0] as f32;
            assert!(shown >= 238.0, "{format:?}: {p:?} が背景 240 を {shown} に暗くした");
        }
    }
}

#[test]
fn 火の粉は通った道に残り_時間が経つと消える() {
    let Some(gpu) = gpu() else { return };
    let flying = |age| Emitter {
        origin: [-1.5, 0.0, 0.0], velocity: [3.0, 0.0, 0.0], drag: 0.0, age,
        burn_s: 1.0, shed_s: 1.0, ember_color: [6.0, 3.0, 1.0], ember_width: 0.05,
        rate: 400.0, life: 0.8, seed: 5, ..Default::default()
    };
    let n = |age| lit(&fireworks(&gpu, COLOR, 0.0, &[flying(age)]));
    let (mid, late, gone) = (n(0.9), n(1.5), n(1.81));
    assert!(mid > 100, "尾が見える {mid}");
    assert!(late < mid, "だんだん消える {late} < {mid}");
    assert_eq!(gone, 0);
    assert_eq!(fireworks(&gpu, COLOR, 0.0, &[flying(0.9)]), fireworks(&gpu, COLOR, 0.0, &[flying(0.9)]), "同じ時刻なら同じ絵");
}

#[test]
fn 芯のある頭は_真ん中だけまぶしく縁に色が残る() {
    let Some(gpu) = gpu() else { return };
    let shot = |core| {
        let e = Emitter { core, head_width: 0.4, ..still([9.0, 0.4, 0.3]) };
        fireworks(&gpu, COLOR, 0.0, &[e])
    };
    let (flat, cored) = (shot(0.0), shot(1.0));
    let dazzling = |img: &[[u8; 4]]| img.iter().filter(|p| p[0] > 250).count();
    assert!(dazzling(&cored) > 0 && dazzling(&cored) * 3 < dazzling(&flat), "{} / {}", dazzling(&cored), dazzling(&flat));
    assert!(at(&cored, 0.0, 0.0)[1] > at(&flat, 0.0, 0.0)[1], "芯は白に近い");
    let rim = at(&cored, 0.2, 0.0);
    assert!(rim[0] > 60 && rim[1] < rim[0] / 2, "縁は赤い {rim:?}");
}

#[test]
fn 頭は自分の色の筋を_後ろへ先細りに引く() {
    let Some(gpu) = gpu() else { return };
    let shot = |streak_s| {
        let e = Emitter {
            origin: [-1.5, 0.0, 0.0], velocity: [3.0, 0.0, 0.0], age: 0.8, streak_s, core: 1.0,
            ..still([0.3, 9.0, 0.3])
        };
        fireworks(&gpu, COLOR, 0.0, &[e])
    };
    let (plain, streaked) = (shot(0.0), shot(0.5));
    // 頭は x = 0.9。 筋は 1.5 手前まで伸びる。
    let green = |img: &[[u8; 4]], x| at(img, x, 0.0)[1];
    assert_eq!(green(&plain, 0.3), 0, "引かなければ後ろは暗い");
    let (near, far) = (green(&streaked, 0.5), green(&streaked, -0.1));
    assert!(near > far && far > 10, "頭から離れるほど暗い {near} / {far}");
    assert!(at(&streaked, 0.5, 0.0)[0] < near / 2, "筋は頭の色");
    assert_eq!(green(&streaked, -0.8), 0, "長さより後ろには無い");
}

#[test]
fn 色を保つ火の粉は赤く沈まない() {
    let Some(gpu) = gpu() else { return };
    let sum = |hold| {
        let e = Emitter {
            origin: [-1.5, 0.0, 0.0], velocity: [3.0, 0.0, 0.0], age: 0.9, burn_s: 0.1, shed_s: 0.9,
            ember_color: [2.0, 2.0, 2.0], ember_width: 0.05, rate: 400.0, life: 0.8, hold, ..Default::default()
        };
        let img = fireworks(&gpu, COLOR, 0.0, &[e]);
        img.iter().fold([0u32; 3], |s, p| [s[0] + p[0] as u32, s[1] + p[1] as u32, s[2] + p[2] as u32])
    };
    let (coal, flame) = (sum(0.0), sum(1.0));
    assert!(coal[0] * 4 > coal[2] * 5, "冷めると赤い {coal:?}");
    assert!(flame[0].abs_diff(flame[2]) * 50 < flame[0], "色が変わらない {flame:?}");
}

/// シャボン玉を描く。 カメラは [`camera`] と同じ。
fn soap(gpu: &Gpu, format: wgpu::TextureFormat, bubbles: &[SoapBubble]) -> Vec<[u8; 4]> {
    let mut pass = SoapPass::new(&gpu.device, format, Some(DEPTH));
    let eye = camera().1;
    let view = glam::Mat4::look_at_rh(eye, glam::Vec3::ZERO, glam::Vec3::Y).to_cols_array_2d();
    let proj = glam::Mat4::perspective_rh(std::f32::consts::FRAC_PI_3, 1.0, 0.1, 100.0).to_cols_array_2d();
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    pass.draw(&gpu.device, &gpu.queue, &mut encoder, view, proj, (N, N), bubbles);
    gpu.queue.submit([encoder.finish()]);
    gpu.draw_to(format, |rp| pass.composite(rp))
}

fn soap_bubble() -> SoapBubble {
    SoapBubble { radius: 1.2, seed: 7, age: 1.0, ..Default::default() }
}

/// 中心からの距離 (world 単位) が `range` の画素。
fn ring(img: &[[u8; 4]], range: std::ops::Range<f32>) -> Vec<[u8; 4]> {
    let world = |i: u32| (i as f32 + 0.5) / N as f32 * 4.0 - 2.0;
    let inside = |i: u32| range.contains(&world(i % N).hypot(world(i / N)));
    img.iter().enumerate().filter(|(i, _)| inside(*i as u32)).map(|(_, p)| *p).collect()
}

fn mean(px: &[[u8; 4]], f: impl Fn(&[u8; 4]) -> f32) -> f32 {
    px.iter().map(f).sum::<f32>() / px.len() as f32
}

#[test]
fn シャボン玉は真ん中が透けて縁がはっきりする() {
    let Some(gpu) = gpu() else { return };
    let img = soap(&gpu, COLOR, &[soap_bubble()]);
    let alpha = |range| mean(&ring(&img, range), |p| p[3] as f32);
    let (middle, rim) = (alpha(0.0..0.5), alpha(1.12..1.18));
    assert!(middle > 10.0 && rim > middle * 1.5, "真ん中 {middle} / 縁 {rim}");
    assert_eq!(alpha(1.35..2.0), 0.0, "玉の外には何も描かない");
}

#[test]
fn 膜の厚さで虹色になり_ごく薄いと透明になる() {
    let Some(gpu) = gpu() else { return };
    let film = |thickness| ring(&soap(&gpu, COLOR, &[SoapBubble { thickness, ..soap_bubble() }]), 0.0..1.0);
    // 赤・緑・青のそれぞれが一番強い画素の割合。
    let share = |px: &[[u8; 4]]| [0, 1, 2].map(|c| mean(px, |p| (0..3).all(|o| o == c || p[c] > p[o]) as u8 as f32));
    let rainbow = share(&film(700.0));
    assert!(rainbow.iter().all(|&s| s > 0.08), "どの色も現れる {rainbow:?}");
    let alpha = |thickness| mean(&film(thickness), |p| p[3] as f32);
    let (thick, bare) = (alpha(700.0), alpha(8.0));
    assert!(bare < thick * 0.4, "濃さ 700nm: {thick} / 8nm: {bare}");
}

#[test]
fn シャボン玉が重なっても明るい背景が黒ずまない() {
    let Some(gpu) = gpu() else { return };
    const PAPER: f32 = 238.0;
    let stack: Vec<_> = (0..4).map(|i| SoapBubble { seed: i, ..soap_bubble() }).collect();
    for format in [COLOR, wgpu::TextureFormat::Rgba8UnormSrgb] {
        let img = soap(&gpu, format, &stack);
        let over = mean(&ring(&img, 0.0..0.8), |p| {
            *p[..3].iter().max().unwrap() as f32 + PAPER * (1.0 - p[3] as f32 / 255.0)
        });
        assert!(over > PAPER - 6.0, "{format:?}: 重なった所の明るさ {over}");
    }
}

#[test]
fn シャボン玉は割れると飛沫になって消える() {
    let Some(gpu) = gpu() else { return };
    let at = |popped_s| soap(&gpu, COLOR, &[SoapBubble { popped_s, ..soap_bubble() }]);
    let film = |img: &[[u8; 4]]| ring(img, 0.0..1.2).iter().filter(|p| p[3] > 8).count();
    let (whole, tearing, burst) = (at(-1.0), at(0.035), at(0.15));
    assert!(film(&tearing) * 10 < film(&whole) * 9, "穴が開く {} → {}", film(&whole), film(&tearing));
    assert!(film(&burst) * 5 < film(&whole), "膜は残らない {}", film(&burst));
    assert!(ring(&burst, 1.3..2.8).iter().any(|p| p[3] > 8), "飛沫が外へ飛ぶ");
    assert_eq!(at(SoapBubble::GONE_S).iter().filter(|p| p[3] > 0).count(), 0, "最後は何も残らない");
}

/// 稲妻と爆発の光を貯めて、 にじみ無しで現像する。
fn storm(gpu: &Gpu, blasts: &[Blast], bolts: &[BoltSegment], emitters: &[Emitter]) -> Vec<[u8; 4]> {
    let (device, queue) = (&gpu.device, &gpu.queue);
    let (mut blast, mut bolt, mut ember) = (BlastPass::new(device), BoltPass::new(device), EmberPass::new(device));
    let mut glow = GlowPass::new(device, COLOR, Some(DEPTH));
    glow.set_bloom(0.0);
    let view_proj = camera().0;
    let (matrix, scale) = (view_proj.to_cols_array_2d(), view_proj.y_axis.y);
    blast.update_camera(queue, matrix, scale, (N, N));
    bolt.update_camera(queue, matrix, scale, (N, N));
    ember.update_camera(queue, matrix, scale, (N, N));
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        blast.draw(device, queue, &mut encoder, (N, N), blasts);
        let mut pass = glow.begin(device, &mut encoder, (N, N));
        blast.composite(&mut pass);
        bolt.render(device, queue, &mut pass, bolts);
        ember.render(device, queue, &mut pass, emitters);
    }
    glow.blur(&mut encoder);
    queue.submit([encoder.finish()]);
    gpu.draw(|pass| glow.composite(queue, pass))
}

fn segment(from: [f32; 2], to: [f32; 2], light: f32) -> BoltSegment {
    BoltSegment {
        from: [from[0], from[1], 0.0],
        from_width: 0.06,
        to: [to[0], to[1], 0.0],
        to_width: 0.06,
        color: [0.2, 0.4, 1.0],
        from_light: light,
        to_light: light,
    }
}

#[test]
fn 稲妻は芯が白く周りの空気が色づく() {
    let Some(gpu) = gpu() else { return };
    let img = storm(&gpu, &[], &[segment([0.0, -1.8], [0.0, 1.8], 20.0)], &[]);
    let (core, air, far) = (at(&img, 0.0, 0.0), at(&img, 0.25, 0.0), at(&img, 1.5, 0.0));
    assert!(core[..3].iter().all(|&c| c > 220), "芯 {core:?}");
    assert!(air[2] > 40 && air[2] as u32 > air[0] as u32 * 3 / 2, "周り {air:?}");
    assert_eq!(far[3], 0, "離れた所には何も描かない {far:?}");
}

#[test]
fn 稲妻の折れ目は明るい玉にならない() {
    let Some(gpu) = gpu() else { return };
    let straight = storm(&gpu, &[], &[segment([-1.5, 0.0], [1.5, 0.0], 0.8)], &[]);
    let halves = [segment([-1.5, 0.0], [0.0, 0.0], 0.8), segment([0.0, 0.0], [1.5, 0.0], 0.8)];
    let joined = storm(&gpu, &[], &halves, &[]);
    let (a, b) = (at(&straight, 0.0, 0.0), at(&joined, 0.0, 0.0));
    assert!(a.iter().zip(b).all(|(x, y)| x.abs_diff(y) <= 3), "{a:?} / {b:?}");
}

fn fireball() -> Blast {
    Blast { radius: 1.3, heat: 1.0, density: 1.0, seed: 4.0, ..Default::default() }
}

#[test]
fn 火の玉は熱いと光り_冷めると暗い煙になる() {
    let Some(gpu) = gpu() else { return };
    let ball = |heat, worn, density| ring(&storm(&gpu, &[Blast { heat, worn, density, ..fireball() }], &[], &[]), 0.0..0.5);
    let (hot, smoke) = (ball(1.0, 0.0, 1.0), ball(0.0, 0.2, 1.0));
    let bright = |px: &[[u8; 4]]| mean(px, |p| p[0] as f32);
    assert!(bright(&hot) > 180.0 && bright(&smoke) < 130.0, "明るさ {} → {}", bright(&hot), bright(&smoke));
    // 一番熱い所は白く飛ぶので、 色は少し冷めた所で見る。
    let warmth = mean(&ball(0.6, 0.0, 1.0), |p| p[0] as f32 - p[2] as f32);
    assert!(warmth > 40.0, "炎は赤い {warmth}");
    assert!(mean(&smoke, |p| (p[0] as f32 - p[2] as f32).abs()) < 20.0, "煙は灰色");
    // 煙は光らなくても、 下を隠す。
    assert!(mean(&smoke, |p| p[3] as f32) > 180.0);
    let gone = storm(&gpu, &[Blast { heat: 0.0, worn: 1.0, density: 0.0, ..fireball() }], &[], &[]);
    assert_eq!(gone.iter().filter(|p| p[3] > 0).count(), 0, "最後は何も残らない");
}

#[test]
fn 煙が無い所では花火の絵は変わらない() {
    let Some(gpu) = gpu() else { return };
    let star = Emitter { origin: [-1.5, 1.5, 0.0], ..still([0.6, 0.2, 0.1]) };
    let alone = storm(&gpu, &[], &[], &[star]);
    let beside = storm(&gpu, &[Blast { center: [1.0, -1.0, 0.0], radius: 0.5, ..fireball() }], &[], &[star]);
    assert_eq!(at(&alone, -1.5, 1.5), at(&beside, -1.5, 1.5));
    assert!(at(&alone, -1.5, 1.5)[0] > 60);
}

fn liquid(gpu: &Gpu, format: wgpu::TextureFormat, drops: &[Drop], ripples: &[Ripple]) -> Vec<[u8; 4]> {
    splash(gpu, LiquidPass::new(&gpu.device, format, Some(DEPTH)), format, drops, ripples)
}

fn splash(gpu: &Gpu, mut pass: LiquidPass, format: wgpu::TextureFormat, drops: &[Drop], ripples: &[Ripple]) -> Vec<[u8; 4]> {
    let view_proj = camera().0;
    pass.update_camera(&gpu.queue, view_proj.to_cols_array_2d(), view_proj.y_axis.y, (N, N));
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    pass.draw(&gpu.device, &gpu.queue, &mut encoder, (N, N), drops, ripples);
    gpu.queue.submit([encoder.finish()]);
    gpu.draw_to(format, |rp| pass.composite(rp))
}

fn water(x: f32, radius: f32) -> Drop {
    Drop { center: [x, 0.0, 0.0], radius, tint: [0.4, 0.8, 1.0], opacity: 1.0, ..Default::default() }
}

#[test]
fn 水の粒は真ん中が透けて縁が濃い() {
    let Some(gpu) = gpu() else { return };
    let img = liquid(&gpu, COLOR, &[water(0.0, 1.0)], &[]);
    let alpha = |range| mean(&ring(&img, range), |p| p[3] as f32);
    assert!(alpha(0.8..0.92) > alpha(0.0..0.3) * 1.5, "真ん中 {} / 縁 {}", alpha(0.0..0.3), alpha(0.8..0.92));
    assert_eq!(alpha(1.2..2.0), 0.0, "粒の外には何も描かない");
}

#[test]
fn 近い水の粒はつながり_離れると別々になる() {
    let Some(gpu) = gpu() else { return };
    let between = |gap: f32| at(&liquid(&gpu, COLOR, &[water(-gap, 0.4), water(gap, 0.4)], &[]), 0.0, 0.0)[3];
    assert!(between(0.42) > 20, "少し離れていてもつながる {}", between(0.42));
    assert_eq!(between(0.9), 0, "離れると切れる");
    // 伸びた粒は、 その向きにだけ長い。
    let long = liquid(&gpu, COLOR, &[Drop { smear: [2.0, 0.0, 0.0], ..water(0.0, 0.2) }], &[]);
    assert!(at(&long, 0.9, 0.0)[3] > 0 && at(&long, 0.0, 0.9)[3] == 0);
}

#[test]
fn 波紋は輪の所だけに出る() {
    let Some(gpu) = gpu() else { return };
    let ripple = Ripple { radius: 1.2, wavelength: 0.3, strength: 1.0, squash: 1.0, ..Default::default() };
    let img = liquid(&gpu, COLOR, &[], &[ripple]);
    let alpha = |range| mean(&ring(&img, range), |p| p[3] as f32);
    assert!(alpha(1.05..1.35) > 15.0, "{}", alpha(1.05..1.35));
    assert_eq!(alpha(0.0..0.7), 0.0);
}

#[test]
fn 水は描画先が_srgb_形式でも同じ色に見える() {
    let Some(gpu) = gpu() else { return };
    let drops = [water(-0.5, 0.6), water(0.6, 0.5)];
    let (plain, srgb) = (liquid(&gpu, COLOR, &drops, &[]), liquid(&gpu, wgpu::TextureFormat::Rgba8UnormSrgb, &drops, &[]));
    let worst = plain.iter().zip(&srgb).flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| x.abs_diff(*y))).max();
    assert!(worst.unwrap() <= 3, "{worst:?}");
}

fn storm_cloud(gpu: &Gpu, format: wgpu::TextureFormat, twister: Twister, behind: &[Debris], front: &[Debris]) -> Vec<[u8; 4]> {
    let mut pass = TwisterPass::new(&gpu.device, format, Some(DEPTH));
    let view_proj = camera().0;
    pass.update_camera(&gpu.queue, view_proj.to_cols_array_2d(), view_proj.y_axis.y, (N, N));
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    pass.draw(&gpu.device, &gpu.queue, &mut encoder, (N, N), &[twister], behind, front);
    gpu.queue.submit([encoder.finish()]);
    gpu.draw_to(format, |rp| pass.composite(rp))
}

fn twister() -> Twister {
    Twister {
        base: [0.0, -1.6, 0.0],
        height: 3.2,
        radius: 0.9,
        grown: 1.0,
        density: 1.0,
        turns: 1.0,
        dust: [0.4, 0.27, 0.15],
        smoke: [0.45; 3],
        ..Default::default()
    }
}

/// 高さ `y` の横 1 列で、 下を隠している画素の数。
fn covered(img: &[[u8; 4]], y: f32) -> usize {
    let xs = (0..N).map(|i| (i as f32 / N as f32 - 0.5) * 4.0);
    xs.filter(|x| at(img, *x, y)[3] > 90).count()
}

#[test]
fn 竜巻は根元が細く上が太く_回ると絵が変わる() {
    let Some(gpu) = gpu() else { return };
    let img = storm_cloud(&gpu, COLOR, twister(), &[], &[]);
    let (low, high) = (covered(&img, -0.7), covered(&img, 0.7));
    assert!(low > 0 && high > low * 3 / 2, "下 {low} / 上 {high}");
    let turned = storm_cloud(&gpu, COLOR, Twister { turns: 1.25, ..twister() }, &[], &[]);
    let changed = img.iter().zip(&turned).filter(|(a, b)| a[0].abs_diff(b[0]) > 8).count();
    assert!(changed * 4 > lit(&img), "回っている {changed} / {}", lit(&img));
}

#[test]
fn 竜巻は地面から伸びて_足元から離れて消える() {
    let Some(gpu) = gpu() else { return };
    let shot = |grown, worn| storm_cloud(&gpu, COLOR, Twister { grown, worn, ..twister() }, &[], &[]);
    let young = shot(0.4, 0.0);
    assert!(covered(&young, -1.2) > 0 && covered(&young, 0.7) == 0, "まだ上までは無い");
    let leaving = shot(1.0, 0.55);
    assert!(covered(&leaving, -0.9) == 0 && covered(&leaving, 0.7) > 0, "足元が先に消える");
    assert_eq!(lit(&shot(1.0, 1.0)), 0, "最後は何も残らない");
}

#[test]
fn 奥の破片は漏斗に隠れ_手前の破片は見える() {
    let Some(gpu) = gpu() else { return };
    let t = twister();
    // 色は赤だけ。 漏斗は灰色なので、 赤が残るかで見分ける。
    let (center, _) = t.around(0.62, 0.25, 0.0);
    let chunk = Debris { center, width: 0.12, along: [0.12, 0.0, 0.0], color: [0.8, 0.0, 0.0], opacity: 1.0, ..Default::default() };
    let red = |img: &[[u8; 4]]| {
        let p = at(img, center[0], center[1]);
        p[0] as i32 - p[2] as i32
    };
    let (behind, front) = (storm_cloud(&gpu, COLOR, t, &[chunk], &[]), storm_cloud(&gpu, COLOR, t, &[], &[chunk]));
    assert!(red(&front) > 150 && red(&behind) < 80, "手前 {} / 奥 {}", red(&front), red(&behind));
}

#[test]
fn 竜巻の破片の置き場所は_描かれた漏斗と合っている() {
    let Some(gpu) = gpu() else { return };
    for (sway, seed) in [(0.0, 0.0), (1.4, 2.0), (3.0, 5.0)] {
        let t = Twister { sway, seed, ..twister() };
        let img = storm_cloud(&gpu, COLOR, t, &[], &[]);
        for h in [0.35, 0.55] {
            // 真横に置いた時の左右の端。 漏斗は内側に見えて、 外側には無い。
            let spot = |turn, out| t.around(h, turn, out).0;
            let alpha = |p: [f32; 3]| at(&img, p[0], p[1])[3];
            assert!(alpha(spot(0.0, 0.0)) > 120, "真ん中 h={h} sway={sway}");
            assert!(alpha(spot(0.0, 1.8)) < 60 && alpha(spot(0.5, 1.8)) < 60, "外側 h={h} sway={sway}");
        }
    }
}

#[test]
fn 竜巻は描画先が_srgb_形式でも同じ色に見える() {
    let Some(gpu) = gpu() else { return };
    let shot = |format| storm_cloud(&gpu, format, twister(), &[], &[]);
    let (plain, srgb) = (shot(COLOR), shot(COLOR.add_srgb_suffix()));
    let worst = plain.iter().zip(&srgb).map(|(a, b)| a[0].abs_diff(b[0]).max(a[3].abs_diff(b[3]))).max();
    assert!(worst <= Some(3), "{worst:?}");
}

fn burning(gpu: &Gpu, flame: Flame) -> Vec<[u8; 4]> {
    let mut pass = FlamePass::new(&gpu.device);
    let mut glow = GlowPass::new(&gpu.device, COLOR, Some(DEPTH));
    glow.set_bloom(0.0);
    let view_proj = camera().0;
    pass.update_camera(&gpu.queue, view_proj.to_cols_array_2d(), view_proj.y_axis.y, (N, N));
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    pass.draw(&gpu.device, &gpu.queue, &mut encoder, (N, N), &[flame]);
    pass.composite(&mut glow.begin(&gpu.device, &mut encoder, (N, N)));
    glow.blur(&mut encoder);
    gpu.queue.submit([encoder.finish()]);
    gpu.draw(|rp| glow.composite(&gpu.queue, rp))
}

fn flame() -> Flame {
    Flame {
        base: [0.0, -1.6, 0.0],
        height: 3.0,
        radius: 0.8,
        grown: 1.0,
        rise: 2.0,
        gain: 1.0,
        hot: [1.0, 0.65, 0.2],
        cool: [1.0, 0.15, 0.01],
        ..Default::default()
    }
}

/// 高さ `y` の横 1 列の、 明るさの合計。
fn row(img: &[[u8; 4]], y: f32) -> u32 {
    (0..N).map(|i| at(img, (i as f32 / N as f32 - 0.5) * 4.0, y)).map(|p| p[0] as u32).sum()
}

#[test]
fn 炎は根元が太く_昇りながら形を変える() {
    let Some(gpu) = gpu() else { return };
    let img = burning(&gpu, flame());
    assert!(row(&img, -1.0) > row(&img, 0.6) * 2, "下 {} / 上 {}", row(&img, -1.0), row(&img, 0.6));
    let p = at(&img, 0.0, -1.0);
    assert!(p[0] > 200 && p[0] > p[2] + 60, "炎の色 {p:?}");
    let later = burning(&gpu, Flame { rise: 2.6, ..flame() });
    let changed = img.iter().zip(&later).filter(|(a, b)| a[1].abs_diff(b[1]) > 12).count();
    assert!(changed * 5 > lit(&img), "{changed} / {}", lit(&img));
}

#[test]
fn 炎は下から伸び_根元から消える() {
    let Some(gpu) = gpu() else { return };
    let shot = |grown, worn| burning(&gpu, Flame { grown, worn, ..flame() });
    let (young, full, dying) = (shot(0.35, 0.0), shot(1.0, 0.0), shot(1.0, 0.45));
    assert!(row(&young, -1.3) > 0 && row(&young, 0.2) == 0, "まだ低い");
    let kept = |y| row(&dying, y) as f32 / row(&full, y).max(1) as f32;
    assert!(kept(-1.2) < 0.7, "根元が弱まる {}", kept(-1.2));
    assert_eq!(lit(&shot(1.0, 1.0)), 0, "最後は何も残らない");
}

#[test]
fn 筒の炎は真ん中が透けて縁が濃い() {
    let Some(gpu) = gpu() else { return };
    let light = |hollow| {
        let img = burning(&gpu, Flame { hollow, radius: 1.0, ..flame() });
        let column = |x: f32| (0..20).map(|i| at(&img, x, -1.2 + 0.05 * i as f32)[3] as u32).sum::<u32>();
        // 舌の濃淡に左右されないよう、 幅を持たせて比べる (筒は上ほどすぼむ)。
        let band = |xs: [f32; 4]| xs.iter().map(|&x| column(x)).sum::<u32>();
        (band([-0.24, -0.08, 0.08, 0.24]), band([-0.88, -0.76, 0.76, 0.88]))
    };
    let ((middle, edge), (filled, _)) = (light(1.0), light(0.0));
    assert!(middle * 3 < filled * 2, "中まで燃える炎より透ける {middle} / {filled}");
    assert!(edge > middle, "縁 {edge} / 真ん中 {middle}");
}

fn vapor(gpu: &Gpu, format: wgpu::TextureFormat, body: Vapor) -> Vec<[u8; 4]> {
    let mut pass = VaporPass::new(&gpu.device, format, Some(DEPTH));
    let view_proj = camera().0;
    pass.update_camera(&gpu.queue, view_proj.to_cols_array_2d(), view_proj.y_axis.y, (N, N));
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    pass.draw(&gpu.device, &gpu.queue, &mut encoder, (N, N), &[body]);
    gpu.queue.submit([encoder.finish()]);
    gpu.draw_to(format, |rp| pass.composite(rp))
}

fn cloud() -> Vapor {
    let mut lobes = [Lobe::default(); MAX_LOBES];
    for (lobe, (x, y, radius)) in lobes.iter_mut().zip([(-0.8, 0.3, 0.6), (0.0, 0.5, 0.9), (0.8, 0.3, 0.6)]) {
        *lobe = Lobe { at: [x, y], radius, density: 1.0 };
    }
    Vapor { base: [0.0, -0.5, 0.0], grain: 0.5, lit: [1.0; 3], shade: [0.2; 3], flat: 1.0, lobes, ..Default::default() }
}

#[test]
fn 雲は上が明るく下が暗く_底が平ら() {
    let Some(gpu) = gpu() else { return };
    let img = vapor(&gpu, COLOR, cloud());
    let bright = |y: f32| {
        let row: Vec<_> = (0..24).map(|i| at(&img, -0.6 + 0.05 * i as f32, y)).filter(|p| p[3] > 200).collect();
        assert!(!row.is_empty(), "{y} に雲がある");
        mean(&row, |p| p[0] as f32)
    };
    assert!(bright(0.35) > bright(-0.25) + 25.0, "上 {} / 下 {}", bright(0.35), bright(-0.25));
    assert_eq!(covered(&img, -0.8), 0, "底より下には無い");
    assert!(covered(&vapor(&gpu, COLOR, Vapor { flat: 0.0, ..cloud() }), -0.8) > 0, "切らなければはみ出す");
}

#[test]
fn 煙は崩れると千切れ_薄くすると消える() {
    let Some(gpu) = gpu() else { return };
    let solid = |body| vapor(&gpu, COLOR, body).iter().filter(|p| p[3] > 128).count();
    let (whole, torn) = (solid(cloud()), solid(Vapor { worn: 0.6, ..cloud() }));
    assert!(torn * 4 < whole * 3, "{whole} → {torn}");
    assert_eq!(solid(Vapor { lobes: cloud().lobes.map(|l| Lobe { density: 0.0, ..l }), ..cloud() }), 0);
}

#[test]
fn 雲は描画先が_srgb_形式でも同じ色に見える() {
    let Some(gpu) = gpu() else { return };
    let (plain, srgb) = (vapor(&gpu, COLOR, cloud()), vapor(&gpu, COLOR.add_srgb_suffix(), cloud()));
    let worst = plain.iter().zip(&srgb).map(|(a, b)| a[0].abs_diff(b[0]).max(a[3].abs_diff(b[3]))).max();
    assert!(worst <= Some(3), "{worst:?}");
}

#[test]
fn 濃い液体は向こうが透けず_つやがある() {
    let Some(gpu) = gpu() else { return };
    let drop = Drop { radius: 0.9, tint: [0.3, 0.003, 0.004], opacity: 1.0, ..Default::default() };
    let img = splash(&gpu, LiquidPass::thick(&gpu.device, COLOR, Some(DEPTH)), COLOR, &[drop], &[]);
    let middle = at(&img, 0.0, 0.0);
    assert!(middle[3] == 255 && middle[0] > 60 && middle[1] < 60, "透けない赤 {middle:?}");
    assert!(img.iter().any(|p| p[1] > 150), "映り込みの白");
    let clear = liquid(&gpu, COLOR, &[drop], &[]);
    assert!(at(&clear, 0.0, 0.0)[3] < 120, "水は透ける");
}

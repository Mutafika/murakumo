//! 実 GPU でパイプラインを作って描き、 画素で確かめる。
//!
//! シェーダは実行時まで検証されないので、 これが無いと wgpu / seimei を上げた時の
//! 食い違いが「起動したら真っ黒」として出てくる。 GPU の無い環境では何もせず通す。

use murakumo::{LayerInstance, MATERIAL_NAMES, MaterialDraw, MaterialPass, Spark, SparkPass};
use std::sync::Arc;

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

#[test]
fn 全マテリアルが描ける() {
    let Some(gpu) = gpu() else { return };
    let mut renderer =
        seimei::Renderer::new(gpu.device.clone(), gpu.queue.clone(), COLOR, N, N).expect("renderer");
    renderer.add_mesh("sphere", &seimei::procedural::icosphere(1.0, 2), None);
    let mut mat_pass = MaterialPass::new(&renderer);
    mat_pass.update_lights(&gpu.queue, &seimei::LightUniform::default_lighting());
    mat_pass.upload_params(&gpu.queue);
    let (view_proj, eye) = camera();
    let cam = seimei::CameraUniform {
        view_proj: view_proj.to_cols_array_2d(),
        position: [eye.x, eye.y, eye.z, 1.0],
        ..bytemuck::Zeroable::zeroed()
    };
    mat_pass.update_camera(&gpu.queue, &cam, 0.0);
    let mesh = renderer.get_mesh("sphere").expect("mesh");
    let mut blank = Vec::new();
    for (k, name) in MATERIAL_NAMES.into_iter().enumerate() {
        // 時間で出たり消えたりする物があるので、 どこかの時刻で見えればよい。
        let visible = [0.15, 0.4, 0.8].into_iter().any(|age| {
            let mut instance = seimei::InstanceData::identity([1.0; 4]);
            instance.material = [age, 0.4, k as f32, -1.0];
            let draws = [MaterialDraw { material_index: k, mesh, instance, layer: LayerInstance::none() }];
            lit(&gpu.draw(|rp| mat_pass.render(&gpu.device, &gpu.queue, rp, &draws))) > 0
        });
        if !visible {
            blank.push(name);
        }
    }
    assert!(blank.is_empty(), "何も描かれない: {blank:?}");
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

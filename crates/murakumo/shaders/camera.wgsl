// カメラと、 板を画面に置く計算。 bolt / blast / liquid の前に付ける。

// ★ gpu.rs の CameraUniform と同じ並び。
struct Camera {
    view_proj: mat4x4<f32>,
    // xy = 描画先の大きさ (px), z = 画面中央・距離 1 での 1 world あたりの px,
    // w = 最後に描き込む先が sRGB 形式なら 1
    screen: vec4<f32>,
};

@group(0) @binding(0) var<uniform> cam: Camera;

/// 画面の中央からの位置 (px、 上が +) と、 1 world あたりの px。 カメラの後ろなら z <= 0。
fn to_screen(world: vec3<f32>) -> vec3<f32> {
    let c = cam.view_proj * vec4<f32>(world, 1.0);
    if c.w <= 0.01 { return vec3<f32>(0.0); }
    return vec3<f32>(c.xy / c.w * cam.screen.xy * 0.5, cam.screen.z / c.w);
}

fn clip_at(px: vec2<f32>) -> vec4<f32> {
    return vec4<f32>(px / (cam.screen.xy * 0.5), 0.5, 1.0);
}

/// 画面の外 = 描かない。
fn nowhere() -> vec4<f32> {
    return vec4<f32>(2.0, 2.0, 2.0, 1.0);
}

/// triangle strip の 4 隅 (-1..1)。
fn corner(vi: u32) -> vec2<f32> {
    return vec2<f32>(f32(vi & 1u), f32(vi >> 1u)) * 2.0 - 1.0;
}

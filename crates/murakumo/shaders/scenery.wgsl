// 映り込む周りの景色。 soap.wgsl・liquid.wgsl・pbr_material.wgsl の前に付ける。

/// 周りの景色。 デスクトップの上なので何も無い代わりに、 明るい空と窓を置く。
fn surroundings(d: vec3<f32>) -> vec3<f32> {
    var light = mix(vec3<f32>(0.16, 0.15, 0.17), vec3<f32>(0.55, 0.68, 0.90), smoothstep(-0.35, 0.95, d.y));
    // 桟のある窓。 左上の手前。
    let window = normalize(vec3<f32>(-0.55, 0.62, 0.60));
    let facing = dot(d, window);
    if facing > 0.0 {
        let right = normalize(cross(vec3<f32>(0.0, 1.0, 0.0), window));
        let q = vec2<f32>(dot(d, right), dot(d, cross(window, right))) / facing;
        // 縦の桟が 1 本の、 背の高い窓。 上ほど空が明るい。
        let inside = smoothstep(vec2<f32>(0.05), vec2<f32>(-0.05), abs(q) - vec2<f32>(0.34, 0.62));
        let bar = smoothstep(0.012, 0.050, abs(q.x));
        light += vec3<f32>(38.0, 40.0, 43.0) * inside.x * inside.y * bar * mix(0.55, 1.0, smoothstep(-0.6, 0.5, q.y));
    }
    // 反対側から回り込む、 ぼんやりした明かり。
    let glow = max(dot(d, normalize(vec3<f32>(0.85, 0.05, 0.35))), 0.0);
    light += vec3<f32>(2.6, 2.2, 1.7) * pow(glow, 14.0);
    return light;
}


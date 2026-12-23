// 煙の凹凸を、 継ぎ目なく繰り返す立体の表に 1 度だけ作る。 毎画素で計算し直すと重い。

/// 表の一辺。 ★blast.rs の `BILLOW_SIZE` と同じ値にする。
const SIZE: f32 = 128.0;
/// 表の一辺に並ぶ、 大きい方のこぶの数。 ★blast.wgsl の `CELLS` と同じ値にする。
const CELLS: i32 = 8;

@group(0) @binding(0) var table: texture_storage_3d<rgba8unorm, write>;

/// 格子点ごとの、 ばらばらな向き。
fn lean(p: vec3<i32>) -> vec3<f32> {
    var h = u32(p.x) * 0x8DA6B343u ^ u32(p.y) * 0xD8163841u ^ u32(p.z) * 0xCB1AB31Fu;
    h = (h ^ (h >> 15u)) * 0x2C1B3C6Du;
    h = (h ^ (h >> 12u)) * 0x297A2D39u;
    h ^= h >> 15u;
    return vec3<f32>(f32(h & 1023u), f32((h >> 10u) & 1023u), f32((h >> 20u) & 1023u)) / 511.5 - 1.0;
}

/// なめらかな凹凸 (およそ -1..1)。 `cells` ごとに繰り返す。
fn noise(p: vec3<f32>, cells: i32) -> f32 {
    let i = vec3<i32>(floor(p));
    let f = fract(p);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    var plane: array<f32, 2>;
    for (var z = 0; z < 2; z++) {
        var row: array<f32, 2>;
        for (var y = 0; y < 2; y++) {
            let a = vec3<i32>(0, y, z);
            let b = vec3<i32>(1, y, z);
            let left = dot(lean((i + a) % cells + cells), f - vec3<f32>(a));
            let right = dot(lean((i + b) % cells + cells), f - vec3<f32>(b));
            row[y] = mix(left, right, u.x);
        }
        plane[z] = mix(row[0], row[1], u.y);
    }
    return mix(plane[0], plane[1], u.z) * 1.25;
}

@compute @workgroup_size(4, 4, 4)
fn bake(@builtin(global_invocation_id) id: vec3<u32>) {
    let p = (vec3<f32>(id) + 0.5) / SIZE * f32(CELLS);
    let broad = noise(p, CELLS);
    let fine = noise(p * 2.0, CELLS * 2);
    // x = 丸いこぶと、 その間の鋭い谷 (0..1)。 y = なめらかな凹凸 (0..1)。
    let bump = 0.66 * min(abs(broad) * 1.7, 1.0) + 0.34 * min(abs(fine) * 1.7, 1.0);
    textureStore(table, vec3<i32>(id), vec4<f32>(bump, clamp(broad * 0.5 + 0.5, 0.0, 1.0), 0.0, 1.0));
}

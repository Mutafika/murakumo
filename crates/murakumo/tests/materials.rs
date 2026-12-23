//! 共通シェーダと Rust 側の表 (`params.rs`・`pass.rs`) の食い違いを、GPU なしで見つける。
//!
//! 「スライダーはあるのにシェーダが読んでいない」「番号に対応する分岐が無く Metal で
//! 描かれる」は、描いてもエラーにならない。ここで止める。

use murakumo::{MATERIAL_COUNT, MATERIAL_NAMES, material_params};
use wgpu::naga;

const SHADER: &str = concat!(include_str!("../shaders/scenery.wgsl"), include_str!("../shaders/pbr_material.wgsl"));

/// `fn <name>(` の本体 (次の行頭 `}` まで)。
fn body(name: &str) -> &'static str {
    let start = SHADER.find(&format!("fn {name}(")).unwrap_or_else(|| panic!("fn {name} が無い"));
    let end = SHADER[start..].find("\n}").expect("関数の終わり");
    &SHADER[start..start + end]
}

/// マテリアル `k` の分岐が呼ぶ `mat_*` の名前。無ければ None (= default に落ちる)。
fn material_fn(k: usize) -> Option<&'static str> {
    let tag = format!("{k}u");
    body("dispatch_material").lines().find_map(|line| {
        let (kinds, call) = line.trim().strip_prefix("case ")?.split_once(':')?;
        kinds.split(',').any(|c| c.trim() == tag).then_some(())?;
        Some(call.split_once("mat = ")?.1.split_once('(')?.0)
    })
}

#[test]
fn シェーダが検証を通る() {
    let module = naga::front::wgsl::parse_str(SHADER).unwrap_or_else(|e| panic!("{}", e.emit_to_string(SHADER)));
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::default())
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}"));
}

#[test]
fn 全マテリアルに専用の分岐がある() {
    let missing: Vec<_> = (0..MATERIAL_COUNT).filter(|&k| material_fn(k).is_none()).map(|k| MATERIAL_NAMES[k]).collect();
    assert!(missing.is_empty(), "default (Metal) で描かれる: {missing:?}");
}

#[test]
fn 全スライダーをシェーダが読んでいる() {
    let mut dead = Vec::new();
    for k in 0..MATERIAL_COUNT {
        let src = material_fn(k).map(body).unwrap_or_default();
        for (i, spec) in material_params(k).iter().enumerate() {
            // 複数の番号で共有する関数は、番号を引数 `k` で受けて読む。
            if ![format!("mp({k}u, {i}u)"), format!("mp(k, {i}u)")].iter().any(|read| src.contains(read)) {
                dead.push(format!("{} / {}", MATERIAL_NAMES[k], spec.name));
            }
        }
    }
    assert!(dead.is_empty(), "動かしても絵が変わらない: {dead:?}");
}

#[test]
fn パラメータ配列の長さが両側で同じ() {
    let vec4s = std::mem::size_of::<murakumo::MatParamsUniform>() / 16;
    assert!(SHADER.contains(&format!("values: array<vec4<f32>, {vec4s}>")), "Rust 側は vec4 × {vec4s}");
}

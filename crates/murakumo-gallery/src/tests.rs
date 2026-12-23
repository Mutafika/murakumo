//! 窓も GPU も無しで、マウスとキーの操作が GalleryApp まで届くことを確かめる。
//! (sabitori の入力の配り方が変わると、コンパイルは通ったまま操作だけ効かなくなる)

use super::*;
use sabitori::testing::Harness;

const METAL: usize = 10;
const EMPTY_SPOT: (f32, f32) = (480.0, 600.0);

fn gallery() -> Harness<GalleryApp> {
    let mut h = Harness::new(GalleryApp::new(), 960.0, 640.0);
    h.frame();
    h
}

/// 画面遷移 (約 0.33 秒) が終わるまで進める。
fn finish_transition(h: &mut Harness<GalleryApp>) {
    for _ in 0..30 {
        h.tick(0.016);
        h.frame();
    }
}

fn open_metal(h: &mut Harness<GalleryApp>) {
    // Metal は 7 列 × 4 行の 2 行目・中央の列なので、画面の横中央にある。
    let y = (0..640).map(|y| y as f32).find(|&y| h.app().hit_test_grid(480.0, y) == Some(METAL));
    h.click_at(480.0, y.expect("Metal が画面に無い"));
    finish_transition(h);
    assert!(matches!(h.app().state, GalleryState::Detail { index: METAL }));
}

/// 引き出しの `row` 行目の、つまみの帯の `t` (0..1) の位置。
fn track_pos(h: &Harness<GalleryApp>, row: usize, t: f32) -> (f32, f32) {
    let app = h.app();
    (app.slider_track_x() + SLIDER_TRACK_W * t, app.drawer_row_y(row) + SLIDER_ROW_H * 0.5)
}

#[test]
fn click_opens_detail_and_esc_or_back_returns() {
    let mut h = gallery();
    open_metal(&mut h);
    h.key(Key::Escape, Modifiers::default());
    finish_transition(&mut h);
    assert!(matches!(h.app().state, GalleryState::Grid));

    open_metal(&mut h);
    h.click_at(40.0, 24.0); // ← Back
    finish_transition(&mut h);
    assert!(matches!(h.app().state, GalleryState::Grid));
    assert!(h.mistakes().is_empty(), "{:?}", h.mistakes());
}

#[test]
fn drag_orbits_and_wheel_zooms() {
    let mut h = gallery();
    let (x, y) = EMPTY_SPOT;
    let before = (h.app().camera.yaw, h.app().camera.pitch, h.app().camera.distance);
    h.press_at(x, y);
    h.move_to(x + 100.0, y - 40.0);
    h.release();
    let camera = &h.app().camera;
    assert!((camera.yaw - (before.0 - 0.5)).abs() < 1e-4);
    assert!((camera.pitch - (before.1 - 0.2)).abs() < 1e-4);
    assert!(!camera.dragging);
    assert!(matches!(h.app().state, GalleryState::Grid), "ドラッグをクリックと取り違えた");

    h.wheel_at(x, y, 0.0, 100.0);
    assert!((h.app().camera.distance - (before.2 + 1.0)).abs() < 1e-4);
}

#[test]
fn drawer_slider_and_layer_button_respond() {
    let mut h = gallery();
    open_metal(&mut h);
    let spec = material_params(METAL)[0];
    let yaw = h.app().camera.yaw;

    let (x, y) = track_pos(&h, 0, 0.25);
    h.press_at(x, y);
    let value = |h: &Harness<GalleryApp>| h.app().material_param_values[METAL][0];
    assert!((value(&h) - (spec.min + 0.25 * (spec.max - spec.min))).abs() < 1e-3);
    // 帯の外まで引いても端で止まり、カメラは回らない。
    h.move_to(x + 500.0, y + 50.0);
    assert!((value(&h) - spec.max).abs() < 1e-3);
    h.release();
    h.move_to(x, y);
    assert!((value(&h) - spec.max).abs() < 1e-3, "離した後も動いた");
    assert_eq!(h.app().camera.yaw, yaw);

    let layer_row = material_params(METAL).len();
    let (x, y) = track_pos(&h, layer_row, 0.5);
    h.click_at(x, y);
    h.frame();
    assert_eq!(h.app().material_layer2[METAL], Some(0));
    assert!(h.mistakes().is_empty(), "{:?}", h.mistakes());
}

/// 絵は時刻で動く。名乗りを落とすと、入力があるまで画面が止まる。
#[test]
fn keeps_drawing_without_input() {
    assert!(GalleryApp::new().is_animating());
}

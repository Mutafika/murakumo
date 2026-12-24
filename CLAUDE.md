# murakumo

## 版管理は sinfo (`sf`)

保存は git commit ではなく `sf vup <module> -c "何をしたか"` (日本語)。書式は `sf <cmd> --help` が正。
git (GitHub) は配布用。hanabifx などが git 依存で読むので、出すときだけ反映する。

| module | 中身 |
|---|---|
| `materials` | 27 種の見た目とパラメータ (`shaders/pbr_material.wgsl`・`src/params.rs`) |
| `murakumo` | crate の入口と `MaterialPass` (`src/lib.rs`・`src/pass.rs`) |
| `spark` | 火花・火の粉・光のにじみ・シャボン玉・稲妻・爆発・水・竜巻・炎・煙と雲の描画パスと共通部品 (`spark`・`ember`・`glow`・`soap`・`bolt`・`blast`・`liquid`・`twister`・`flame`・`vapor`・`volume`・`billow.wgsl`・`gpu`) |
| `gallery` | 試作用ギャラリー |
| `standalone` | `MaterialPass` 以前の単体マテリアル (未使用) |
| `workspace` | workspace の Cargo・lock・README・配布設定 |

- 並行して作業するときは `sf ws create <名前>` の作業場所で編集・ビルド・vup する
- ファイルを足したら `sf status -c` で漏れを見て `sf module paths add <module> <path>`。
  パターンは重ねない (重なると 1 ファイルが 2 つの module に入る)

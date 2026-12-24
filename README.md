# Murakumo（叢雲）

[seimei](https://github.com/Mutafika/seimei) 上のマテリアル / エフェクト集。

## Status

🚧 Work in progress — API は予告なく変更される可能性があります。

## Crates

- `murakumo` — マテリアル / エフェクト本体（publish 対象）
- `murakumo-gallery` — デモ・展示用バイナリ（publish 対象外）

## Usage

`Cargo.toml` に git 依存として追加してください:

```toml
[dependencies]
murakumo = { git = "https://github.com/Mutafika/murakumo", branch = "main" }
```

再現性が必要なら `rev` を固定:

```toml
[dependencies]
murakumo = { git = "https://github.com/Mutafika/murakumo", rev = "<commit-hash>" }
```

## 描画パス

- `MaterialPass` — 27 種のプロシージャルマテリアル。 球 1 個ごとに ray-march するので
  同時に数十個まで。
- `SparkPass` — 火花 (光の帯)。 何千粒でも 1 回の描画命令で加算合成する。
  既にある画面へ直に描き足す、 手軽な方。
- `EmberPass` + `GlowPass` — 燃える粒と、 それがこぼす火の粉。 粒の位置は GPU が式から
  求めるので 10 万粒を超えても状態を持たない。 光を 16bit 浮動小数の面に上限なしで足し込み、
  にじませてから画面の明るさへ現像するので、 重なった光が写真のように白く飛ぶ
  (`set_bloom` でにじみ、 `set_whiten` で白く飛ぶ度合いを変えられる)。
  粒は `core` でまぶしい芯と色の濃い縁に、 `streak_s` で自分の色の光の筋を引くようになる。
  火の粉は `hold` が 0 なら炭のように赤く沈み、 1 なら色を保って薄れる。
  花火や溶接のような「光っている物」はこちら。
- `SoapPass` — シャボン玉。 膜の厚さから光の干渉の色を求め、 窓と空を表と裏の膜に映す。
  `thickness` を下げていくと色が消えて透明になり、 `popped_s` を進めると穴が広がって
  飛沫になる。 1 個が 1 枚の板なので数百個でも軽い。
- `BoltPass` — 稲妻。 折れ線の区切りを渡すと、 白い芯と色づいた周りの空気を描く。 `GlowPass` の
  面に足すと強くにじむ。 重なりは明るい方を採るので、 折れ目や枝の付け根が玉にならない。
- `BlastPass` — 爆発の火の玉と、 その後に残る煙。 `heat` を下げると炎が煤になり、 `worn` を
  上げると千切れて消える。 `GlowPass` の面へ、 光を足す物より先に重ねる (煙は下を隠す)。
  重いので半分の大きさで描いて引き伸ばす。 凹凸の表は最初の 1 回だけ GPU で作る。
- `TwisterPass` — 竜巻。 渦を巻く漏斗と足元の砂ぼこりを、 中を進みながら描く。 `turns` を増やすと
  回り、 `grown` で地面から伸び、 `worn` で足元から離れて消える。 巻き上げられる破片は
  `Twister::around` で場所を決めて、 奥と手前に分けて渡す。
- `FlamePass` — 炎。 根元が太く先が尖った舌を、 中を進みながら描く。 `rise` を増やすと昇り、
  `grown` で伸び、 `worn` で根元から消える。 `hollow` を 1 にすると、 人を囲むオーラのような筒になる。
- `VaporPass` — 雲と煙。 いくつかの塊 (`Lobe`) をなめらかにつないで、 上から照らす。 `soft` 0 は
  こぶの立った雲、 1 はほどける煙。 `flat` で底を平らにし、 `worn` で千切る。
- `LiquidPass` — 水しぶきと波紋。 近い粒どうしがなめらかにつながり、 離れると玉に分かれる。
  真ん中は透け、 縁と映り込みだけが見える。 `LiquidPass::thick` は血や絵の具のような透けない液。

## Local Development

`murakumo-gallery` は seimei / sabitori にも依存しているデモ用バイナリで、
ビルドが重いため `default-members` で通常ビルドからは除外しています。

gallery をビルドする場合は明示的に指定:

```sh
cargo build -p murakumo-gallery
```

seimei / sabitori を手元で編集しながら Murakumo を開発する場合は、
ルート `Cargo.toml` の `[patch]` セクションのコメントを外してください。
`../seimei`, `../sabitori` にそれぞれリポジトリが clone されている前提です。

```
myapp/
├── seimei/      # https://github.com/Mutafika/seimei
├── sabitori/    # https://github.com/Mutafika/sabitori
└── murakumo/
```

## License

MIT

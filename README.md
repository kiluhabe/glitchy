# glitchy

iPhone で撮った動画から顔を検出し、モザイクとグリッチ効果で隠すコマンドラインツールです。
出力は元の形式（HEVC / H.264、HDR HLG）、画質、音声を保ったまま書き出します。

> [!NOTE]
> vibe coding で作ったプロトタイプです。動作は作者が私的に使う範囲で確かめただけで、それ以外の環境や動画での動作は保証しません。仕様やオプションは予告なく変わることがあります。

![block / pixelsort / displace](docs/images/effects.jpg)

左から `--effect block`、`pixelsort`、`displace`（いずれも `--intensity 0.5`）。

## 必要なもの

- Python 3.12 と [uv](https://docs.astral.sh/uv/)
- `ffmpeg` / `ffprobe`（`libx264` と `libx265` を含むビルド。`brew install ffmpeg` で入ります）

```sh
uv sync
```

顔検出のモデルは同梱していないので、`models/` にダウンロードしてください。`yunet` を使わないなら 2 つ目は不要です。

```sh
mkdir -p models
curl -L -o models/blaze_face_short_range.tflite \
  https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite
curl -L -o models/face_detection_yunet_2023mar.onnx \
  https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
```

- BlazeFace（`mediapipe`、既定）: [MediaPipe Face Detector](https://ai.google.dev/edge/mediapipe/solutions/vision/face_detector)、Apache License 2.0
- YuNet（`yunet`）: [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)、MIT License

## 使い方

```sh
uv run glitchy IMG_0001.mov                      # IMG_0001_glitched.mov に書き出す
uv run glitchy IMG_0001.mov -o out.mov --effect pixelsort --intensity 0.8
uv run glitchy IMG_0001.mov --encoder videotoolbox   # macOS のハードウェアで高速に書き出す
```

| オプション | 既定値 | 説明 |
|---|---|---|
| `-o, --output` | `<入力>_glitched.<拡張子>` | 出力先（`.mov` / `.mp4` / `.m4v`） |
| `--effect` | `block` | `block`、`pixelsort`、`displace` から選ぶ |
| `--intensity` | `0.5` | 0.0〜1.0。0 はただのモザイク、大きいほど粗く派手になる |
| `--max-faces` | `3` | 1 フレームで処理する顔の数の上限 |
| `--detector` | `mediapipe` | `mediapipe` か `yunet`。`yunet:path/to/model.onnx` のようにモデルも指定できる |
| `--encoder` | `software` | `software`（libx265 / libx264、ファイルが小さい）か `videotoolbox`（数倍速いが 3 割ほど大きい） |
| `--detail` | `32` | 16〜48。モザイク 1 ブロックを描く画素数。大きいほど大きな顔でも細かく崩れるが遅い |
| `--seed` | なし | 揺れの乱数を固定して、同じ結果を再現する |
| `--force` | — | 既存の出力を上書きする |

顔がひとつも見つからなかった場合は、何も書き出さずにエラーで終了します。

## 仕組み

処理は動画を 2 回読む 2 パス構成です。

1. **検出パス**
   長辺 1280px に縮小したフレームで顔を検出します。上を向いていない顔に備えて、正立で見つからないフレームは回転させて検出し直します。
   検出結果はフレームをまたいで顔ごとに追跡し、どのフレームのどこを隠すかの計画を立てます。
   - 同じ顔の検出が 3 秒以内に途切れても、その間は隠し続けます。途切れている時間が長いほど隠す範囲を広げ、取りこぼしを防ぎます。
   - 最初に見つかる 0.3 秒前と、最後に見つかった 0.3 秒後までを隠します。それより外のフレームには手を加えません。
2. **描画パス**
   フルサイズのフレームを元の YUV 4:2:0 のまま受け取り、計画にある顔の領域だけを RGB に変換して加工します。
   - 顔の枠を 1.4 倍に広げた領域をモザイクにします。区切りは顔に合わせて置くので、顔が動いても格子がちらつきません。
   - そのモザイクの上に、選んだエフェクトを顔ごとの揺れ（jitter）付きで重ねます。領域の内側に元の画素は残りません。
   - 加工したフレームは ffmpeg に渡してエンコードし、元動画の音声、メタデータ、色情報（HLG など）をそのまま付けます。

フレーム全体を RGB に変換しないことと、大きなブロックを `--detail` の解像度で描いてから拡大することで、4K の HDR 動画でも短時間で処理できます。

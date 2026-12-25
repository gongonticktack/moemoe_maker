# moemoe_maker

Irodori-TTS v5 を使って、日本語の音声を生成するアプリだよ。
声の説明、参照音声、話し方、タグを組み合わせて、自然な音声を作れるよ。

![moenama](assets/moenama.webp)

## 起動方法

Windows では `start.bat` をダブルクリックしてね。
初回だけ Python 3.12 の仮想環境を作って、依存関係を入れるよ。
起動したらブラウザで `http://127.0.0.1:7860/` が開くよ。

手動で起動する場合はこうだよ。

```bash
uv sync --extra cu132
uv run --no-sync python app/gradio_app.py
```

## フォルダ構成

| フォルダ | 中身 |
| --- | --- |
| `app/` | Web UI 本体（Gradio） |
| `core/` | TTS エンジン（`irodori_tts` パッケージ） |
| `scripts/` | 推論・学習・変換などの CLI |
| `training/` | 学習用コンフィグ |
| `tests/` | テスト |
| `docs/` | ドキュメント |
| `assets/` | アイコンなどの素材 |
| `skills/` | エージェント用スキル |

## CLI

```bash
# 推論
uv run --no-sync python scripts/infer.py --help

# 学習
uv run --no-sync python scripts/train.py --config training/configs/train_v5_small.yaml
```

詳しい使い方は `docs/` を見てね。
元の Irodori-TTS の README は `docs/irodori-readme.md` にあるよ。

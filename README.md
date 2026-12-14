# small-llm-lab

PyTorch でゼロから小型 LLM（Dense Transformer）を事前学習するための最小構成テンプレートです。  
**ローカル GPU（Windows / RTX 3060 12GB / RAM 16GB）** での手軽な動作検証と、**Google Colab（A100 40GB + Google Drive）** での本番学習の両方に対応しています。

## 特徴

- **モダンな最小 Dense Transformer (`src/model/`)**: RMSNorm / RoPE / SwiGLU / GQA / PyTorch SDPA (`F.scaled_dot_product_attention`)
- **実験しやすい疎結合設計**: `MLP`・`TransformerBlock`・`SmallLM.compute_loss` を独立して切り離しており、将来的な MoE・Looped Transformer・MTP（Multi-Token Prediction）への拡張が容易です
- **低 RAM ストリーミング前処理 (`src/prepare_data.py`, `src/dataset.py`)**: Hugging Face Datasets をストリーミングでトークン化し、`numpy.memmap` 用の `train.bin` / `val.bin`（`uint16` または語彙サイズに応じて `uint32`）と `meta.json` を生成します
- **実践的な学習ループ (`src/train.py`)**: YAML + CLI 上書き、AMP（`bf16` / `fp16` / `fp32`）、勾配累積、Gradient Checkpointing、Warmup 付き Cosine LR、勾配クリッピング、定期評価、サンプル生成、チェックポイント保存＆`auto_resume`

## ディレクトリ構成

```text
small-llm-lab/
├── configs/
│   ├── local_3060_12gb.yaml   # ローカル検証用（約 20M パラメータ）
│   └── colab_a100_40gb.yaml   # Google Colab A100 本番用（約 100M パラメータ）
├── notebooks/
│   └── train_colab.ipynb      # Colab 用ランチャーノートブック
├── src/
│   ├── config.py              # YAML 読み込み・CLI 上書き・最新 ckpt 探索
│   ├── dataset.py             # numpy.memmap 低 RAM データローダー
│   ├── generate.py            # チェックポイントからの推論 CLI
│   ├── prepare_data.py        # ストリーミングデータ前処理
│   ├── train.py               # 共通学習スクリプト
│   └── model/
│       ├── config.py          # ModelConfig
│       ├── layers.py          # RMSNorm, RoPE, CausalSelfAttention, MLP, TransformerBlock
│       └── transformer.py     # SmallLM
├── tests/
│   └── test_smoke.py          # CPU で数秒で終わるスモークテスト
├── requirements.txt
└── README.md
```

---

## 1. Windows ローカル環境での実行手順（RTX 3060 12GB / RAM 16GB）

### セットアップ

PowerShell でリポジトリをクローンし、仮想環境を作成します。  
PyTorch はお使いの CUDA バージョンに合わせて [PyTorch 公式サイト](https://pytorch.org/get-started/locally/) のコマンドで導入した上で、残りの依存パッケージをインストールしてください。

```powershell
git clone https://github.com/yakitori1129/small-llm-lab.git
cd small-llm-lab

python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 例: CUDA 12.4 版 PyTorch を導入してから残りをインストール
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

### データ準備（軽量テスト / 検証用）

`configs/local_3060_12gb.yaml` はデフォルトで `roneneldan/TinyStories` と `gpt2` トークナイザーを使用します（`max_tokens: 20000000`）。  
まずは数百万トークンで素早くパイプラインを確認する場合は `--max-tokens` でさらに絞れます。

```powershell
# 少トークンで素早くテストする場合
python src/prepare_data.py --config configs/local_3060_12gb.yaml --max-tokens 1000000

# 設定ファイルどおり（20M トークン）で準備する場合
python src/prepare_data.py --config configs/local_3060_12gb.yaml
```

### 事前学習の実行

```powershell
python src/train.py --config configs/local_3060_12gb.yaml
```

`--override`（または `-o`）で任意の YAML 設定をコマンドラインから上書きできます。

```powershell
python src/train.py --config configs/local_3060_12gb.yaml -o train.max_steps=500 -o train.learning_rate=3e-4
```

### テキスト生成

```powershell
python src/generate.py --checkpoint checkpoints/local_3060_12gb --prompt "Once upon a time,"
# 対話モード
python src/generate.py --checkpoint checkpoints/local_3060_12gb --interactive
```

---

## 2. Google Colab（A100 40GB）での実行手順

1. [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb) を Google Colab で開きます（ランタイムのタイプを **A100 GPU** に設定）。
2. セルを上から順に実行すると、Google Drive マウント → リポジトリ clone/pull → `pip install -r requirements.txt` → `prepare_data.py` → `train.py` が実行されます。
3. データ（`data_dir`）とチェックポイント（`checkpoint_dir`）は Google Drive 上に保存され、`auto_resume: true` によりセッション切断後も最新チェックポイントから自動で再開できます。

### 日英トークナイザー・データセットへの差し替え

`configs/colab_a100_40gb.yaml` は `model.vocab_size: null` に設定されており、`meta.json` から語彙サイズを自動読み込みします（語彙数が 65,535 を超える場合は自動で `uint32` が使われます）。  
データセットとトークナイザーを差し替える際は `configs/colab_a100_40gb.yaml` の `data` セクション（または `--override`）を変更するだけで学習を実行できます。

```yaml
data:
  data_dir: /content/drive/MyDrive/small-llm-lab/data/ja_en_corpus
  dataset: <your-hf-dataset>
  dataset_config: null
  text_field: text
  tokenizer_name: <your-ja-en-tokenizer>
```

---

## 3. テストの実行

CPU のみ・ネットワーク不要で数秒以内に完了するスモークテストが含まれています。

```bash
pytest -v
```
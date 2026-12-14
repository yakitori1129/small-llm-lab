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
│   ├── local_3060_12gb.yaml        # ローカル検証用（約 20M パラメータ）
│   ├── colab_a100_40gb.yaml        # Google Colab A100 本番用（約 100M パラメータ）
│   ├── colab_ja_100m_pretrain.yaml # 日本語 100M 事前学習用（ClimbMix-Ja）
│   └── colab_ja_100m_sft.yaml      # 日本語 100M SFT 用（databricks-dolly-15k-ja）
├── notebooks/
│   ├── train_colab.ipynb           # 英語 TinyStories 用ランチャー
│   ├── 01_prepare_ja_data_cpu.ipynb # [CPU] 日本語 32k トークナイザー＆前処理
│   └── 02_train_ja_100m_gpu.ipynb   # [A100 GPU] 日本語 100M 事前学習＆SFT
├── src/
│   ├── chat.py                     # SFT 済みモデルの対話 CLI
│   ├── chat_format.py              # チャット特殊トークン＆Loss Masking 共通定義
│   ├── config.py                   # YAML 読み込み・CLI 上書き・最新 ckpt 探索
│   ├── dataset.py                  # numpy.memmap 低 RAM データローダー
│   ├── generate.py                 # チェックポイントからの推論 CLI
│   ├── prepare_data.py             # ストリーミングデータ前処理
│   ├── sft.py                      # SFT（チャット化）学習スクリプト
│   ├── train.py                    # 共通事前学習スクリプト
│   ├── train_tokenizer.py          # 日本語 32k BPE トークナイザー学習
│   └── model/
│       ├── config.py               # ModelConfig
│       ├── layers.py               # RMSNorm, RoPE, CausalSelfAttention, MLP, TransformerBlock
│       └── transformer.py          # SmallLM
├── tests/
│   ├── test_smoke.py               # 既存英語・共通スモークテスト
│   └── test_ja_sft.py              # 日本語トークナイザー・SFT・Chat テスト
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

## 3. 日本語 100M モデルの事前学習（ClimbMix-Ja）＋ SFT（Colab 2 ステップ構成）

GPU Compute Unit（CU）の消費を抑えるため、**CPU ランタイムでの前処理**と **A100 GPU ランタイムでの学習**を 2 つのノートブックに分離しています。

### ステップ 1: CPU ランタイムでトークナイザー＆データ準備

1. [`notebooks/01_prepare_ja_data_cpu.ipynb`](notebooks/01_prepare_ja_data_cpu.ipynb) を Google Colab で開き、ランタイムを **CPU（可能ならハイメモリ）** に設定して上から実行します。
2. `src/train_tokenizer.py` により `KantaHayashiAI/ClimbMix-Ja` から 32k 語彙の日本語 BPE トークナイザー（チャット特殊トークン `<|bos|>`, `<|eos|>`, `<|pad|>`, `<|user|>`, `<|assistant|>` 登録済み）を作成します。
3. 続けて `src/prepare_data.py` で事前トークン化（デフォルト 2.5B トークン、お試し時はノートブック内の `MAX_TOKENS = 50_000_000` に変更）を行い、Google Drive (`/content/drive/MyDrive/small-llm-lab/data/ja_100m/`) に `train.bin` / `val.bin` / `meta.json` / `tokenizer/` を保存します。
4. 完了後は `AUTO_DISCONNECT = True` により自動でランタイムを切断します。

### ステップ 2: A100 GPU ランタイムで事前学習＋SFT

1. [`notebooks/02_train_ja_100m_gpu.ipynb`](notebooks/02_train_ja_100m_gpu.ipynb) を開き、ランタイムを **A100 GPU（40GB）** に設定して実行します。
2. Google Drive 上の学習データを Colab ローカル SSD (`/content/data/ja_100m/`) にコピーして高速読み込みしつつ、チェックポイントのみ Google Drive（`ja_100m_pretrain` / `ja_100m_sft`）へ保存するため、途中切断時も `auto_resume: true` で再開できます。
3. `configs/colab_ja_100m_pretrain.yaml` で事前学習を実行後、`RUN_SFT = True` なら続けて `configs/colab_ja_100m_sft.yaml`（`kunishou/databricks-dolly-15k-ja`、Assistant 回答部分のみ Loss 計算）でチャット化を行います。
4. 学習セル全体が `try ... finally` で保護されており、正常終了・エラー終了にかかわらず **60 秒カウントダウン後に `google.colab.runtime.unassign()`** を実行して CU 浪費を防ぎます。

### CLI から個別に実行する場合

```bash
# 1. 日本語 32k トークナイザー学習
python src/train_tokenizer.py --dataset KantaHayashiAI/ClimbMix-Ja --vocab-size 32000 --output-dir data/ja_100m/tokenizer

# 2. 事前学習データの作成（ローカルお試し用に 50M トークンへ制限する例）
python src/prepare_data.py --config configs/colab_ja_100m_pretrain.yaml --tokenizer data/ja_100m/tokenizer --output-dir data/ja_100m --max-tokens 50000000

# 3. 日本語事前学習（target_tokens は 2B〜4B に上書き可能）
python src/train.py --config configs/colab_ja_100m_pretrain.yaml --data-dir data/ja_100m -o train.target_tokens=2500000000

# 4. SFT（チャット化）
python src/sft.py --config configs/colab_ja_100m_sft.yaml

# 5. 日本語チャット対話 CLI
python src/chat.py --checkpoint checkpoints/ja_100m_sft
python src/chat.py --checkpoint checkpoints/ja_100m_sft --prompt "日本の四季について教えてください。"
```

---

## 4. テストの実行

CPU のみ・ネットワーク不要で数秒以内に完了するスモークテストが含まれています。

```bash
pytest -v
```
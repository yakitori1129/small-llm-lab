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
│   ├── 01_prepare_ja_data_cpu.ipynb # [CPU] 日本語 32k トークナイザー＆前処理（分割安全転送）
│   └── 02_train_ja_100m_gpu.ipynb   # [GPU] 全 Colab GPU 自動最適化 事前学習＆SFT
├── src/
│   ├── chat.py                     # SFT 済みモデルの対話 CLI
│   ├── chat_format.py              # チャット特殊トークン＆Loss Masking 共通定義
│   ├── config.py                   # YAML 読み込み・CLI 上書き・候補 ckpt 探索
│   ├── dataset.py                  # numpy.memmap 低 RAM データローダー
│   ├── eval_ja.py                  # 日本語評価（BPB / PPL / JCommonsenseQA / モデル比較）
│   ├── generate.py                 # チェックポイントからの推論 CLI
│   ├── gpu_autotune.py             # GPU 自動検出・T4 ガード・バッチ自動最適化
│   ├── prepare_data.py             # ストリーミングデータ前処理
│   ├── sft.py                      # SFT（チャット化）学習スクリプト
│   ├── train.py                    # 共通事前学習スクリプト（5分毎安全保存・緊急保存対応）
│   ├── train_tokenizer.py          # 日本語 32k BPE トークナイザー学習
│   └── model/
│       ├── config.py               # ModelConfig
│       ├── layers.py               # RMSNorm, RoPE, CausalSelfAttention, MLP, TransformerBlock
│       └── transformer.py          # SmallLM
├── tests/
│   ├── test_smoke.py               # 既存英語・共通スモークテスト
│   ├── test_ja_sft.py              # 日本語トークナイザー・SFT・Chat テスト
│   ├── test_gpu_autotune_and_safe_ckpt.py # GPU 自動最適化・5分保存・2世代復旧テスト
│   └── test_eval_ja.py             # BPB / JCommonsenseQA / 比較テーブルテスト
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

GPU Compute Unit（CU）の消費を抑えつつ Google Drive FUSE 上の破損を防ぐため、**CPU ランタイムでの分割前処理**と **T4 以外の全 GPU 自動最適化＋5 分毎安全保存**を採用しています。

### ステップ 1: CPU ランタイムでトークナイザー＆分割データ準備

1. [`notebooks/01_prepare_ja_data_cpu.ipynb`](notebooks/01_prepare_ja_data_cpu.ipynb) を Google Colab で開き、ランタイムを **CPU（可能ならハイメモリ）** に設定して上から実行します。
2. `src/train_tokenizer.py` により `KantaHayashiAI/ClimbMix-Ja` から 32k 語彙の日本語 BPE トークナイザー（チャット特殊トークン `<|bos|>`, `<|eos|>`, `<|pad|>`, `<|user|>`, `<|assistant|>` 登録済み）を作成します。
3. 続けてローカル SSD (`/content/tmp_ja_100m`) へトークン化（デフォルト 2.5B トークン、お試し時は `MAX_TOKENS = 50_000_000`）を書き出した後、`split -b 1000M` で `train.bin.part.*` に分割して Google Drive へコピーし、`drive.flush_and_unmount()` → 再マウントしてバイト数整合性を検証します。
4. 完了後は `AUTO_DISCONNECT = True` により自動でランタイムを切断します。

### ステップ 2: Colab GPU ランタイム（L4 / A100 / H100 / RTX PRO 6000 等）で事前学習＋SFT

1. [`notebooks/02_train_ja_100m_gpu.ipynb`](notebooks/02_train_ja_100m_gpu.ipynb) を開き、**T4 以外の GPU ランタイム**（L4 / A100 40GB / A100 80GB / H100 / RTX PRO 6000 等）を選択して実行します。
2. Drive 上の `train.bin.part.*`（または `train.bin`）をローカル SSD (`/content/data/ja_100m/`) へ `cat` 結合／コピーし、`meta.json` の `train_tokens` とバイトサイズが一致することを検証します。
3. `--auto-gpu`（YAML `auto_gpu: true`）により GPU を自動判定します：
   - **T4 ガード**: T4 が検出された場合は `abort_on_t4: true` により警告を表示して安全終了します。
   - **自動最適化＆有効バッチサイズ維持**: CC >= 8.0 は `bf16` + TF32 + fused AdamW + `torch.compile`、CC < 8.0（V100 等）は `fp16` + GradScaler へ自動切替。さらに異なる GPU 間でレジュームしても学習曲線が崩れないよう、有効バッチサイズ（`micro_batch_size * grad_accum_steps = 128`）を厳密に維持したまま VRAM に応じて `micro_batch_size` / `grad_accum_steps` / `grad_checkpointing` を自動調整します。
4. **5 分ごとの安全な 2 世代チェックポイント保存**: `save_interval_minutes: 5.0` によりローカル一時領域 (`/tmp/small_llm_ckpt`) 書き出し → Drive 上 `latest.pt.tmp` へサイズ検証付き `fsync` コピー → 既存 `latest.pt` を `prev.pt` へ退避 → `latest.pt` へアトミックリネームします。再開時は `latest.pt` 破損時でも `prev.pt` に自動フォールバックし、`KeyboardInterrupt` / `SIGTERM` 受信時は緊急保存を実行します。
5. 学習セル全体が `try ... finally` で保護されており、正常終了・エラー終了にかかわらず **60 秒カウントダウン → `drive.flush_and_unmount()` → `google.colab.runtime.unassign()`** を実行します。

### CLI から個別に実行する場合

```bash
# 1. 日本語 32k トークナイザー学習
python src/train_tokenizer.py --dataset KantaHayashiAI/ClimbMix-Ja --vocab-size 32000 --output-dir data/ja_100m/tokenizer

# 2. 事前学習データの作成（ローカルお試し用に 50M トークンへ制限する例）
python src/prepare_data.py --config configs/colab_ja_100m_pretrain.yaml --tokenizer data/ja_100m/tokenizer --output-dir data/ja_100m --max-tokens 50000000

# 3. 日本語事前学習（GPU 自動最適化＆5分毎安全保存）
python src/train.py --config configs/colab_ja_100m_pretrain.yaml --data-dir data/ja_100m --auto-gpu -o train.target_tokens=2500000000

# 4. SFT（チャット化）
python src/sft.py --config configs/colab_ja_100m_sft.yaml

# 5. 日本語チャット対話 CLI
python src/chat.py --checkpoint checkpoints/ja_100m_sft
python src/chat.py --checkpoint checkpoints/ja_100m_sft --prompt "日本の四季について教えてください。"
```

---

## 4. 日本語性能評価（BPB / PPL / JCommonsenseQA）

蒸留・MoE・MTP 等の実験で客観的なベースライン比較を行うため、`src/eval_ja.py` で以下を計測し、`eval_results/<name>.json` へ保存します。

- **BPB（Bits Per Byte）＆ Perplexity**: 学習に使っていない `wikimedia/wikipedia` (`20231101.ja`) の先頭固定件数（デフォルト `--bpb-docs 200`、または `--bpb-text-file` でローカルファイル指定）を評価し、トークナイザー非依存の指標 $\text{BPB} = \text{total\_nll\_nats} / (\ln(2) \cdot \text{total\_utf8\_bytes})$ を算出します。
- **JCommonsenseQA（5 択）**: `sbintuitions/JCommonsenseQA` (`validation`) に対し、選択肢部分の条件付き対数確率から `acc_raw`（合計対数確率）と `acc_norm`（UTF-8 バイト長またはトークン長で正規化）、およびランダム基準（20.0%）との差分を表示します。

```bash
# 単一チェックポイントの評価（eval_results/ja_100m_base.json に保存）
python src/eval_ja.py \
  --checkpoint checkpoints/ja_100m_pretrain/latest.pt \
  --tokenizer data/ja_100m/tokenizer \
  --name ja_100m_base

# 軽量・ローカルテキスト評価の例
python src/eval_ja.py \
  --checkpoint checkpoints/ja_100m_pretrain/latest.pt \
  --bpb-text-file path/to/eval_ja.txt \
  --bpb-docs 50 \
  --jcqa-max-samples 200 \
  --name ja_100m_quick

# 複数チェックポイントの一括評価＆一覧比較テーブル表示
python src/eval_ja.py \
  --checkpoint checkpoints/ja_100m_base/latest.pt checkpoints/ja_100m_moe/latest.pt \
  --name ja_100m_base ja_100m_moe

# 保存済み JSON 結果からの比較テーブル表示
python src/eval_ja.py --compare eval_results/
```

---

## 5. テストの実行

CPU のみ・ネットワーク不要で数秒以内に完了するスモークテストが含まれています。

```bash
pytest -v
```
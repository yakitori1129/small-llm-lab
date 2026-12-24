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
│   ├── local_3060_12gb.yaml             # ローカル検証用（約 20M パラメータ）
│   ├── colab_a100_40gb.yaml             # Google Colab A100 本番用（約 100M パラメータ）
│   ├── colab_ja_100m_pretrain.yaml      # 日本語 100M 事前学習用（ClimbMix-Ja）
│   ├── colab_ja_100m_sft.yaml           # 日本語 100M SFT 用（databricks-dolly-15k-ja）
│   ├── kaggle_ja_100m_anneal_t4x2.yaml    # Kaggle T4×2 DDP 仕上げ継続学習（Annealing）用
│   ├── ja_300m_a100m_moe_upcycle.yaml     # 日本語 300M-A100M MoE+MTP+Muon 継続学習用
│   └── ja_300m_v2_calm3_pretrain.yaml     # 第2世代 日本語 300M Dense (mHC+QK-Norm+Gated Attn+MTP)
├── notebooks/
│   ├── train_colab.ipynb                # 英語 TinyStories 用ランチャー
│   ├── 01_prepare_ja_data_cpu.ipynb     # [CPU] 日本語 32k トークナイザー＆前処理（分割安全転送）
│   ├── 02_train_ja_100m_gpu.ipynb       # [GPU] 全 Colab GPU 自動最適化 事前学習＆SFT
│   ├── 03_anneal_kaggle_t4x2.ipynb      # [Kaggle T4×2] DDP 仕上げ継続学習＋HF Hub 自動同期
│   ├── 04_prepare_tokens_hf_cpu.ipynb   # [CPU] トークンデータ生成＆HF Dataset アップロード
│   ├── 05_train_moe_upcycle_universal.ipynb # [Colab/Kaggle共通] 300M-A100M MoE+MTP 継続学習
│   ├── 06_prepare_calm3_tokens_cpu.ipynb # [CPU] calm3 (uint16) 3.0B データ生成＆HF Dataset 保存
│   └── 07_train_ja_300m_v2_universal.ipynb # [TPU/GPU全環境] ja_300m_v2 相互レジューム学習
├── src/
│   ├── chat.py                          # SFT 済みモデルの対話 CLI
│   ├── chat_format.py                   # チャット特殊トークン＆Loss Masking 共通定義
│   ├── config.py                        # YAML 読み込み・CLI 上書き・候補 ckpt 探索
│   ├── dataset.py                       # numpy.memmap 低 RAM データローダー（DDP 対応）
│   ├── eval_ja.py                       # 日本語評価（BPB / PPL / JCommonsenseQA / モデル比較）
│   ├── generate.py                      # チェックポイントからの推論 CLI
│   ├── gpu_autotune.py                  # GPU 自動検出・T4 ガード・DDP バッチ自動最適化
│   ├── hf_sync.py                       # Hugging Face Hub (Model/Dataset/Progress/Squash) 同期
│   ├── optim.py                         # ハイブリッド Muon (NS-5) ＋ AdamW オプティマイザ
│   ├── prepare_anneal_data.py           # 混合トークン生成（--log-interval-sec / --push-hf-dataset）
│   ├── prepare_data.py                  # ストリーミングデータ前処理
│   ├── sft.py                           # SFT（チャット化）学習スクリプト（metrics.jsonl 出力）
│   ├── train.py                         # 共通事前学習スクリプト（DDP / Muon / --init-from）
│   ├── train_tpu.py                     # TPU (torch_xla) 学習ランナー（CPU 互換 latest.pt 保存）
│   ├── train_tokenizer.py               # 日本語 32k BPE トークナイザー学習
│   ├── upcycle.py                       # Dense 100M -> 300M-A100M MoE+MTP Drop-Upcycling 変換
│   ├── web_chat.py                      # ローカル Web チャット GUI バックエンド (FastAPI + SSE)
│   ├── static/
│   │   └── index.html                   # Web 版 Gemini 風オフライン UI（単一 HTML/CSS/JS）
│   └── model/
│       ├── config.py                    # ModelConfig（Dense / MoE / MTP / mHC / QK-Norm / Gated Attn）
│       ├── layers.py                    # RMSNorm, RoPE, CausalSelfAttention, MLP, TransformerBlock
│       ├── mhc.py                       # mHC (Sinkhorn-Knopp 二重確率行列残差ストリーム)
│       ├── moe.py                       # 細粒度 Shared Expert MoE + ALF-LB + Router Z-Loss
│       ├── mtp.py                       # 学習専用 Multi-Token Prediction (t+2) ヘッド
│       └── transformer.py               # SmallLM
├── tests/
│   ├── test_smoke.py                    # 既存英語・共通スモークテスト
│   ├── test_ja_sft.py                   # 日本語トークナイザー・SFT・Chat テスト
│   ├── test_gpu_autotune_and_safe_ckpt.py # GPU 自動最適化・5分保存・2世代復旧テスト
│   ├── test_eval_ja.py                  # BPB / JCommonsenseQA / 比較テーブルテスト
│   ├── test_kaggle_ddp_anneal.py        # Kaggle DDP・Annealing・HF 同期・リアルタイムログテスト
│   ├── test_moe_mtp_muon_upcycle.py     # MoE / MTP / Drop-Upcycling / Muon / HF Dataset 分離テスト
│   ├── test_web_chat.py                 # Web チャット GUI・SSE・確率可視化・アリーナ比較テスト
│   └── test_v2_architecture.py          # Gen-2 mHC・QK-Norm・Gated Attn・TPU/GPU 互換テスト
├── start_chat_gui.bat                   # Windows ワンクリック起動ランチャー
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

## 5. Kaggle Notebooks（T4 × 2 DDP）での仕上げ継続学習（Annealing）

Colab 等で事前学習した日本語 100M ベースモデルに対して、Kaggle Notebooks の無料 GPU（**T4 × 2 枚・PyTorch DDP 並列**）で高品質データ混合（`ClimbMix-Ja` 40% + 日本語 Wikipedia 30% + `japanese-magpie-sft-100k` 30%）による仕上げ継続学習（Mid-training / Annealing）を実行できます。

### Kaggle 側の事前準備

1. **Notebook 設定**: Kaggle Notebook を開き、右ペインの **Settings** から以下を設定します。
   - **Accelerator**: `GPU T4 x2`
   - **Internet**: `ON`
2. **Kaggle Secrets への `HF_TOKEN` 登録（任意・推奨）**:
   - Hugging Face の Write 権限付きアクセストークンを用意し、Kaggle Notebook 上部メニューの **Add-ons → Secrets → Add a new secret** から Label: `HF_TOKEN` として登録してチェックをオンにします（未設定でもローカル `/kaggle/working/` 保存でそのまま動作します）。
   - `HF_TOKEN` と `--hf-repo-id`（例：`yakitori1129/ja-100m-anneal`）が有効な場合、Private リポジトリが自動作成され、起動時の `latest.pt` 自動ダウンロード復元および 20 分ごと・終了時・中断時の自動バックアップが有効になります（通信エラー時は警告のみで学習は継続します）。
3. **ベースモデルの用意**: [`notebooks/03_anneal_kaggle_t4x2.ipynb`](notebooks/03_anneal_kaggle_t4x2.ipynb) を実行し、セル内の `BASE_HF_REPO_ID`（または Kaggle Dataset の `BASE_KAGGLE_INPUT_DIR`）を指定すると、既存の 32k `tokenizer/` とベースモデル `latest.pt` を取得してそのまま Annealing を開始できます。

### CLI での実行例（2 GPU DDP）

```bash
# 1. 高品質混合データ（デフォルト 0.3B トークン）の作成
python src/prepare_anneal_data.py \
  --tokenizer /kaggle/working/tokenizer \
  --output-dir /kaggle/working/data/ja_100m_anneal \
  --max-tokens 300000000 \
  --general-ratio 0.4 \
  --wiki-ratio 0.3 \
  --dialogue-ratio 0.3

# 2. T4 × 2 DDP 並列で仕上げ継続学習（--init-from で重みのみ復元、660 分で安全自主終了）
torchrun --standalone --nproc_per_node=2 src/train.py \
  --config configs/kaggle_ja_100m_anneal_t4x2.yaml \
  --init-from /kaggle/working/base_ckpt/latest.pt \
  --auto-gpu \
  --no-abort-on-t4 \
  --max-wall-minutes 660 \
  --hf-repo-id yakitori1129/ja-100m-anneal
```

- **DDP ＆ T4 自動フォールバック**: `torchrun`（`WORLD_SIZE=2`）時は `rank 0` のみがログ出力・評価・チェックポイント保存・HF Hub アップロードを行い、グローバル有効バッチサイズ（`micro_batch * grad_accum * world_size = 128`）を維持したまま `grad_accum_steps` を自動分割します。`--no-abort-on-t4` 時は自動で `fp16` + `GradScaler`、`compile: false`、`grad_checkpointing: true` が選択されます。
- **`--init-from` vs `auto_resume`**: `checkpoint_dir` に `latest.pt` / `prev.pt`（または HF Hub 上にバックアップ）が既に存在する場合は `auto_resume: true` によるレジュームが優先され、初回起動時のみ `--init-from` の重み（`step=0`, `tokens_seen=0`, 新規 Optimizer & 低め Cosine LR `1e-4 -> 1e-5`）で開始します。
- **`--max-wall-minutes 660`**: Kaggle の 12 時間強制終了前にステップ区切りで最新チェックポイントを保存・同期し、終了コード `0` で綺麗に終了します。
- **リアルタイムログ ＆ `metrics.jsonl`**: 全進捗ログに `flush=True` を適用し、`notebooks/02_train_ja_100m_gpu.ipynb` および `notebooks/03_anneal_kaggle_t4x2.ipynb` は `PYTHONUNBUFFERED=1` ＋ `subprocess.Popen(..., bufsize=1)` でセル出力へ 1 行ずつリアルタイム表示します。各ステップ・評価指標は `<checkpoint_dir>/metrics.jsonl` にも追記保存されます。

---

## 6. 日本語 300M-A100M MoE+MTP 継続学習（Drop-Upcycling ＋ Muon ＋ HF Dataset 分離）

学習済み 100M Dense モデル（例: `yakitori1129/ja-100m-anneal-v2`）を、**約 289M 総パラメータ / 活性約 126M（非 Embedding 約 101.5M）** の最新鋭 MoE+MTP モデルへ拡張して継続学習するための機能群です（[configs/ja_300m_a100m_moe_upcycle.yaml](configs/ja_300m_a100m_moe_upcycle.yaml)）。既存の Dense 設定・`eval_ja.py`・`sft.py`・`generate.py`・`chat.py` は後方互換のまま利用できます。

- **細粒度 Shared Expert MoE ＋ ALF-LB (`src/model/moe.py`)**: Layer 0 は安定性のため Dense のまま残し、Layer 1 以降を 0.5 倍中間次元の Shared Expert (`num_shared_experts=1`) ＋ Routed Experts (`num_routed_experts=8`, `top_k=2`) 化。補助ロスなしの動的バイアス平衡化（ALF-LB）・弱い Router Z-Loss（任意）・DDP で 0 トークンの Expert でもクラッシュしないゼロ勾配保護を備えています。
- **MTP（Multi-Token Prediction, `src/model/mtp.py`）**: 学習時のみ 2 トークン先（`t+2`）を同時予測する軽量ブロック 1 層（`mtp_loss_weight=0.3`、Embedding / LM Head は本体と重み共有）を有効化し、推論・評価時（`eval_ja.py` / `generate.py` / `chat.py`）は自動的にスキップします。
- **Dense 100M → 300M-A100M Drop-Upcycling (`src/upcycle.py`)**: Dense 重みを Shared / Routed Experts へ分割複製しつつ Routed Expert の一定割合（デフォルト `--drop-ratio 0.3`）を統計量合わせでランダム再初期化して多様性を確保し、出力分散を保つ `routed_scaling_factor` を自動計算します。
- **ハイブリッド Muon ＋ AdamW Optimizer (`src/optim.py`)**: Attention 投影・Dense FFN・各 Expert FFN の 2D 行列重みは 5 ステップ Newton-Schulz 直交化付き Muon で更新し、Embedding・LM Head・Router・RMSNorm は AdamW で更新します（`optimizer: muon_adamw` / `adamw` 切替可、チェックポイント再開と GradScaler に完全対応）。

### Step A: CPU でトークン化データを生成して HF Dataset へ分離保存

[notebooks/04_prepare_tokens_hf_cpu.ipynb](notebooks/04_prepare_tokens_hf_cpu.ipynb)（Colab CPU / Kaggle CPU 両対応）または CLI を実行し、`KantaHayashiAI/ClimbMix-Ja` (50%) / `wikimedia/wikipedia` (25%) / `alfredplpl/japanese-magpie-sft-100k` (25%) を事前トークン化して Private な Hugging Face Dataset（1GB 超の `train.bin` は自動で `train.bin.part.*` に分割）へ保存します。

```bash
export HF_TOKEN="hf_..."

python src/prepare_anneal_data.py \
  --tokenizer artifacts/tokenizer_ja_32k \
  --output-dir data/ja_100m_moe \
  --max-tokens 1000000000 \
  --general-ratio 0.50 \
  --wiki-ratio 0.25 \
  --dialogue-ratio 0.25 \
  --log-interval-sec 1.0 \
  --push-hf-dataset yakit/ja-100m-moe-data
```

### Step B: Dense → MoE+MTP Drop-Upcycling 変換（ローカル・Colab 共通）

```bash
python src/upcycle.py \
  --input checkpoints/ja_100m_anneal_v2/latest.pt \
  --output checkpoints/ja_300m_a100m_moe_init/init_upcycled.pt \
  --drop-ratio 0.3
```

### Step C: Colab / Kaggle 両対応 MoE 継続学習 ＆ 評価・SFT・対話

[notebooks/05_train_moe_upcycle_universal.ipynb](notebooks/05_train_moe_upcycle_universal.ipynb) を開くと環境（Colab A100/L4/H100 単一 GPU または Kaggle T4×2 DDP）を自動判別し、HF Secrets の `HF_TOKEN` を使って HF Dataset から事前作成済みトークンデータを高速ダウンロードしたうえで、HF Model リポジトリへの自動レジューム＋ 20 分ごとの定期バックアップ付きで学習を実行します。設定セルの `MAX_WALL_MINUTES = None`（Colab フォーム編集対応）で分単位の自動終了タイマーを指定でき、未指定時は Colab=時間制限なし / Kaggle=安全上限（GPU: `630` 分 / TPU: `500` 分、上限超過時は警告付きで自動クランプ）、終了時 `finally:` で `latest.pt`・`metrics.jsonl`・最終進捗 JSON を HF へアップロード → `super_squash_history` → 真の Colab 環境のみ自動切断します。

```bash
# 例 1: Colab 単一 GPU (A100 / L4 / H100 等)
python src/train.py \
  --config configs/ja_300m_a100m_moe_upcycle.yaml \
  --init-from checkpoints/ja_300m_a100m_moe_init/init_upcycled.pt \
  --auto-gpu \
  --hf-repo-id yakit/ja-300m-a100m-moe

# 例 2: Kaggle T4 × 2 DDP（630 分で安全自主終了）
torchrun --standalone --nproc_per_node=2 src/train.py \
  --config configs/ja_300m_a100m_moe_upcycle.yaml \
  --init-from checkpoints/ja_300m_a100m_moe_init/init_upcycled.pt \
  --auto-gpu \
  --no-abort-on-t4 \
  --max-wall-minutes 630 \
  --hf-repo-id yakit/ja-300m-a100m-moe

# MoE+MTP チェックポイントも既存の eval_ja / sft / generate / chat でそのまま使用可能
python src/eval_ja.py --checkpoint checkpoints/ja_300m_a100m_moe/latest.pt --name ja_300m_moe
python src/generate.py --checkpoint checkpoints/ja_300m_a100m_moe/latest.pt --prompt "人工知能とは、"
```

---

## 7. ローカル Web チャット GUI（Web 版 Gemini 風 UI）

SFT 済みの自作モデル（**Dense 100M** および **300M-A100M MoE+MTP** の両方）とブラウザ上で快適に会話・比較できる、オフライン対応の軽量ローカルチャット GUI です。Node.js ビルドや外部 CDN は不要です。

### 起動方法

**Windows 11（ワンクリック起動）**:

リポジトリ直下の [start_chat_gui.bat](start_chat_gui.bat) をダブルクリックします。`.venv\Scripts\python.exe` を自動検出し（無い場合はシステムの `python` へフォールバック）、既定ブラウザで `http://127.0.0.1:7860` を自動で開きます。

**CLI から直接起動**:

```bash
# checkpoints/ 配下のモデルを自動検出して起動
python src/web_chat.py --open-browser

# チェックポイントとトークナイザーを明示指定（T4 等では --dtype fp16）
python src/web_chat.py \
  --checkpoint checkpoints/ja_300m_a100m_moe/latest.pt \
  --tokenizer artifacts/tokenizer_ja_32k \
  --dtype auto \
  --port 7860 \
  --open-browser
```

### 主な機能

- **モデル自動検出 & VRAM 安全ホットスワップ**: `--models-dir`（デフォルト `checkpoints`）配下の `latest.pt` / `*.pt` を自動検出し、UI 上部のドロップダウンから Dense ↔ MoE+MTP を切り替え可能。切替時には旧モデルを解放して `torch.cuda.empty_cache()` を実行するため、12GB VRAM（RTX 3060）でも安全に比較できます。トークナイザーはチェックポイント設定や近傍の `tokenizer/` から自動解決します。
- **次トークン予測確率ヒートマップ & Top-5 候補・What-if 分岐再生成**: 「確率ヒートマップ」トグルを ON にすると、各トークンが確率に応じた色（高＝緑 / 中＝黄 / 低＝赤）でハイライトされます。任意のトークンをクリックすると Top-5 候補と確率（%）がポップオーバー表示され（マルチバイト途中トークンは `<byte: 0x..>` で文字化けなく表示）、別候補をクリックするとそのトークン位置から先を即座にストリーミング再生成できます（`/api/chat/branch`）。
- **MoE エキスパートの「脳内スキャン」可視化**: MoE モデル（`use_moe=True`）推論時のみ一時的な forward フックで各 MoE 層のルーター選択を収集し、返答下部に折りたたみ式の「MoE エキスパート稼働ヒートマップ（層 × Expert）」を表示します。トークンポップオーバー内でもそのトークンで反応した主要 Expert ID を確認できます（Dense モデルでは自動省略）。
- **2 モデル横並びアリーナ比較モード**: 「アリーナ比較」トグルを ON にすると画面が左右 2 カラムに分かれ、左・右モデルをそれぞれ選択して 1 回の送信で回答・速度（`tok/s`）・確率ヒートマップ・MoE 統計を横並び比較できます（`/api/arena/stream`）。2 モデル同時ロードで CUDA OOM が発生した場合は自動的に 1 モデルずつの順次実行へフォールバックします。
- **Chat モード ↔ 補完 (Base) モード切替 & 1問1答モード**: 既存の `<|user|>...<|eos|><|assistant|>` を使う Chat モードと、特殊トークンを挟まず続きを生成する補完（Base）モードをワンクリックで切替可能。小型モデル向けの「1問1答モード」と「＋ 新しいチャット」ボタンも備えています。
- **シード固定 & 定番テストプロンプト集**: 設定ドロワーに `seed` 入力欄（空欄＝ランダム、数値指定で再現可能生成）を追加し、初期画面に Chat 用・補完用の定番テストプロンプトチップを並べてワンクリック送信できます。
- **リアルタイム SSE ストリーミング・設定調整・ローカル保存**: 日本語 UTF-8 安全な逐次配信、即時停止、折りたたみ設定ドロワー（`temperature` / `top_k` / `top_p` / `max_new_tokens` / `repetition_penalty` / `seed`）、「コピー」「やり直し」、`chat_history/conversations.json`（確率情報含む）への自動保存、ダーク / ライト切替に対応しています。

---

## 8. 第 2 世代 日本語 300M Dense (`ja_300m_v2`) — mHC / QK-Norm / Gated Attn / TPU・GPU 全環境対応

[configs/ja_300m_v2_calm3_pretrain.yaml](configs/ja_300m_v2_calm3_pretrain.yaml) を用いた第 2 世代の日本語 300M Dense 事前学習パイプラインです。新フラグはすべてデフォルト `False` のため、既存の Gen-1 Dense・MoE チェックポイントとの後方互換性を 100% 維持しています。

- **mHC (`src/model/mhc.py`, DeepSeek arXiv:2512.24880)**: `use_mhc=true`, `mhc_num_streams=4` により残差ストリームを並列拡張し、読み出し (`H_pre`)・書き戻し (`H_post`)・ストリーム間混合 (`H_res`) を学習。`H_res` は `fp32` の微分可能な Sinkhorn-Knopp 反復で二重確率行列へ射影し、初期状態は恒等写像に近く初期化して信号爆発を防ぎます。
- **QK-Norm / Gated Attention / MTP**: `use_qk_norm=true`（RoPE 前の head_dim RMSNorm）と `use_gated_attention=true`（Attention 出力への sigmoid ゲート、初期バイアス `1.0`）、学習専用の `num_mtp_heads=1`（`mtp_loss_weight=0.3`）を併用可能。すべて静的シェイプの標準 PyTorch 演算で実装しており TPU (XLA) と GPU (CUDA) の両方で動作します。
- **`cyberagent/calm3-22b-chat` トークナイザー (`vocab_size=65024`)**: `uint16` 上限（65,535）以下のため既存の低 RAM `uint16` memmap パイプラインをそのまま活用できます。
- **TPU ↔ GPU シームレス相互レジューム (`src/train_tpu.py` + `src/train.py`)**: 標準 `adamw` と CPU テンソル化した共通スキーマの `latest.pt` により、Kaggle `TPU v5e-8` / Colab TPU で途中まで学習したチェックポイントをそのまま Colab A100 や Kaggle T4×2 で再開でき、逆方向も動作します。グローバル有効バッチサイズは全環境で `128 seqs`（`262,144 tok/step`）を維持します。

### 実行手順（ノートブック 2 本）

1. **データ準備（CPU）**: [notebooks/06_prepare_calm3_tokens_cpu.ipynb](notebooks/06_prepare_calm3_tokens_cpu.ipynb)
   - `cyberagent/calm3-22b-chat` を取得し `vocab_size <= 65535` を assert 検証。
   - `3.0B` トークン（デフォルト: ClimbMix-Ja 70% / Wikipedia 20% / Magpie 10%）を `uint16`・1GB 分割で Private Dataset（`yakit/ja-300m-v2-calm3-data`、`tokenizer/` 同梱）へアップロード。
2. **学習実行（TPU / GPU 自動判別）**: [notebooks/07_train_ja_300m_v2_universal.ipynb](notebooks/07_train_ja_300m_v2_universal.ipynb)
   - Kaggle TPU / Colab TPU / Colab GPU / Kaggle GPU の 4 パターンを自動判別し、`src/train_tpu.py` または `src/train.py`（`torchrun`）を自動起動。
   - バックグラウンドスレッドで 20 分ごとに軽量進捗 JSON (`progress/step_XXXXXX.json`) を HF Model Repo (`yakit/ja-300m-v2-base`) へ送信し、重い `latest.pt` は **180 分（3 時間）ごと**・`keep_last_checkpoints=1` で保存。終了時 `finally:` で最終 `latest.pt`・`metrics.jsonl`・最終進捗 JSON を上げた直後に **1 回だけ `super_squash_history`** を実行します。
   - 真の Colab 環境（`IS_COLAB=True` かつ `not IS_KAGGLE`）のみ終了/エラー時に 60 秒待機後 `runtime.unassign()` を実行します。
   - **分単位の自動終了タイマー（`MAX_WALL_MINUTES = None`, Colab フォーム編集対応）**:
     - **数値を指定した場合（例: `120` や `180`）**: Colab / Kaggle のどちらでもその分数に達した時点で安全に自主終了し、`latest.pt`・`metrics.jsonl`・最終進捗 JSON を HF へアップロード → `super_squash_history` → 真の Colab 環境なら `runtime.unassign()` で自動切断します。Kaggle で安全上限（GPU: `630` 分 / TPU: `500` 分）を超えた値を指定した場合は、強制タイムアウト防止のため警告ログを出力して安全上限に自動クランプします。
     - **未指定（`None` または空文字）の場合**: Colab は時間制限なし（完了まで実行）、Kaggle は安全上限（GPU: `630` 分 / TPU: `500` 分）を自動適用します。

---

## 9. テストの実行

CPU のみ・ネットワーク不要で数秒以内に完了するスモークテストが含まれています。

```bash
pytest -v
```
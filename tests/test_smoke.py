from __future__ import annotations

import math
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config import apply_overrides, find_latest_checkpoint, load_yaml_config
from src.dataset import MemmapTokenDataset, build_dataloader, load_meta
from src.generate import generate_text, load_model_from_checkpoint
from src.model import MLP, ModelConfig, SmallLM, TransformerBlock
from src.prepare_data import prepare_tokens_from_iterator, select_token_dtype
from src.train import configure_optimizer, load_checkpoint, train


class DummyTokenizer:
    """Offline ASCII tokenizer for fast CPU smoke tests."""

    def __init__(self, vocab_size: int = 128, eos_token_id: int = 0) -> None:
        self.vocab_size = vocab_size
        self.eos_token_id = eos_token_id
        self.name_or_path = "dummy-ascii"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [max(1, min(self.vocab_size - 1, ord(ch))) for ch in text]

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        chars: list[str] = []
        for tid in token_ids:
            if skip_special_tokens and tid == self.eos_token_id:
                continue
            chars.append(chr(tid) if 32 <= tid < 127 else " ")
        return "".join(chars)


@pytest.mark.parametrize("grad_ckpt", [False, True])
def test_model_components_and_forward_backward(grad_ckpt: bool) -> None:
    cfg = ModelConfig(
        vocab_size=128,
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        mlp_hidden_dim=64,
        max_seq_len=16,
        dropout=0.0,
        tie_word_embeddings=True,
    )
    # Verify MLP and TransformerBlock work independently for MoE/Looped extensions.
    standalone_mlp = MLP(cfg)
    standalone_block = TransformerBlock(cfg, mlp=standalone_mlp)
    x_hidden = torch.randn(2, 8, cfg.d_model)
    cos = torch.ones(8, cfg.head_dim)
    sin = torch.zeros(8, cfg.head_dim)
    block_out = standalone_block(x_hidden, cos, sin)
    assert block_out.shape == x_hidden.shape

    model = SmallLM(cfg)
    model.set_gradient_checkpointing(grad_ckpt)
    model.train()

    input_ids = torch.randint(0, cfg.vocab_size, (2, 12))
    targets = torch.randint(0, cfg.vocab_size, (2, 12))

    hidden = model.forward_hidden(input_ids)
    assert hidden.shape == (2, 12, cfg.d_model)

    logits, loss = model(input_ids, targets)
    assert logits.shape == (2, 12, cfg.vocab_size)
    assert loss is not None and torch.isfinite(loss)

    direct_loss = model.compute_loss(logits, targets, hidden_states=hidden)
    assert torch.allclose(loss, direct_loss)

    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum().item() > 0.0 for g in grads if g is not None)


def test_prepare_data_and_memmap_dtypes(tmp_path: Path) -> None:
    texts = [
        "Once upon a time there was a little cat.",
        "The dog ran across the sunny green park.",
        "A tiny bird sang a happy song in the morning.",
    ] * 10

    small_tok = DummyTokenizer(vocab_size=128)
    small_dir = tmp_path / "data_u16"
    meta_u16 = prepare_tokens_from_iterator(
        texts,
        tokenizer=small_tok,
        output_dir=small_dir,
        val_ratio=0.1,
        max_tokens=400,
        seed=42,
        chunk_size=64,
    )
    assert select_token_dtype(128) == "uint16"
    assert meta_u16["dtype"] == "uint16"
    assert meta_u16["train_tokens"] > 0
    assert meta_u16["val_tokens"] > 0
    assert load_meta(small_dir)["vocab_size"] == 128

    ds = MemmapTokenDataset(small_dir / "train.bin", dtype="uint16", seq_len=16)
    x, y = ds[0]
    assert x.dtype == torch.long and y.dtype == torch.long
    assert x.shape == (16,) and y.shape == (16,)
    assert torch.equal(x[1:], y[:-1])

    # Ensure pickling resets memmap handle (Windows spawn DataLoader safety).
    restored_ds = pickle.loads(pickle.dumps(ds))
    assert restored_ds._mmap is None
    rx, ry = restored_ds[0]
    assert torch.equal(x, rx) and torch.equal(y, ry)

    loader = build_dataloader(
        small_dir / "train.bin",
        dtype="uint16",
        seq_len=16,
        batch_size=4,
        shuffle=False,
        drop_last=True,
    )
    bx, by = next(iter(loader))
    assert bx.shape == (4, 16) and by.shape == (4, 16)

    large_tok = DummyTokenizer(vocab_size=70000)
    large_dir = tmp_path / "data_u32"
    meta_u32 = prepare_tokens_from_iterator(
        texts,
        tokenizer=large_tok,
        output_dir=large_dir,
        val_ratio=0.1,
        max_tokens=200,
        seed=42,
        chunk_size=64,
    )
    assert select_token_dtype(70000) == "uint32"
    assert meta_u32["dtype"] == "uint32"
    arr_u32 = np.memmap(large_dir / "train.bin", dtype="uint32", mode="r")
    assert arr_u32.size == meta_u32["train_tokens"]


def test_train_two_steps_save_and_resume(tmp_path: Path) -> None:
    tok = DummyTokenizer(vocab_size=128)
    data_dir = tmp_path / "data"
    texts = [
        "Once upon a time there was a brave little mouse who loved stories. ",
        "Every evening the mouse read a new book under the warm yellow lamp. ",
    ] * 40
    prepare_tokens_from_iterator(
        texts,
        tokenizer=tok,
        output_dir=data_dir,
        val_ratio=0.15,
        max_tokens=1600,
        seed=7,
        chunk_size=128,
    )

    ckpt_dir = tmp_path / "ckpts"
    cfg = {
        "seed": 123,
        "data": {
            "data_dir": str(data_dir),
            "tokenizer_name": "dummy-ascii",
        },
        "model": {
            "vocab_size": None,
            "d_model": 32,
            "n_layers": 2,
            "n_heads": 4,
            "n_kv_heads": 2,
            "mlp_hidden_dim": 64,
            "max_seq_len": 16,
            "rope_theta": 10000.0,
            "norm_eps": 1e-6,
            "dropout": 0.0,
            "tie_word_embeddings": True,
        },
        "train": {
            "device": "cpu",
            "dtype": "fp32",
            "compile": False,
            "grad_checkpointing": True,
            "micro_batch_size": 2,
            "grad_accum_steps": 1,
            "max_steps": 2,
            "learning_rate": 1e-3,
            "min_lr": 1e-4,
            "warmup_steps": 1,
            "weight_decay": 0.01,
            "beta1": 0.9,
            "beta2": 0.95,
            "grad_clip": 1.0,
            "num_workers": 0,
            "log_interval": 1,
            "eval_interval": 2,
            "eval_steps": 2,
            "sample_interval": 2,
            "save_interval": 2,
            "keep_last_checkpoints": 2,
            "checkpoint_dir": str(ckpt_dir),
            "auto_resume": True,
        },
        "sampling": {
            "prompts": ["Once upon"],
            "max_new_tokens": 8,
            "temperature": 0.0,
            "top_k": 10,
            "top_p": 0.95,
        },
    }

    res1 = train(cfg, tokenizer=tok)
    assert res1["start_step"] == 0
    assert res1["final_step"] == 2
    assert math.isfinite(res1["last_loss"])
    assert math.isfinite(res1["val_loss"])

    latest_ckpt = find_latest_checkpoint(ckpt_dir)
    assert latest_ckpt is not None and latest_ckpt.name == "latest.pt"
    assert (ckpt_dir / "step_0000002.pt").is_file()

    # Verify exact weight & step restoration from checkpoint.
    raw_ckpt = torch.load(ckpt_dir / "step_0000002.pt", map_location="cpu", weights_only=False)
    loaded_model, loaded_meta = load_model_from_checkpoint(
        ckpt_dir / "step_0000002.pt",
        device=torch.device("cpu"),
    )
    assert loaded_meta["step"] == 2
    for key, saved_tensor in raw_ckpt["model_state_dict"].items():
        assert torch.equal(loaded_model.state_dict()[key], saved_tensor)

    # Also verify load_checkpoint restores step & optimizer state cleanly.
    rebuilt_model = SmallLM(loaded_model.config)
    rebuilt_opt = configure_optimizer(
        rebuilt_model,
        learning_rate=1e-3,
        weight_decay=0.01,
        beta1=0.9,
        beta2=0.95,
        device_type="cpu",
    )
    dummy_scaler = torch.amp.GradScaler("cpu", enabled=False)
    restored_step, restored_tokens = load_checkpoint(
        ckpt_dir / "step_0000002.pt",
        raw_model=rebuilt_model,
        optimizer=rebuilt_opt,
        scaler=dummy_scaler,
        device=torch.device("cpu"),
    )
    assert restored_step == 2
    assert restored_tokens == res1["tokens_seen"]
    for key, saved_tensor in raw_ckpt["model_state_dict"].items():
        assert torch.equal(rebuilt_model.state_dict()[key], saved_tensor)

    # Resume for 2 more steps (step 2 -> step 4).
    cfg_resume = dict(cfg)
    cfg_resume["train"] = dict(cfg["train"], max_steps=4, save_interval=2)
    res2 = train(cfg_resume, tokenizer=tok)
    assert res2["start_step"] == 2
    assert res2["final_step"] == 4
    assert math.isfinite(res2["last_loss"])
    assert (ckpt_dir / "step_0000004.pt").is_file()

    resumed_model, _ = load_model_from_checkpoint(ckpt_dir, device=torch.device("cpu"))
    assert any(
        not torch.equal(resumed_model.state_dict()[k], raw_ckpt["model_state_dict"][k])
        for k in raw_ckpt["model_state_dict"]
    )

    # Test generation (both greedy and sampled, plus context cropping beyond max_seq_len).
    long_prompt_ids = torch.tensor([[10 + (i % 50) for i in range(24)]], dtype=torch.long)
    greedy_out = resumed_model.generate(long_prompt_ids, max_new_tokens=5, temperature=0.0)
    assert greedy_out.shape == (1, 29)
    sampled_out = resumed_model.generate(
        long_prompt_ids[:, :6],
        max_new_tokens=6,
        temperature=0.8,
        top_k=16,
        top_p=0.9,
    )
    assert sampled_out.shape == (1, 12)

    generated_str = generate_text(
        resumed_model,
        tokenizer=tok,
        prompt="Once upon",
        max_new_tokens=10,
        temperature=0.8,
        top_k=16,
        top_p=0.9,
        device=torch.device("cpu"),
    )
    assert isinstance(generated_str, str) and len(generated_str) >= len("Once upon")


def test_yaml_configs_and_param_counts() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    local_cfg = load_yaml_config(repo_root / "configs/local_3060_12gb.yaml")
    colab_cfg = load_yaml_config(repo_root / "configs/colab_a100_40gb.yaml")

    with torch.device("meta"):
        local_model = SmallLM(ModelConfig.from_dict(local_cfg["model"]))
        colab_model_cfg = dict(colab_cfg["model"])
        if colab_model_cfg.get("vocab_size") is None:
            colab_model_cfg["vocab_size"] = 50257
        colab_model = SmallLM(ModelConfig.from_dict(colab_model_cfg))

    local_params = local_model.num_parameters()
    colab_params = colab_model.num_parameters()
    assert 18_000_000 <= local_params <= 22_000_000
    assert 95_000_000 <= colab_params <= 110_000_000

    overridden = apply_overrides(
        local_cfg,
        ["train.max_steps=50", "train.learning_rate=1e-4", "train.compile=true"],
    )
    assert local_cfg["train"]["max_steps"] == 2000
    assert overridden["train"]["max_steps"] == 50
    assert overridden["train"]["learning_rate"] == pytest.approx(1e-4)
    assert overridden["train"]["compile"] is True

    with pytest.raises(KeyError):
        apply_overrides(local_cfg, ["train.nonexistent_key=1"])

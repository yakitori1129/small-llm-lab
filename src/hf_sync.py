from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np

try:
    from huggingface_hub import HfApi, hf_hub_download
except ImportError:  # pragma: no cover - optional runtime guard
    HfApi = None  # type: ignore[assignment]
    hf_hub_download = None  # type: ignore[assignment]


def get_hf_token(token: str | None = None) -> str | None:
    """Resolve HF_TOKEN from explicit argument or environment without exposing its value."""
    if token is not None:
        cleaned = str(token).strip()
        return cleaned or None
    env_token = os.environ.get("HF_TOKEN", "").strip()
    return env_token or None


def is_hf_sync_enabled(repo_id: str | None, token: str | None = None) -> bool:
    """Return True when both a target HF repo_id and HF_TOKEN are configured."""
    if repo_id is None or not str(repo_id).strip():
        return False
    return get_hf_token(token) is not None


def download_latest_checkpoint_from_hf(
    repo_id: str,
    checkpoint_dir: str | Path,
    filename: str = "latest.pt",
    token: str | None = None,
) -> Path | None:
    """Attempt to download a checkpoint from HF Hub into checkpoint_dir.

    Failures never raise so training can fall back cleanly to fresh init or init_from.
    """
    resolved_token = get_hf_token(token)
    if not is_hf_sync_enabled(repo_id, resolved_token) or hf_hub_download is None:
        return None

    repo = str(repo_id).strip()
    ckpt_dir = Path(checkpoint_dir)
    tmp_path = ckpt_dir / f"{filename}.hf.tmp"
    dst_path = ckpt_dir / filename

    try:
        cached_path = hf_hub_download(
            repo_id=repo,
            filename=filename,
            repo_type="model",
            token=resolved_token,
        )
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cached_path, tmp_path)
        os.replace(tmp_path, dst_path)
        print(f"[hf_sync] Downloaded {filename} from {repo} -> {dst_path}", flush=True)
        return dst_path
    except Exception as exc:
        print(
            f"[hf_sync] Warning: failed to download {filename} from {repo} "
            f"({type(exc).__name__}: {exc}); continuing.",
            flush=True,
        )
        return None
    finally:
        tmp_path.unlink(missing_ok=True)


def upload_checkpoint_to_hf(
    repo_id: str,
    local_path: str | Path,
    path_in_repo: str = "latest.pt",
    token: str | None = None,
    private: bool = True,
    commit_message: str | None = None,
) -> bool:
    """Upload a local checkpoint file to a private HF Hub model repository.

    Failures log a warning and return False without interrupting training.
    """
    resolved_token = get_hf_token(token)
    if not is_hf_sync_enabled(repo_id, resolved_token) or HfApi is None:
        return False

    repo = str(repo_id).strip()
    src_path = Path(local_path)
    if not src_path.is_file():
        print(
            f"[hf_sync] Warning: local checkpoint not found for upload: {src_path}",
            flush=True,
        )
        return False

    try:
        api: Any = HfApi(token=resolved_token)
        api.create_repo(
            repo_id=repo,
            repo_type="model",
            private=private,
            exist_ok=True,
        )
        api.upload_file(
            path_or_fileobj=str(src_path),
            path_in_repo=path_in_repo,
            repo_id=repo,
            repo_type="model",
            commit_message=commit_message or f"Update {path_in_repo}",
        )
        print(
            f"[hf_sync] Uploaded {src_path} -> hf://{repo}/{path_in_repo}",
            flush=True,
        )
        return True
    except Exception as exc:
        print(
            f"[hf_sync] Warning: failed to upload {src_path} to {repo} "
            f"({type(exc).__name__}: {exc}); continuing training.",
            flush=True,
        )
        return False


def upload_progress_json_to_hf(
    repo_id: str,
    progress_data: dict[str, Any],
    *,
    step: int | None = None,
    path_in_repo: str | None = None,
    token: str | None = None,
    private: bool = True,
    commit_message: str | None = None,
) -> bool:
    """Upload a lightweight JSON progress snapshot (e.g. progress/step_XXXXXX.json) to HF Hub."""
    resolved_token = get_hf_token(token)
    if not is_hf_sync_enabled(repo_id, resolved_token) or HfApi is None:
        return False

    repo = str(repo_id).strip()
    if path_in_repo is None:
        resolved_step = int(step if step is not None else progress_data.get("step", 0))
        target_path = f"progress/step_{resolved_step:06d}.json"
    else:
        target_path = str(path_in_repo)

    tmp_path = Path("/tmp") / f".hf_progress_{os.getpid()}_{id(progress_data)}.json"
    try:
        tmp_path.write_text(
            json.dumps(progress_data, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        api: Any = HfApi(token=resolved_token)
        api.create_repo(
            repo_id=repo,
            repo_type="model",
            private=private,
            exist_ok=True,
        )
        api.upload_file(
            path_or_fileobj=str(tmp_path),
            path_in_repo=target_path,
            repo_id=repo,
            repo_type="model",
            commit_message=commit_message or f"Progress {target_path}",
        )
        print(f"[hf_sync] Uploaded progress snapshot -> hf://{repo}/{target_path}", flush=True)
        return True
    except Exception as exc:
        print(
            f"[hf_sync] Warning: failed to upload progress JSON to {repo} "
            f"({type(exc).__name__}: {exc}); continuing.",
            flush=True,
        )
        return False
    finally:
        tmp_path.unlink(missing_ok=True)


def squash_hf_repo_history(
    repo_id: str,
    *,
    token: str | None = None,
    repo_type: str = "model",
    commit_message: str = "Squash repository history at session end",
) -> bool:
    """Compact HF Hub git history once at session end via super_squash_history."""
    resolved_token = get_hf_token(token)
    if not is_hf_sync_enabled(repo_id, resolved_token) or HfApi is None:
        return False

    repo = str(repo_id).strip()
    try:
        api: Any = HfApi(token=resolved_token)
        api.super_squash_history(
            repo_id=repo,
            repo_type=repo_type,
            commit_message=commit_message,
        )
        print(f"[hf_sync] Squashed commit history for hf://{repo}", flush=True)
        return True
    except Exception as exc:
        print(
            f"[hf_sync] Warning: super_squash_history failed for {repo} "
            f"({type(exc).__name__}: {exc}); continuing.",
            flush=True,
        )
        return False


def upload_token_dataset_to_hf(
    data_dir: str | Path,
    repo_id: str,
    token: str | None = None,
    private: bool = True,
    split_chunk_bytes: int = 1000 * 1024 * 1024,
    tokenizer_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Upload train.bin (splitting into 1GB parts if needed), val.bin, and meta.json to HF Dataset."""
    resolved_token = get_hf_token(token)
    if not is_hf_sync_enabled(repo_id, resolved_token):
        raise RuntimeError(
            "HF_TOKEN must be set to upload tokenized data to Hugging Face Dataset Hub."
        )
    if HfApi is None:
        raise RuntimeError("huggingface_hub is not installed.")

    repo = str(repo_id).strip()
    src_dir = Path(data_dir)
    meta_path = src_dir / "meta.json"
    train_bin = src_dir / "train.bin"
    val_bin = src_dir / "val.bin"
    if not meta_path.is_file() or not train_bin.is_file():
        raise FileNotFoundError(
            f"Both meta.json and train.bin must exist in {src_dir} before HF upload."
        )

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    api: Any = HfApi(token=resolved_token)
    api.create_repo(
        repo_id=repo,
        repo_type="dataset",
        private=private,
        exist_ok=True,
    )

    uploaded_files: list[str] = []
    train_size = train_bin.stat().st_size

    if split_chunk_bytes > 0 and train_size > split_chunk_bytes:
        part_names: list[str] = []
        io_buf = 8 * 1024 * 1024
        with train_bin.open("rb") as src_f:
            part_idx = 0
            while True:
                part_name = f"train.bin.part.{part_idx:03d}"
                part_path = src_dir / f".{part_name}.upload.tmp"
                written = 0
                try:
                    with part_path.open("wb") as out_f:
                        while written < split_chunk_bytes:
                            chunk = src_f.read(min(io_buf, split_chunk_bytes - written))
                            if not chunk:
                                break
                            out_f.write(chunk)
                            written += len(chunk)
                    if written == 0:
                        break
                    print(
                        f"[hf_dataset] Uploading {part_name} ({written / (1024**2):.1f} MiB) -> {repo}...",
                        flush=True,
                    )
                    api.upload_file(
                        path_or_fileobj=str(part_path),
                        path_in_repo=part_name,
                        repo_id=repo,
                        repo_type="dataset",
                        commit_message=f"Upload {part_name}",
                    )
                    part_names.append(part_name)
                    uploaded_files.append(part_name)
                    part_idx += 1
                finally:
                    part_path.unlink(missing_ok=True)
        meta["train_parts"] = part_names
    else:
        print(
            f"[hf_dataset] Uploading train.bin ({train_size / (1024**2):.1f} MiB) -> {repo}...",
            flush=True,
        )
        api.upload_file(
            path_or_fileobj=str(train_bin),
            path_in_repo="train.bin",
            repo_id=repo,
            repo_type="dataset",
            commit_message="Upload train.bin",
        )
        uploaded_files.append("train.bin")
        meta.pop("train_parts", None)

    if val_bin.is_file():
        print(f"[hf_dataset] Uploading val.bin -> {repo}...", flush=True)
        api.upload_file(
            path_or_fileobj=str(val_bin),
            path_in_repo="val.bin",
            repo_id=repo,
            repo_type="dataset",
            commit_message="Upload val.bin",
        )
        uploaded_files.append("val.bin")

    tmp_meta = src_dir / ".meta.hf.json.tmp"
    try:
        tmp_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        api.upload_file(
            path_or_fileobj=str(tmp_meta),
            path_in_repo="meta.json",
            repo_id=repo,
            repo_type="dataset",
            commit_message="Upload meta.json",
        )
        uploaded_files.append("meta.json")
    finally:
        tmp_meta.unlink(missing_ok=True)

    if tokenizer_dir is not None:
        tok_path = Path(tokenizer_dir)
        if tok_path.is_dir():
            for item in sorted(tok_path.iterdir()):
                if item.is_file():
                    rel_name = f"tokenizer/{item.name}"
                    api.upload_file(
                        path_or_fileobj=str(item),
                        path_in_repo=rel_name,
                        repo_id=repo,
                        repo_type="dataset",
                        commit_message=f"Upload {rel_name}",
                    )
                    uploaded_files.append(rel_name)

    print(
        f"[hf_dataset] Uploaded {len(uploaded_files)} file(s) to hf://datasets/{repo}",
        flush=True,
    )
    return {"repo_id": repo, "uploaded_files": uploaded_files, "meta": meta}


def download_token_dataset_from_hf(
    repo_id: str,
    local_data_dir: str | Path,
    token: str | None = None,
) -> dict[str, Any]:
    """Download train.bin (reassembling train_parts if split), val.bin, and meta.json from HF Dataset."""
    if hf_hub_download is None:
        raise RuntimeError("huggingface_hub is not installed.")
    repo = str(repo_id).strip()
    if not repo:
        raise ValueError("repo_id must be non-empty.")

    resolved_token = get_hf_token(token)
    out_dir = Path(local_data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cached_meta = hf_hub_download(
        repo_id=repo,
        filename="meta.json",
        repo_type="dataset",
        token=resolved_token,
    )
    meta_dst = out_dir / "meta.json"
    shutil.copy2(cached_meta, meta_dst)
    meta = json.loads(meta_dst.read_text(encoding="utf-8"))

    itemsize = np.dtype(meta.get("dtype", "uint16")).itemsize
    expected_train_bytes = int(meta["train_tokens"]) * itemsize
    expected_val_bytes = int(meta.get("val_tokens", 0)) * itemsize

    train_dst = out_dir / "train.bin"
    if train_dst.is_file() and train_dst.stat().st_size == expected_train_bytes:
        print(
            f"[hf_dataset] Local train.bin already matches expected {expected_train_bytes:,} bytes.",
            flush=True,
        )
    else:
        tmp_train = out_dir / ".train.bin.download.tmp"
        train_parts = meta.get("train_parts")
        try:
            if isinstance(train_parts, list) and len(train_parts) > 0:
                print(
                    f"[hf_dataset] Downloading and reassembling {len(train_parts)} part(s) from {repo}...",
                    flush=True,
                )
                with tmp_train.open("wb") as out_f:
                    for part_name in train_parts:
                        cached_part = hf_hub_download(
                            repo_id=repo,
                            filename=str(part_name),
                            repo_type="dataset",
                            token=resolved_token,
                        )
                        with Path(cached_part).open("rb") as part_f:
                            shutil.copyfileobj(part_f, out_f, length=8 * 1024 * 1024)
                    out_f.flush()
                    os.fsync(out_f.fileno())
            else:
                print(f"[hf_dataset] Downloading train.bin from {repo}...", flush=True)
                cached_train = hf_hub_download(
                    repo_id=repo,
                    filename="train.bin",
                    repo_type="dataset",
                    token=resolved_token,
                )
                shutil.copy2(cached_train, tmp_train)

            actual_train_bytes = tmp_train.stat().st_size
            if actual_train_bytes != expected_train_bytes:
                raise RuntimeError(
                    f"Downloaded train.bin size mismatch for {repo}: "
                    f"expected {expected_train_bytes:,} bytes, got {actual_train_bytes:,} bytes."
                )
            os.replace(tmp_train, train_dst)
            print(
                f"[hf_dataset] Verified train.bin: {actual_train_bytes:,} bytes -> {train_dst}",
                flush=True,
            )
        finally:
            tmp_train.unlink(missing_ok=True)

    val_dst = out_dir / "val.bin"
    if expected_val_bytes > 0 and not (
        val_dst.is_file() and val_dst.stat().st_size == expected_val_bytes
    ):
        tmp_val = out_dir / ".val.bin.download.tmp"
        try:
            cached_val = hf_hub_download(
                repo_id=repo,
                filename="val.bin",
                repo_type="dataset",
                token=resolved_token,
            )
            shutil.copy2(cached_val, tmp_val)
            actual_val_bytes = tmp_val.stat().st_size
            if actual_val_bytes != expected_val_bytes:
                raise RuntimeError(
                    f"Downloaded val.bin size mismatch for {repo}: "
                    f"expected {expected_val_bytes:,} bytes, got {actual_val_bytes:,} bytes."
                )
            os.replace(tmp_val, val_dst)
            print(
                f"[hf_dataset] Verified val.bin: {actual_val_bytes:,} bytes -> {val_dst}",
                flush=True,
            )
        finally:
            tmp_val.unlink(missing_ok=True)

    tok_dir = out_dir / "tokenizer"
    for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        try:
            cached_tok_file = hf_hub_download(
                repo_id=repo,
                filename=f"tokenizer/{fname}",
                repo_type="dataset",
                token=resolved_token,
            )
            tok_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cached_tok_file, tok_dir / fname)
        except Exception:
            pass

    return meta

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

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

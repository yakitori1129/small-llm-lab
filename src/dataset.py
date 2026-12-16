from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler


def load_meta(data_dir: str | Path) -> dict[str, Any]:
    """Load dataset metadata JSON from data_dir/meta.json."""
    meta_path = Path(data_dir) / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(
            f"meta.json not found in {data_dir}. Run src/prepare_data.py first."
        )
    with meta_path.open("r", encoding="utf-8") as f:
        return json.load(f)


class MemmapTokenDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Low-RAM token sequence dataset backed by numpy.memmap."""

    def __init__(
        self,
        bin_path: str | Path,
        dtype: str | np.dtype,
        seq_len: int,
        stride: int | None = None,
    ) -> None:
        self.bin_path = Path(bin_path)
        if not self.bin_path.is_file():
            raise FileNotFoundError(f"Token binary file not found: {self.bin_path}")
        if seq_len <= 0:
            raise ValueError(f"seq_len must be positive, got {seq_len}")

        self.np_dtype = np.dtype(dtype)
        self.seq_len = int(seq_len)
        self.stride = int(stride) if stride is not None else self.seq_len
        if self.stride <= 0:
            raise ValueError(f"stride must be positive, got {self.stride}")

        file_size = self.bin_path.stat().st_size
        self.num_tokens = file_size // self.np_dtype.itemsize
        if self.num_tokens < self.seq_len + 1:
            raise ValueError(
                f"Binary file {self.bin_path} has {self.num_tokens} tokens, "
                f"which is smaller than seq_len + 1 ({self.seq_len + 1})."
            )

        self.num_samples = (self.num_tokens - (self.seq_len + 1)) // self.stride + 1
        self._mmap: np.memmap | None = None

    def _get_mmap(self) -> np.memmap:
        if self._mmap is None:
            self._mmap = np.memmap(self.bin_path, dtype=self.np_dtype, mode="r")
        return self._mmap

    def __getstate__(self) -> dict[str, Any]:
        # Keep pickling safe across Windows spawn DataLoader workers.
        state = self.__dict__.copy()
        state["_mmap"] = None
        return state

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if idx < 0:
            idx += self.num_samples
        if idx < 0 or idx >= self.num_samples:
            raise IndexError(f"Index {idx} out of range for dataset of size {self.num_samples}")

        mmap = self._get_mmap()
        start = idx * self.stride
        chunk = np.asarray(mmap[start : start + self.seq_len + 1], dtype=np.int64)
        x = torch.from_numpy(chunk[:-1])
        y = torch.from_numpy(chunk[1:])
        return x, y


def build_dataloader(
    bin_path: str | Path,
    dtype: str | np.dtype,
    seq_len: int,
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: bool = False,
    drop_last: bool = True,
    stride: int | None = None,
    distributed: bool = False,
    rank: int = 0,
    world_size: int = 1,
    seed: int = 42,
) -> DataLoader[tuple[torch.Tensor, torch.Tensor]]:
    """Build a DataLoader over a memmap token file (supports optional DDP sampler)."""
    dataset = MemmapTokenDataset(
        bin_path=bin_path,
        dtype=dtype,
        seq_len=seq_len,
        stride=stride,
    )
    if distributed and world_size > 1:
        effective_drop_last = drop_last and (len(dataset) >= batch_size * world_size)
        sampler: DistributedSampler[tuple[torch.Tensor, torch.Tensor]] | None = (
            DistributedSampler(
                dataset,
                num_replicas=world_size,
                rank=rank,
                shuffle=shuffle,
                seed=seed,
                drop_last=effective_drop_last,
            )
        )
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=effective_drop_last,
        )

    effective_drop_last = drop_last and (len(dataset) >= batch_size)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=effective_drop_last,
    )

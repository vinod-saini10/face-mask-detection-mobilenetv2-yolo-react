"""Inference device selection. PyTorch is optional at import time."""

from __future__ import annotations


def select_device(preference: str = "auto") -> str:
    """Return 'cuda' or 'cpu'. 'auto' prefers CUDA when PyTorch sees it."""
    if preference in {"cpu", "cuda"}:
        return preference
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"

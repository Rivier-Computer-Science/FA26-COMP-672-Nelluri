"""Shared helpers: config loading, seeding, data loading, hashing, run provenance."""
from __future__ import annotations

import hashlib
import json
import platform
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "configs" / "experiment.yaml"


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    try:
        cfg["_config_path"] = str(path.resolve().relative_to(REPO_ROOT)).replace("\\", "/")
    except ValueError:
        cfg["_config_path"] = path.name
    return cfg


def resolve(path: str | Path) -> Path:
    """Resolve a config path relative to the repository root."""
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_corpus(cfg: dict) -> pd.DataFrame:
    """Frozen resume corpus: columns resume_id, text (+ optional category)."""
    df = pd.read_csv(resolve(cfg["paths"]["resumes"]), dtype={"resume_id": str})
    df["text"] = df["text"].fillna("")
    return df


def load_jds(cfg: dict) -> pd.DataFrame:
    """Job descriptions (queries): columns jd_id, title, text."""
    df = pd.read_csv(resolve(cfg["paths"]["jds"]), dtype={"jd_id": str})
    df["text"] = df["text"].fillna("")
    return df


def load_splits(cfg: dict) -> dict[str, list[str]]:
    path = resolve(cfg["paths"]["splits"])
    if not path.exists():
        sys.exit(f"Missing {path}. Run: python -m src.splits")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_qrels(cfg: dict) -> pd.DataFrame | None:
    """Final adjudicated relevance labels: jd_id, resume_id, grade (0/1/2). None if not created yet."""
    path = resolve(cfg["paths"]["qrels"])
    if not path.exists():
        return None
    return pd.read_csv(path, dtype={"jd_id": str, "resume_id": str})


def qrels_by_query(qrels: pd.DataFrame) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for row in qrels.itertuples(index=False):
        out.setdefault(row.jd_id, {})[row.resume_id] = int(row.grade)
    return out


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def git_is_dirty() -> bool:
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO_ROOT, text=True
        )
        return bool(out.strip())
    except Exception:
        return False


def environment_info() -> dict:
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "git_commit": git_commit(),
    }
    for mod in ("numpy", "pandas", "sklearn", "sentence_transformers", "torch", "transformers"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            pass
    return info

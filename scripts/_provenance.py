# ============================================================================
# AUTO-GENERATED — do not edit directly.
# Source of truth: src/speculators/provenance.py
# Regenerate with: make style   (or: python scripts/sync_provenance.py)
# ============================================================================
"""Shared provenance helpers for reproducibility artifacts.

Used by training, evaluation, and vLLM-launch scripts to record
command lines, git state, and package versions.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import subprocess
import tempfile
from pathlib import Path

TRACKED_PACKAGES = (
    "speculators",
    "vllm",
    "transformers",
    "torch",
    "compressed-tensors",
)


def atomic_write(path: Path, content: str) -> None:
    """Write *content* to *path* atomically via tempfile + rename."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}_", suffix=".tmp")
    tmp_path = Path(tmp)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(content)
        tmp_path.replace(path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def pkg_version(name: str) -> str:
    """Return the installed version of *name*, or ``'not installed'``."""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def find_repo_root(start: Path) -> Path | None:
    """Walk up from *start* to the nearest directory containing ``.git``."""
    try:
        d = start.resolve()
        if d.is_file():
            d = d.parent
        while d != d.parent:
            if (d / ".git").exists():
                return d
            d = d.parent
    except OSError:
        pass
    return None


def find_package_repo(package_name: str) -> Path | None:
    """Find the git repo root for an installed editable package."""
    try:
        spec = importlib.util.find_spec(package_name)
        if spec and spec.origin:
            return find_repo_root(Path(spec.origin))
    except (ModuleNotFoundError, ValueError):
        pass
    return None


def git_sha(repo_root: Path | None) -> str:
    """Return the HEAD SHA of *repo_root*, or ``'unknown'`` on failure."""
    if repo_root is None:
        return "unknown"
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],  # noqa: S607
            capture_output=True,
            text=True,
            cwd=repo_root,
            timeout=5,
            check=False,
        )
        return result.stdout.strip() or "unknown"
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"


def git_diff(repo_root: Path | None, *, timeout: int = 30) -> str | None:
    """Return ``git diff HEAD`` for *repo_root*.

    ``""`` is a clean tree, or no repo when *repo_root* is ``None``.
    ``None`` means git failed; callers must not treat that as clean.
    """
    if repo_root is None:
        return ""
    try:
        result = subprocess.run(
            ["git", "diff", "HEAD"],  # noqa: S607
            capture_output=True,
            text=True,
            cwd=repo_root,
            timeout=timeout,
            check=False,
        )
        if result.returncode != 0:
            return None
        return result.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return None


def run_git(args: list[str], cwd: str | Path, *, timeout: int = 5) -> str:
    """Run a git command and return stdout, or empty string on failure."""
    try:
        result = subprocess.run(  # noqa: S603
            args,
            capture_output=True,
            text=True,
            cwd=str(cwd),
            timeout=timeout,
            check=False,
        )
        return result.stdout.strip() if result.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


def package_versions(packages: tuple[str, ...] = TRACKED_PACKAGES) -> list[str]:
    """Return ``['# pkg: version', ...]`` header lines for *packages*."""
    return [f"# {p}: {pkg_version(p)}" for p in packages]


def sha256_file(path: str | Path) -> str:
    """Hex SHA-256 digest of a file, streamed in 1 MiB chunks."""
    import hashlib  # noqa: PLC0415

    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def save_checkpoint_provenance(
    out_dir: Path, checkpoint: str, prefix: str
) -> list[Path]:
    """Record where a checkpoint came from next to the run that consumes it.

    Writes ``{prefix}_checkpoint_sha256.txt`` (``sha256  file`` per safetensors
    shard, matching ``launch_vllm.py``) and, when the checkpoint carries one,
    copies its ``train_command.txt`` to ``{prefix}_train_command.txt``.
    Returns the written paths.
    """
    import shutil  # noqa: PLC0415

    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"{prefix}_checkpoint_sha256.txt"
    written = [dest]
    model_path = Path(checkpoint).expanduser()
    if not model_path.is_dir():
        atomic_write(dest, f"# model: {checkpoint} (not a local path)\n")
        return written
    shards = sorted(p for p in model_path.iterdir() if p.suffix == ".safetensors")
    header = f"# checkpoint: {model_path.resolve()}\n"
    if not shards:
        atomic_write(dest, header + "# no .safetensors files\n")
    else:
        lines = [f"{sha256_file(p)}  {p.name}" for p in shards]
        atomic_write(dest, header + "\n".join(lines) + "\n")
    train_command = model_path / "train_command.txt"
    if train_command.is_file():
        copied = out_dir / f"{prefix}_train_command.txt"
        shutil.copy2(train_command, copied)
        written.append(copied)
    return written

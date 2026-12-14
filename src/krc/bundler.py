"""Lightweight multi-file Python & Jupyter bundler for Kaggle GPU remote compute."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import fnmatch
import io
import json
from pathlib import Path
import tarfile
from typing import Any

from krc.config import ConfigError, ProjectConfig, load_ignore_patterns


# Kaggle rejects a kernel whose source is >= 1 MiB ("The kernel source must be less than 1 megabytes").
# The project archive is embedded in the script as base64 (+33 %), plus ~5 KB of runner code, so the
# compressed archive must stay under ~780 KB. 750 KB keeps a safety margin.
KAGGLE_MAX_SOURCE_BYTES = 1024 * 1024
MAX_BUNDLE_BYTES = 750 * 1000  # compressed archive
LARGE_FILE_WARN_BYTES = 200 * 1000  # warn above 200 KB per file

DATASET_HINT = (
    "Kaggle limits a kernel's source to 1 MB, so only code and small files can travel with it. "
    "Put larger data in a private Kaggle Dataset and list it under `datasets` in `krc.json` "
    "(it is mounted under `/kaggle/input/datasets/<owner>/<dataset-name>/`), or download it inside your script."
)


class BundleError(RuntimeError):
    """Error raised while preparing the project bundle."""


@dataclass
class BundleResult:
    """Generated staging directory ready to be pushed to Kaggle."""

    staging_dir: Path
    metadata_path: Path
    code_file_path: Path
    kernel_type: str  # "script" or "notebook"
    included_files: list[str]
    archive_size_bytes: int
    warnings: list[str]
    metadata: dict[str, Any]


def _matches_any_pattern(rel_posix: str, parts: tuple[str, ...], patterns: list[str]) -> bool:
    """Check whether a relative path matches any ignore pattern."""
    filename = parts[-1]
    for raw_pat in patterns:
        pat = raw_pat.strip().replace("\\", "/")
        if not pat:
            continue
        clean = pat.strip("/")
        if fnmatch.fnmatch(filename, clean) or fnmatch.fnmatch(rel_posix, clean):
            return True
        if any(fnmatch.fnmatch(part, clean) for part in parts):
            return True
        if rel_posix.startswith(clean + "/"):
            return True
    return False


def collect_project_files(
    project_dir: Path,
    config: ProjectConfig,
) -> tuple[list[tuple[Path, str]], list[str]]:
    """Collect `(absolute_path, relative_arcname)` pairs for the project."""
    root = project_dir.resolve()
    entrypoint_path = (root / config.entrypoint).resolve()
    if not entrypoint_path.exists() or not entrypoint_path.is_file():
        raise BundleError(
            f"Entrypoint file `{config.entrypoint}` was not found in {root}."
        )

    patterns = load_ignore_patterns(root, config)
    included: list[tuple[Path, str]] = []
    warnings: list[str] = []

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        resolved = path.resolve()
        rel = path.relative_to(root)
        rel_posix = rel.as_posix()

        if resolved != entrypoint_path:
            if _matches_any_pattern(rel_posix, rel.parts, patterns):
                continue

        size = path.stat().st_size
        if size >= LARGE_FILE_WARN_BYTES:
            mb = size / (1024 * 1024)
            warnings.append(
                f"Large file included in code bundle ({mb:.1f} MB): {rel_posix}."
            )
        included.append((path, rel_posix))

    return included, warnings


def build_tar_gz_base64(file_entries: list[tuple[Path, str]]) -> tuple[str, int]:
    """Create an in-memory deterministic `.tar.gz` archive and return `(base64_str, byte_size)`."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=9) as tar:
        for file_path, arcname in file_entries:
            info = tar.gettarinfo(str(file_path), arcname=arcname)
            info.uid = 0
            info.gid = 0
            info.uname = "krun"
            info.gname = "krun"
            with file_path.open("rb") as fobj:
                tar.addfile(info, fobj)

    raw_bytes = buf.getvalue()
    if len(raw_bytes) > MAX_BUNDLE_BYTES:
        kb = len(raw_bytes) / 1000
        raise BundleError(
            f"Code archive is too large ({kb:.0f} KB compressed > {MAX_BUNDLE_BYTES // 1000} KB). "
            f"{DATASET_HINT} You can also exclude files with `.krcignore`."
        )
    b64 = base64.b64encode(raw_bytes).decode("ascii")
    return b64, len(raw_bytes)


def _generate_python_runner(
    archive_b64: str,
    entrypoint: str,
    args: list[str],
    install_requirements: bool,
    requirements_file: str,
    enable_internet: bool,
    datasets: list[str] | None = None,
) -> str:
    """Generate the self-extracting `_krc_runner.py` executed on Kaggle's remote GPU worker."""
    config_payload = repr(
        {
            "entrypoint": entrypoint,
            "args": args,
            "install_requirements": install_requirements,
            "requirements_file": requirements_file,
            "enable_internet": enable_internet,
            "datasets": list(datasets or []),
        }
    )

    return f'''#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Auto-generated by kaggle-run (krun) — Do not edit manually."""

import base64
import inspect
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

KRC_META = {config_payload}
KRC_ARCHIVE_B64 = "{archive_b64}"


def _log(msg: str) -> None:
    print(f"[krun] {{msg}}", flush=True)


def _resolve_data_dir() -> str:
    """Return where Kaggle mounted the first configured dataset ('' if none)."""
    refs = KRC_META.get("datasets") or []
    if not refs:
        return ""
    root = Path("/kaggle/input")
    for ref in refs:
        owner, _, name = str(ref).partition("/")
        name = name or owner
        for cand in (root / "datasets" / owner / name, root / name):
            if cand.is_dir():
                return str(cand)
    found = sorted(p.as_posix() for p in root.glob("*/*")) if root.exists() else []
    _log(f"Warning: dataset(s) {{refs}} not found under /kaggle/input (found: {{found[:10]}}).")
    return ""


def _print_gpu_diagnostics() -> None:
    _log("=== Kaggle Hardware Diagnostics ===")
    smi = shutil.which("nvidia-smi")
    if smi:
        res = subprocess.run(
            [smi, "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0 and res.stdout.strip():
            for line in res.stdout.strip().splitlines():
                _log(f"Detected GPU : {{line}}")
        else:
            _log("nvidia-smi found, but no active GPU was detected.")
    else:
        _log("CPU mode (no GPU attached to this Kaggle session).")


def _snapshot_files(root: Path) -> dict[str, tuple[int, int]]:
    snap: dict[str, tuple[int, int]] = {{}}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = [d for d in dirnames if not (Path(dirpath) / d).is_symlink()]
        for fname in filenames:
            p = Path(dirpath) / fname
            if p.is_symlink():
                continue
            rel = p.relative_to(root).as_posix()
            st = p.stat()
            snap[rel] = (st.st_mtime_ns, st.st_size)
    return snap


def _sync_new_outputs(workspace_dir: Path, output_root: Path, before: dict[str, tuple[int, int]]) -> int:
    copied = 0
    ignored_dirs = {{"__pycache__", ".pytest_cache", ".mypy_cache", ".git", ".krc"}}
    for dirpath, dirnames, filenames in os.walk(workspace_dir, followlinks=False):
        dirnames[:] = [
            d for d in dirnames
            if d not in ignored_dirs and not (Path(dirpath) / d).is_symlink()
        ]
        for fname in filenames:
            p = Path(dirpath) / fname
            if p.is_symlink() or p.suffix in {{".pyc", ".pyo"}}:
                continue
            rel = p.relative_to(workspace_dir)
            rel_posix = rel.as_posix()
            st = p.stat()
            prev = before.get(rel_posix)
            if prev is None or prev != (st.st_mtime_ns, st.st_size):
                dest = output_root / rel
                if dest.resolve() == p.resolve():
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dest)
                copied += 1
    return copied


def main() -> int:
    start_time = time.time()
    _print_gpu_diagnostics()

    kaggle_working = Path(os.environ.get("KRC_OUTPUT_DIR") or "/kaggle/working")
    if not kaggle_working.exists():
        kaggle_working = Path.cwd() / "krc_outputs"
        kaggle_working.mkdir(parents=True, exist_ok=True)

    workspace_dir = Path(tempfile.mkdtemp(prefix="krc_workspace_"))
    _log(f"Extracting project into {{workspace_dir}}...")
    raw_tar = base64.b64decode(KRC_ARCHIVE_B64.encode("ascii"))
    with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:gz") as tar:
        if "filter" in inspect.signature(tar.extractall).parameters:
            tar.extractall(workspace_dir, filter="data")
        else:
            tar.extractall(workspace_dir)

    req_path = workspace_dir / KRC_META["requirements_file"]
    if KRC_META["install_requirements"] and req_path.exists():
        if KRC_META["enable_internet"]:
            _log(f"Installing dependencies from {{KRC_META['requirements_file']}}...")
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", "--quiet", "-r", str(req_path)]
            )
        else:
            _log(
                "Warning: requirements.txt found but `enable_internet=False` — skipping pip install."
            )

    before_snapshot = _snapshot_files(workspace_dir)
    env = os.environ.copy()
    existing_py_path = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{{workspace_dir}}{{os.pathsep}}{{existing_py_path}}" if existing_py_path else str(workspace_dir)
    )
    env["KRC_PROJECT_DIR"] = str(workspace_dir)
    env["KRC_OUTPUT_DIR"] = str(kaggle_working)
    data_dir = _resolve_data_dir()
    if data_dir:
        env["KRC_DATA_DIR"] = data_dir
        _log(f"KRC_DATA_DIR={{data_dir}}")
    env["PYTHONUNBUFFERED"] = "1"

    cmd = [sys.executable, "-u", KRC_META["entrypoint"], *KRC_META["args"]]
    _log(f"Running command: {{' '.join(cmd)}}")
    exit_code = 0
    try:
        proc = subprocess.run(cmd, cwd=str(workspace_dir), env=env)
        exit_code = proc.returncode
    finally:
        synced = _sync_new_outputs(workspace_dir, kaggle_working, before_snapshot)
        elapsed = time.time() - start_time
        _log(
            f"Finished in {{elapsed:.1f}}s (exit_code={{exit_code}}, {{synced}} output file(s) saved to {{kaggle_working}})."
        )
        _log(f"Finished at {{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}}")
        shutil.rmtree(workspace_dir, ignore_errors=True)

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
'''


def _generate_notebook_with_bootstrap(
    notebook_path: Path,
    archive_b64: str,
    has_companion_files: bool,
    install_requirements: bool,
    requirements_file: str,
    enable_internet: bool,
    datasets: list[str] | None = None,
) -> str:
    """Inject a multi-file bootstrap cell into a `.ipynb` notebook when needed."""
    try:
        nb_data = json.loads(notebook_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BundleError(f"Invalid Jupyter notebook ({notebook_path}): {exc}") from exc

    if not isinstance(nb_data, dict) or "cells" not in nb_data:
        raise BundleError(f"Unrecognized `.ipynb` structure in {notebook_path}.")

    if not has_companion_files and not install_requirements and not datasets:
        return json.dumps(nb_data, indent=1, ensure_ascii=False)

    bootstrap_lines = [
        "# [krun Bootstrap] Auto-injected by kaggle-run\n",
        "import base64, inspect, io, subprocess, sys, tarfile\n",
        "from pathlib import Path\n",
        f"_KRC_B64 = '{archive_b64}'\n",
        "_krc_dir = Path('/tmp/krc_nb_workspace')\n",
        "_krc_dir.mkdir(parents=True, exist_ok=True)\n",
        "with tarfile.open(fileobj=io.BytesIO(base64.b64decode(_KRC_B64)), mode='r:gz') as _tar:\n",
        "    if 'filter' in inspect.signature(_tar.extractall).parameters:\n",
        "        _tar.extractall(_krc_dir, filter='data')\n",
        "    else:\n",
        "        _tar.extractall(_krc_dir)\n",
        "if str(_krc_dir) not in sys.path:\n",
        "    sys.path.insert(0, str(_krc_dir))\n",
    ]
    if install_requirements and enable_internet:
        bootstrap_lines.extend(
            [
                f"_req = _krc_dir / {requirements_file!r}\n",
                "if _req.exists():\n",
                "    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-r', str(_req)])\n",
            ]
        )
    if datasets:
        bootstrap_lines.extend(
            [
                "import os\n",
                f"for _ref in {list(datasets)!r}:\n",
                "    _owner, _, _name = _ref.partition('/')\n",
                "    for _cand in (Path('/kaggle/input/datasets') / _owner / _name, Path('/kaggle/input') / (_name or _owner)):\n",
                "        if _cand.is_dir():\n",
                "            os.environ['KRC_DATA_DIR'] = str(_cand)\n",
                "            break\n",
                "    if 'KRC_DATA_DIR' in os.environ:\n",
                "        break\n",
            ]
        )
    bootstrap_lines.append("print('[krun] Multi-file workspace ready:', _krc_dir)\n")

    bootstrap_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {"tags": ["krc-bootstrap"]},
        "outputs": [],
        "source": bootstrap_lines,
    }
    nb_copy = dict(nb_data)
    nb_copy["cells"] = [bootstrap_cell, *nb_data.get("cells", [])]
    return json.dumps(nb_copy, indent=1, ensure_ascii=False)


def build_kernel_metadata(
    config: ProjectConfig,
    code_file: str,
    kernel_type: str,
) -> dict[str, Any]:
    """Build the official `kernel-metadata.json` dictionary expected by Kaggle."""
    if config.enable_gpu and config.enable_tpu:
        raise ConfigError("Cannot enable `enable_gpu` and `enable_tpu` at the same time.")

    meta: dict[str, Any] = {
        "id": config.normalized_id(),
        "title": config.title,
        "code_file": code_file,
        "language": "python",
        "kernel_type": kernel_type,
        "is_private": config.is_private,
        "enable_gpu": config.enable_gpu,
        "enable_tpu": config.enable_tpu,
        "enable_internet": config.enable_internet,
        "dataset_sources": list(config.datasets),
        "competition_sources": list(config.competitions),
        "kernel_sources": list(config.kernels),
    }
    if (config.enable_gpu or config.enable_tpu) and config.machine_shape:
        meta["machine_shape"] = config.machine_shape
    return meta


def prepare_bundle(
    project_dir: Path,
    config: ProjectConfig,
    staging_dir: Path | None = None,
) -> BundleResult:
    """Package the local project into `.krc/staging/` ready to be pushed to Kaggle."""
    root = project_dir.resolve()
    file_entries, warnings = collect_project_files(root, config)
    rel_files = [arcname for _, arcname in file_entries]
    archive_b64, archive_size = build_tar_gz_base64(file_entries)

    target_staging = staging_dir.resolve() if staging_dir else (root / ".krc" / "staging")
    target_staging.mkdir(parents=True, exist_ok=True)

    entrypoint_lower = config.entrypoint.lower()
    if entrypoint_lower.endswith(".ipynb"):
        kernel_type = "notebook"
        code_filename = Path(config.entrypoint).name
        companion_files = [f for f in rel_files if f != config.entrypoint]
        rendered_code = _generate_notebook_with_bootstrap(
            notebook_path=root / config.entrypoint,
            archive_b64=archive_b64,
            has_companion_files=bool(companion_files),
            install_requirements=config.install_requirements,
            requirements_file=config.requirements_file,
            enable_internet=config.enable_internet,
            datasets=config.datasets,
        )
    else:
        kernel_type = "script"
        code_filename = "_krc_runner.py"
        rendered_code = _generate_python_runner(
            archive_b64=archive_b64,
            entrypoint=config.entrypoint,
            args=config.args,
            install_requirements=config.install_requirements,
            requirements_file=config.requirements_file,
            enable_internet=config.enable_internet,
            datasets=config.datasets,
        )

    if len(rendered_code.encode("utf-8")) >= KAGGLE_MAX_SOURCE_BYTES:
        raise BundleError(
            f"Generated kernel source is {len(rendered_code) / 1048576:.2f} MB, above Kaggle's 1 MB limit. "
            f"{DATASET_HINT}"
        )

    code_file_path = target_staging / code_filename
    code_file_path.write_text(rendered_code, encoding="utf-8")

    metadata = build_kernel_metadata(
        config,
        code_file=code_filename,
        kernel_type=kernel_type,
    )
    metadata_path = target_staging / "kernel-metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return BundleResult(
        staging_dir=target_staging,
        metadata_path=metadata_path,
        code_file_path=code_file_path,
        kernel_type=kernel_type,
        included_files=rel_files,
        archive_size_bytes=archive_size,
        warnings=warnings,
        metadata=metadata,
    )

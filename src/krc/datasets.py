"""Publish a local data folder as a private Kaggle Dataset (wraps the official `kaggle` CLI).

Uploading big files needs resumable, chunked transfers; rather than re-implementing that, `krun data push`
delegates to the official CLI (`pip install kaggle`). Everything else in `krun` stays dependency-free.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from krc.config import KaggleCredentials, slugify_kaggle
from krc.kaggle_client import KaggleApiError

METADATA_FILENAME = "dataset-metadata.json"
DEFAULT_LICENSE = "CC0-1.0"


@dataclass
class PublishResult:
    ref: str
    created: bool
    url: str
    output: str = ""
    ready: bool = False
    nested_dirs: list[str] = field(default_factory=list)


def credentials_env(creds: KaggleCredentials | None) -> dict[str, str]:
    """Environment for the official CLI so it uses the same credentials as `krun`."""
    env = dict(os.environ)
    if creds is not None and creds.key:
        if creds.is_bearer or creds.key.startswith("KGAT_"):
            env["KAGGLE_API_TOKEN"] = creds.key
        else:
            env["KAGGLE_USERNAME"] = creds.username
            env["KAGGLE_KEY"] = creds.key
    return env


def _run_kaggle(kaggle_bin: str, args: list[str], env: dict[str, str]) -> tuple[int, str]:
    proc = subprocess.run([kaggle_bin, *args], capture_output=True, text=True, env=env)
    out = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    return proc.returncode, out.strip()


def _wait_until_ready(binary: str, ref: str, env: dict[str, str], timeout: float, interval: float) -> bool:
    """Poll `kaggle datasets status` until the dataset is usable by a kernel."""
    deadline = time.monotonic() + timeout
    while True:
        code, out = _run_kaggle(binary, ["datasets", "status", ref], env)
        if code == 0 and "ready" in out.lower():
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(interval)


def _validate_ref(ref: str) -> tuple[str, str]:
    owner, sep, slug = ref.strip().partition("/")
    if not sep or not owner or not slug:
        raise KaggleApiError(f"Invalid dataset name `{ref}` (expected `owner/dataset-slug`).")
    if slug != slugify_kaggle(slug) or not 6 <= len(slug) <= 50:
        raise KaggleApiError(
            f"Invalid dataset slug `{slug}`: use 6-50 characters, lowercase letters, digits and hyphens "
            f"(for example `{slugify_kaggle(slug) or 'my-dataset'}`)."
        )
    return owner, slug


def _title_from_slug(slug: str) -> str:
    title = slug.replace("-", " ").strip().title()
    return title if len(title) >= 6 else f"{title} data"


def read_metadata_ref(folder: Path) -> str:
    meta = folder / METADATA_FILENAME
    if not meta.exists():
        return ""
    try:
        return str(json.loads(meta.read_text(encoding="utf-8-sig")).get("id", "")).strip()
    except (OSError, json.JSONDecodeError) as exc:
        raise KaggleApiError(f"Cannot read {meta}: {exc}") from exc


def publish_dataset(
    folder: Path,
    ref: str,
    *,
    title: str | None = None,
    message: str = "",
    public: bool = False,
    creds: KaggleCredentials | None = None,
    kaggle_bin: str | None = None,
    wait_seconds: float = 180.0,
    poll_seconds: float = 5.0,
) -> PublishResult:
    """Create the dataset `ref` from `folder`, or upload a new version if it already exists."""
    folder = folder.expanduser().resolve()
    if not folder.is_dir():
        raise KaggleApiError(f"Data folder not found: {folder}")
    owner, slug = _validate_ref(ref)
    ref = f"{owner}/{slug}"

    binary = kaggle_bin or shutil.which("kaggle")
    if not binary:
        raise KaggleApiError(
            "`krun data push` needs the official Kaggle CLI to upload files. Install it with "
            "`pip install \"kaggle-compute[kaggle-cli]\"` (or `pip install kaggle`); it reuses your `krun auth` credentials."
        )

    files = [p for p in folder.iterdir() if p.is_file() and p.name != METADATA_FILENAME]
    nested = sorted(p.name for p in folder.iterdir() if p.is_dir() and not p.name.startswith("."))
    if not files and not nested:
        raise KaggleApiError(f"Nothing to upload: {folder} has no files.")

    meta_path = folder / METADATA_FILENAME
    existing_ref = read_metadata_ref(folder)
    if existing_ref and existing_ref != ref:
        raise KaggleApiError(
            f"{meta_path.name} says `{existing_ref}` but you asked for `{ref}`. "
            f"Fix the `id` in {meta_path} or pass --name {existing_ref}."
        )
    if not meta_path.exists():
        meta_path.write_text(
            json.dumps(
                {"title": title or _title_from_slug(slug), "id": ref, "licenses": [{"name": DEFAULT_LICENSE}]},
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    env = credentials_env(creds)
    code, status_out = _run_kaggle(binary, ["datasets", "status", ref], env)
    if "No module named" in status_out:
        raise KaggleApiError(
            "The `kaggle` CLI is installed but broken (missing Python dependency). "
            "Install `pip install six`, or reinstall with `pip install \"kaggle-compute[kaggle-cli]\"`.\n"
            + status_out.splitlines()[-1]
        )
    exists = code == 0
    if exists:
        args = ["datasets", "version", "-p", str(folder), "-m", message or "krun data push", "-r", "zip"]
    else:
        args = ["datasets", "create", "-p", str(folder), "-r", "zip"]
        if public:
            args.append("--public")
    code, out = _run_kaggle(binary, args, env)
    if code != 0 or "error" in out.lower().split("\n")[-1].lower():
        raise KaggleApiError(f"`kaggle {' '.join(args[:2])}` failed (exit code {code}):\n{out}")

    ready = _wait_until_ready(binary, ref, env, wait_seconds, poll_seconds) if wait_seconds > 0 else False
    return PublishResult(
        ref=ref,
        ready=ready,
        created=not exists,
        url=f"https://www.kaggle.com/datasets/{ref}",
        output=out,
        nested_dirs=nested,
    )

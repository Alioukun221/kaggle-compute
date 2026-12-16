"""Command-line interface (CLI) for Kaggle Run (`krun` / `kaggle-run` / `krc`)"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import getpass
import json
from pathlib import Path
import sys
from typing import Sequence

from krc import __version__
from krc.bundler import BundleError, prepare_bundle
from krc.config import (
    CONFIG_FILENAME,
    IGNORE_FILENAME,
    ConfigError,
    ProjectConfig,
    clear_credentials,
    import_credentials_file,
    load_credentials,
    permissions_note,
    resolve_gpu_spec,
    resolve_tpu_spec,
    save_access_token,
    save_credentials,
    slugify_kaggle,
    title_from_slug,
)
from krc.datasets import publish_dataset, read_metadata_ref
from krc.kaggle_client import KaggleApiError, KaggleAuthError, create_kaggle_client
from krc.results import clean_kaggle_logs
from krc.runner import (
    load_history,
    run_local_smoke_test,
    submit_training_job,
    update_run_record,
    watch_kernel_until_done,
)


KNOWN_SUBCOMMANDS = {
    "auth",
    "data",
    "init",
    "check",
    "bundle",
    "run",
    "status",
    "pull",
    "logs",
    "history",
}


def _looks_like_script_path(token: str) -> bool:
    """Return True if a CLI token looks like a Python script or notebook path rather than a GPU name."""
    low = token.lower()
    if low.endswith((".py", ".ipynb")):
        return True
    if "/" in token or "\\" in token:
        return True
    return Path(token).is_file()


def _normalize_accel_flags(tokens: list[str]) -> list[str]:
    """Allow `--gpu T4 train.py`, `--gpu 2xT4 train.py`, and `--gpu train.py` without ambiguity."""
    out: list[str] = []
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if tok in {"--gpu", "-g"}:
            nxt = tokens[i + 1] if i + 1 < n else None
            if nxt is None or nxt.startswith("-") or _looks_like_script_path(nxt):
                out.append("--gpu=auto")
                i += 1
            else:
                out.append(f"--gpu={nxt}")
                i += 2
            continue
        if tok == "--tpu":
            nxt = tokens[i + 1] if i + 1 < n else None
            if nxt is None or nxt.startswith("-") or _looks_like_script_path(nxt):
                out.append("--tpu=auto")
                i += 1
            else:
                out.append(f"--tpu={nxt}")
                i += 2
            continue
        out.append(tok)
        i += 1
    return out


def _detect_default_entrypoint(project_dir: Path) -> str:
    """Auto-detect the most likely training entrypoint script in a project directory."""
    candidates = ["train.py", "main.py", "run.py", "finetune.py"]
    for name in candidates:
        if (project_dir / name).is_file():
            return name
    nbs = sorted(p.name for p in project_dir.glob("*.ipynb"))
    if nbs:
        return nbs[0]
    pys = sorted(
        p.name
        for p in project_dir.glob("*.py")
        if not p.name.startswith("_") and p.name != "setup.py"
    )
    if pys:
        return pys[0]
    return "train.py"


def _resolve_project_and_entrypoint(args: argparse.Namespace) -> tuple[Path, str | None]:
    """Resolve project directory and entrypoint cleanly even when an external script path is passed."""
    raw_proj = getattr(args, "project_dir", ".") or "."
    project_dir = Path(raw_proj).expanduser().resolve()
    raw_entry = getattr(args, "entrypoint", None)
    if not raw_entry:
        return project_dir, None

    cand = Path(raw_entry).expanduser()
    resolved_cand = cand.resolve() if cand.is_absolute() else (Path.cwd() / cand).resolve()
    if raw_proj == "." and resolved_cand.is_file() and not resolved_cand.is_relative_to(project_dir):
        return resolved_cand.parent, resolved_cand.name
    if resolved_cand.is_file() and resolved_cand.is_relative_to(project_dir):
        return project_dir, resolved_cand.relative_to(project_dir).as_posix()
    return project_dir, raw_entry


def _cmd_auth(args: argparse.Namespace) -> int:
    config_dir = Path(args.config_dir) if args.config_dir else None

    if args.logout:
        removed = clear_credentials(config_dir=config_dir)
        if removed:
            print(f"[krun] Logged out ({len(removed)} credential file(s) removed).")
        else:
            print("[krun] No saved Kaggle credentials found on this machine.")
        return 0

    if args.interactive:
        print("Create an API token at https://www.kaggle.com/settings (API section -> Create New Token).")
        token_val = getpass.getpass("Kaggle Token (KGAT_... or API key): ").strip()
        user_val = (args.username or input("Kaggle Username (optional for KGAT_...): ")).strip()
        if not token_val:
            raise ConfigError("No token entered.")
        if token_val.startswith("KGAT_") or not user_val:
            target = save_access_token(token_val, username=user_val or None, config_dir=config_dir)
            print(f"[krun] Kaggle token saved to {target} {permissions_note()}.")
        else:
            target = save_credentials(user_val, token_val, config_dir=config_dir)
            print(f"[krun] Credentials saved to {target} {permissions_note()}.")
    elif args.token:
        target = save_access_token(args.token, username=args.username, config_dir=config_dir)
        print(f"[krun] Kaggle token saved to {target} {permissions_note()}.")
        if args.username:
            print(f"[krun] Kaggle username saved: {args.username}")
    elif args.from_file:
        src_path = Path(args.from_file).expanduser().resolve()
        if src_path.exists() and src_path.read_text(encoding="utf-8", errors="replace").strip().startswith("KGAT_"):
            tok = src_path.read_text(encoding="utf-8").strip()
            target = save_access_token(tok, username=args.username, config_dir=config_dir)
            print(f"[krun] KGAT token imported to {target} {permissions_note()}.")
        else:
            target, creds = import_credentials_file(src_path, config_dir=config_dir)
            print(f"[krun] Credentials imported to {target} {permissions_note()}.")
            print(f"[krun] Configured account: {creds.username}")
    elif args.username and args.key:
        if args.key.strip().startswith("KGAT_"):
            target = save_access_token(args.key, username=args.username, config_dir=config_dir)
            print(f"[krun] KGAT token saved to {target} {permissions_note()}.")
        else:
            target = save_credentials(args.username, args.key, config_dir=config_dir)
            print(f"[krun] Credentials saved to {target} {permissions_note()}.")
    elif args.username or args.key:
        raise ConfigError("Provide `--token KGAT_...` (with optional `--username`), or `--username` + `--key`.")

    creds = load_credentials(config_dir=config_dir)
    masked = creds.key[:7] + "..." + creds.key[-4:] if len(creds.key) > 12 else "****"
    if args.json:
        payload = {
            "authenticated": True,
            "username": creds.username,
            "source": creds.source,
            "masked_key": masked,
            "is_bearer": creds.is_bearer,
        }
        print(json.dumps(payload, ensure_ascii=False))
    else:
        user_info = f"`{creds.username}`" if creds.username else "auto-detected on first push"
        print(f"[krun] Detected credentials: username={user_info} ({creds.source}, token={masked})")

    if args.online:
        client = create_kaggle_client("rest", creds)
        msg = client.verify_credentials()
        if not args.json:
            print(f"[krun] {msg}")
    return 0


def _cmd_init(args: argparse.Namespace) -> int:
    project_dir = Path(args.project_dir).resolve()
    project_dir.mkdir(parents=True, exist_ok=True)
    cfg_file = project_dir / CONFIG_FILENAME

    if cfg_file.exists() and not args.force:
        raise ConfigError(
            f"`{cfg_file}` already exists. Use `krun init --force` to overwrite it."
        )

    username = args.username
    if not username:
        try:
            creds = load_credentials()
            username = creds.username
        except ConfigError:
            username = "your-kaggle-username"
    if not username:
        username = "your-kaggle-username"

    slug = slugify_kaggle(args.slug or project_dir.name)
    title = args.title or title_from_slug(slug)
    entrypoint = args.entrypoint or _detect_default_entrypoint(project_dir)

    enable_gpu = not args.cpu and not bool(args.tpu)
    enable_tpu = bool(args.tpu)
    gpu_type, machine_shape = resolve_gpu_spec("")

    if args.gpu:
        gpu_type, machine_shape = resolve_gpu_spec(args.gpu)
        enable_gpu = True
        enable_tpu = False
    elif args.tpu:
        _, machine_shape = resolve_tpu_spec(args.tpu)
        enable_gpu = False
        enable_tpu = True

    cfg = ProjectConfig(
        kernel_slug=f"{username}/{slug}",
        title=title,
        entrypoint=entrypoint,
        enable_gpu=enable_gpu,
        gpu_type=gpu_type,
        machine_shape=machine_shape,
        enable_tpu=enable_tpu,
        enable_internet=not args.no_internet,
        is_private=not args.public,
        output_dir=args.output_dir,
    )
    saved_path = cfg.save(project_dir)

    ignore_path = project_dir / IGNORE_FILENAME
    if not ignore_path.exists():
        ignore_path.write_text(
            "# Files and folders excluded when bundling code for Kaggle\n"
            "checkpoints/\n"
            "outputs/\n"
            "*.pt\n"
            "*.pth\n"
            "*.ckpt\n"
            "*.h5\n",
            encoding="utf-8",
        )

    accel_desc = (
        f"GPU {cfg.gpu_type} (~30h/week free)"
        if cfg.enable_gpu
        else ("TPU" if cfg.enable_tpu else "CPU")
    )
    print(f"[krun] Initialized project: {saved_path}")
    print(f"  - Kaggle Kernel : {cfg.normalized_id()}")
    print(f"  - Entrypoint    : {cfg.entrypoint}")
    print(f"  - Accelerator   : {accel_desc}")
    if username == "your-kaggle-username":
        print(
            "\n[Action required] Configure your Kaggle account with:\n"
            "  krun auth -i --online\n"
            "or:\n"
            "  krun auth --token KGAT_your_token --online"
        )
    return 0


def _apply_runtime_overrides(
    cfg: ProjectConfig,
    args: argparse.Namespace,
    resolved_entry: str | None = None,
) -> ProjectConfig:
    data = cfg.to_dict()
    entry_override = resolved_entry if resolved_entry is not None else getattr(args, "entrypoint", None)
    if entry_override:
        data["entrypoint"] = entry_override

    if getattr(args, "slug", None):
        owner, _ = cfg.owner_and_slug
        new_slug = slugify_kaggle(args.slug)
        data["kernel_slug"] = f"{owner}/{new_slug}"
        data["title"] = title_from_slug(new_slug)

    if getattr(args, "output_dir", None):
        data["output_dir"] = args.output_dir

    if getattr(args, "extra_args", None):
        extra = list(args.extra_args)
        if extra and extra[0] == "--":
            extra = extra[1:]
        if extra:
            data["args"] = extra

    if getattr(args, "cpu", False):
        data["enable_gpu"] = False
        data["enable_tpu"] = False
        data["machine_shape"] = ""
    elif getattr(args, "tpu", None):
        _, tpu_shape = resolve_tpu_spec(args.tpu)
        data["enable_gpu"] = False
        data["enable_tpu"] = True
        data["machine_shape"] = tpu_shape
    elif getattr(args, "gpu", None):
        gpu_label, gpu_shape = resolve_gpu_spec(args.gpu)
        data["enable_gpu"] = True
        data["enable_tpu"] = False
        data["gpu_type"] = gpu_label
        data["machine_shape"] = gpu_shape

    if getattr(args, "no_internet", False):
        data["enable_internet"] = False
    if getattr(args, "dataset", None):
        merged = list(dict.fromkeys([*data["datasets"], *args.dataset]))
        data["datasets"] = merged
    if getattr(args, "competition", None):
        merged = list(dict.fromkeys([*data["competitions"], *args.competition]))
        data["competitions"] = merged
    if getattr(args, "backend", None):
        data["backend"] = args.backend
    return ProjectConfig.from_dict(data)


def _load_effective_config(
    project_dir: Path,
    args: argparse.Namespace,
    resolved_entry: str | None = None,
) -> ProjectConfig:
    explicit_entry = resolved_entry if resolved_entry is not None else getattr(args, "entrypoint", None)
    default_entry = explicit_entry or _detect_default_entrypoint(project_dir)
    base_cfg = ProjectConfig.load_or_auto(project_dir, entrypoint=default_entry)
    return _apply_runtime_overrides(base_cfg, args, resolved_entry=explicit_entry)


def _cmd_check(args: argparse.Namespace) -> int:
    project_dir, resolved_entry = _resolve_project_and_entrypoint(args)
    cfg = _load_effective_config(project_dir, args, resolved_entry=resolved_entry)
    print(f"[krun] Running local bundle smoke test for `{cfg.entrypoint}`...")
    code, local_out, bundle = run_local_smoke_test(
        project_dir=project_dir,
        config=cfg,
        install_requirements=args.install_reqs,
    )
    print(
        f"[krun] Packaged files ({len(bundle.included_files)}): {', '.join(bundle.included_files)}"
    )
    if code == 0:
        artifacts = [
            p.relative_to(local_out).as_posix()
            for p in sorted(local_out.rglob("*"))
            if p.is_file()
        ]
        print(
            f"[krun] Local check passed! Captured outputs in `{local_out}`: "
            f"{artifacts or 'no output files created'}"
        )
    else:
        print(f"[krun] Script exited with error code {code}.")
    return code


def _cmd_bundle(args: argparse.Namespace) -> int:
    project_dir, resolved_entry = _resolve_project_and_entrypoint(args)
    cfg = _load_effective_config(project_dir, args, resolved_entry=resolved_entry)
    bundle = prepare_bundle(project_dir, cfg)
    size_kb = bundle.archive_size_bytes / 1024.0
    print(f"[krun] Bundle generated in: {bundle.staging_dir}")
    print(f"  - Code file    : {bundle.code_file_path.name} ({bundle.kernel_type})")
    print(f"  - Archive size : {size_kb:.1f} KB ({len(bundle.included_files)} files included)")
    for f in bundle.included_files:
        print(f"    • {f}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    project_dir, resolved_entry = _resolve_project_and_entrypoint(args)
    cfg = _load_effective_config(project_dir, args, resolved_entry=resolved_entry)

    if args.local_only:
        code, local_out, _ = run_local_smoke_test(project_dir=project_dir, config=cfg)
        print(f"[krun] Local execution finished (exit_code={code}, outputs={local_out}).")
        return code

    creds = load_credentials()
    owner, slug = cfg.owner_and_slug
    if owner in {"your-kaggle-username", "ton-pseudo-kaggle", "auto"} and creds.username:
        cfg.kernel_slug = f"{creds.username}/{slug}"

    client = create_kaggle_client(cfg.backend, creds)
    record, dl = submit_training_job(
        project_dir=project_dir,
        config=cfg,
        client=client,
        wait=not args.no_wait,
        auto_pull=not args.no_pull,
        poll_interval=args.poll_interval,
    )

    if dl is not None:
        source_log = dl.raw_log_text if args.raw_logs and dl.raw_log_text else dl.log_text
        if source_log and not args.quiet_logs:
            rendered_log = source_log.rstrip() if args.raw_logs else clean_kaggle_logs(source_log)
            if rendered_log:
                print("\n" + "=" * 60)
                print("KAGGLE EXECUTION LOGS")
                print("=" * 60)
                print(rendered_log)
                print("=" * 60)
        if dl.downloaded_files:
            print(f"[krun] {len(dl.downloaded_files)} artifact(s) saved to `{dl.output_dir}`:")
            for f in dl.downloaded_files:
                print(f"  • {f}")

    if record.status == "error":
        return 1
    return 0


def _cmd_data(args: argparse.Namespace) -> int:
    """`krun data push [folder]`: publish local (preprocessed) data as a private Kaggle Dataset."""
    project_dir = Path(args.project_dir).expanduser().resolve()
    cfg_path = project_dir / "krc.json"
    cfg = ProjectConfig.load(project_dir) if cfg_path.exists() else None

    if args.folder:
        folder = Path(args.folder).expanduser().resolve()
    else:
        folder = project_dir / (cfg.data_dir if cfg else "data")

    creds = load_credentials()
    ref = args.name or read_metadata_ref(folder) or (cfg.datasets[0] if cfg and cfg.datasets else "")
    if not ref:
        raise ConfigError(
            "No dataset name. Pass `--name your-username/my-data`, or list one under `datasets` in krc.json."
        )
    if "/" not in ref:
        owner = creds.username if creds.username and creds.username != "auto" else ""
        owner = owner or create_kaggle_client("auto", creds).discover_username()
        ref = f"{owner}/{ref}"

    result = publish_dataset(
        folder,
        ref,
        title=args.title,
        message=args.message,
        public=args.public,
        creds=creds,
    )
    verb = "created" if result.created else "new version uploaded"
    print(f"[krun] Dataset {result.ref}: {verb} ({'public' if args.public else 'private'}).")
    print(f"[krun] {result.url}")
    if not result.ready:
        print("[krun] Warning: the dataset is still processing on Kaggle; wait until it is `ready` before `krun run`.")
    if result.nested_dirs:
        print(f"[krun] Sub-folders were zipped for upload: {', '.join(result.nested_dirs)}")
    owner, name = result.ref.split("/", 1)
    if cfg and result.ref in cfg.datasets:
        print(f"[krun] On Kaggle your script finds it in KRC_DATA_DIR (/kaggle/input/datasets/{owner}/{name}).")
    else:
        print(f'[krun] Next: add `"datasets": ["{result.ref}"]` to krc.json. On Kaggle your script finds it in '
              f"KRC_DATA_DIR (/kaggle/input/datasets/{owner}/{name}).")
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    project_dir = Path(args.project_dir).resolve()
    cfg = _load_effective_config(project_dir, args)
    creds = load_credentials()
    client = create_kaggle_client(args.backend or cfg.backend, creds)
    kernel_id = cfg.normalized_id()

    if args.watch:
        final = watch_kernel_until_done(
            kernel_id=kernel_id,
            client=client,
            poll_interval=args.poll_interval,
        )
        update_run_record(project_dir, kernel_id, status=final)
        return 0 if final.is_success else 1

    st = client.get_status(kernel_id)
    update_run_record(project_dir, kernel_id, status=st)
    if args.json:
        print(
            json.dumps(
                {
                    "kernel_slug": kernel_id,
                    "status": st.status,
                    "raw_status": st.raw_status,
                    "failure_message": st.failure_message,
                    "url": f"https://www.kaggle.com/code/{kernel_id}",
                },
                ensure_ascii=False,
            )
        )
    else:
        print(f"[krun] Kernel `{kernel_id}` -> {st.status.upper()} ({st.raw_status})")
        print(f"  URL   : https://www.kaggle.com/code/{kernel_id}")
        if st.failure_message:
            print(f"  Error : {st.failure_message}")
    return 0


def _cmd_pull(args: argparse.Namespace) -> int:
    project_dir = Path(args.project_dir).resolve()
    cfg = _load_effective_config(project_dir, args)
    creds = load_credentials()
    client = create_kaggle_client(args.backend or cfg.backend, creds)

    out_dir = Path(args.output_dir).resolve() if args.output_dir else (project_dir / cfg.output_dir).resolve()
    kernel_id = cfg.normalized_id()
    print(f"[krun] Downloading artifacts and logs into `{out_dir}`...")
    dl = client.download_outputs(kernel_id, out_dir)

    try:
        current = client.get_status(kernel_id)
    except KaggleApiError:
        current = None
    update_run_record(project_dir, kernel_id, status=current, download=dl)

    if dl.downloaded_files:
        print(f"[krun] {len(dl.downloaded_files)} artifact(s) downloaded:")
        for path in dl.downloaded_files:
            print(f"  • {path}")
    else:
        print("[krun] No output files found for this run.")

    if dl.log_path:
        print(f"[krun] Logs saved to: {dl.log_path}")
        if args.print_logs and dl.log_text:
            print("\n" + clean_kaggle_logs(dl.log_text))
    return 0


def _cmd_logs(args: argparse.Namespace) -> int:
    project_dir = Path(args.project_dir).resolve()
    cfg = _load_effective_config(project_dir, args)
    _, slug = cfg.owner_and_slug
    out_dir = (project_dir / cfg.output_dir).resolve()
    cached_log = out_dir / f"{slug}.log"

    if not args.CachedOnly:
        creds = load_credentials()
        client = create_kaggle_client(args.backend or cfg.backend, creds)
        dl = client.download_outputs(cfg.normalized_id(), out_dir)
        text = dl.raw_log_text if args.raw_logs and dl.raw_log_text else dl.log_text
        if text:
            print(text.rstrip() if args.raw_logs else clean_kaggle_logs(text))
            return 0

    if cached_log.exists():
        raw = cached_log.read_text(encoding="utf-8", errors="replace")
        print(raw.rstrip() if args.raw_logs else clean_kaggle_logs(raw))
        return 0

    print("[krun] No logs available yet.")
    return 1


def _cmd_history(args: argparse.Namespace) -> int:
    project_dir = Path(args.project_dir).resolve()
    records = load_history(project_dir)
    if args.json:
        print(json.dumps([asdict(r) for r in records], indent=2, ensure_ascii=False))
        return 0

    if not records:
        print("[krun] No run history recorded for this project yet.")
        return 0

    print(f"[krun] Run history ({len(records)}):")
    for rec in records[:15]:
        ver = f"v{rec.version_number}" if rec.version_number else "-"
        dur = f"{rec.duration_seconds:.0f}s" if rec.duration_seconds is not None else "-"
        print(
            f"  • [{rec.run_id}] {rec.status.upper():<9} | {rec.accelerator:<8} | {ver:<4} "
            f"| duration={dur:<6} | {rec.entrypoint} -> {rec.url}"
        )
    return 0


def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    detected_prog = prog or Path(sys.argv[0]).name or "krun"
    if detected_prog.endswith(".py"):
        detected_prog = "krun"

    parser = argparse.ArgumentParser(
        prog=detected_prog,
        description=(
            "Use Kaggle's free accelerators (2xT4 GPU / TPU) as remote compute for your local Python "
            "training scripts (e.g. `krun run --gpu T4 train.py`)."
        ),
    )
    parser.add_argument("--version", "-V", action="version", version=f"{detected_prog} {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # auth
    p_auth = sub.add_parser("auth", help="Configure, verify, or remove your Kaggle API credentials.")
    p_auth.add_argument("--token", help="Personal Kaggle API token starting with KGAT_...")
    p_auth.add_argument("-i", "--interactive", action="store_true", help="Enter your Kaggle token via hidden prompt.")
    p_auth.add_argument("--logout", action="store_true", help="Remove saved Kaggle credentials from this machine.")
    p_auth.add_argument("--from-file", help="Path to an `access_token` or `kaggle.json` file.")
    p_auth.add_argument("--username", help="Your Kaggle username (from kaggle.com/YOUR_USERNAME).")
    p_auth.add_argument("--key", help="Legacy Kaggle API key (or KGAT_... token).")
    p_auth.add_argument("--config-dir", help="Target directory (default: ~/.kaggle).")
    p_auth.add_argument("--online", action="store_true", help="Verify credentials live against Kaggle servers.")
    p_auth.add_argument("--json", action="store_true", help="Output result as JSON.")
    p_auth.set_defaults(func=_cmd_auth)

    # init
    p_init = sub.add_parser("init", help="Initialize an optional `krc.json` and `.krcignore` in the project.")
    p_init.add_argument("-p", "--project-dir", default=".", help="Project directory (default: current directory).")
    p_init.add_argument("--username", help="Kaggle username (auto-detected otherwise).")
    p_init.add_argument("--slug", help="Kernel slug on Kaggle.")
    p_init.add_argument("--title", help="Kernel title on Kaggle.")
    p_init.add_argument("-e", "--entrypoint", help="Main entrypoint (.py or .ipynb).")
    init_accel = p_init.add_mutually_exclusive_group()
    init_accel.add_argument("-g", "--gpu", metavar="TYPE", help="Default free GPU: 2xT4 (alias T4). P100 was retired by Kaggle.")
    init_accel.add_argument("--cpu", action="store_true", help="Disable GPU by default.")
    init_accel.add_argument("--tpu", metavar="TYPE", help="Enable TPU by default (e.g. v5e8).")
    p_init.add_argument("--no-internet", action="store_true", help="Disable Internet access inside the Kaggle container.")
    p_init.add_argument("--public", action="store_true", help="Make the Kaggle kernel public (private by default).")
    p_init.add_argument("-o", "--output-dir", default="outputs", help="Local directory for downloaded models and logs.")
    p_init.add_argument("-f", "--force", action="store_true", help="Overwrite `krc.json` if it already exists.")
    p_init.set_defaults(func=_cmd_init)

    # check
    p_check = sub.add_parser(
        "check",
        help="Smoke-test the multi-file bundle locally before spending Kaggle GPU quota.",
    )
    p_check.add_argument("entrypoint_pos", nargs="?", help="Optional .py script or .ipynb notebook.")
    p_check.add_argument("-p", "--project-dir", default=".", help="Project directory.")
    p_check.add_argument("-e", "--entrypoint", help="Override entrypoint script.")
    p_check.add_argument("--install-reqs", action="store_true", help="Also test installing requirements.txt locally.")
    p_check.set_defaults(func=_cmd_check)

    # bundle
    p_bundle = sub.add_parser("bundle", help="Generate and inspect the staging bundle (`.krc/staging`).")
    p_bundle.add_argument("-p", "--project-dir", default=".", help="Project directory.")
    p_bundle.add_argument("-e", "--entrypoint", help="Override entrypoint script.")
    p_bundle.set_defaults(func=_cmd_bundle)

    # run
    p_run = sub.add_parser(
        "run",
        help="Run a local training script on Kaggle GPU compute (e.g. `krun run --gpu T4 train.py`).",
    )
    p_run.add_argument("entrypoint", nargs="?", help="Python script (.py) or notebook (.ipynb) to run on Kaggle.")
    p_run.add_argument("-p", "--project-dir", default=".", help="Project directory.")
    accel_group = p_run.add_mutually_exclusive_group()
    accel_group.add_argument(
        "-g",
        "--gpu",
        metavar="TYPE",
        help="Select free Kaggle GPU: 2xT4 (alias T4, default). P100 was retired by Kaggle.",
    )
    accel_group.add_argument(
        "--tpu",
        metavar="TYPE",
        help="Run on Kaggle TPU (optional: v5e8).",
    )
    accel_group.add_argument(
        "--cpu",
        action="store_true",
        help="Run on CPU only (saves your 30h/week GPU quota).",
    )
    p_run.add_argument("-o", "--output-dir", help="Local directory where trained weights and metrics are downloaded.")
    p_run.add_argument("--slug", help="Custom kernel slug on Kaggle (default: folder name).")
    p_run.add_argument("--no-internet", action="store_true", help="Disable Internet inside the Kaggle container.")
    p_run.add_argument("--dataset", action="append", help="Attach an existing Kaggle dataset (e.g. user/my-dataset).")
    p_run.add_argument("--competition", action="append", help="Attach a Kaggle competition (e.g. titanic).")
    p_run.add_argument("--no-wait", action="store_true", help="Detach immediately after starting the job on Kaggle.")
    p_run.add_argument("--no-pull", action="store_true", help="Skip automatic download of outputs when finished.")
    p_run.add_argument("--quiet-logs", action="store_true", help="Do not print execution logs to the terminal.")
    p_run.add_argument("--raw-logs", action="store_true", help="Print unfiltered Kaggle logs (including NbConvert output).")
    p_run.add_argument("--poll-interval", type=float, default=15.0, help="Status polling interval in seconds (default: 15s).")
    p_run.add_argument("--backend", choices=["auto", "rest", "cli"], help="Kaggle API backend to use.")
    p_run.add_argument("--local-only", action="store_true", help="Execute the bundle locally instead of pushing to Kaggle.")
    p_run.set_defaults(func=_cmd_run)

    # status
    p_status = sub.add_parser("status", help="Check the current status of the remote Kaggle job.")
    p_status.add_argument("-p", "--project-dir", default=".", help="Project directory.")
    p_status.add_argument("-w", "--watch", action="store_true", help="Watch status continuously until completion.")
    p_status.add_argument("--poll-interval", type=float, default=15.0, help="Polling interval in seconds.")
    p_status.add_argument("--backend", choices=["auto", "rest", "cli"], help="Kaggle API backend.")
    p_status.add_argument("--json", action="store_true", help="Output result as JSON.")
    p_status.set_defaults(func=_cmd_status)

    # pull
    p_pull = sub.add_parser("pull", help="Download trained weights (.pt, .safetensors...), metrics, and logs from Kaggle.")
    p_pull.add_argument("-p", "--project-dir", default=".", help="Project directory.")
    p_pull.add_argument("-o", "--output-dir", help="Destination local directory.")
    p_pull.add_argument("--print-logs", action="store_true", help="Also print logs to the terminal.")
    p_pull.add_argument("--backend", choices=["auto", "rest", "cli"], help="Kaggle API backend.")
    p_pull.set_defaults(func=_cmd_pull)

    # logs
    p_logs = sub.add_parser("logs", help="Display logs from the latest Kaggle training run.")
    p_logs.add_argument("-p", "--project-dir", default=".", help="Project directory.")
    p_logs.add_argument("--cached-only", dest="CachedOnly", action="store_true", help="Read only locally cached logs.")
    p_logs.add_argument("--raw-logs", action="store_true", help="Show raw Kaggle logs without NbConvert filtering.")
    p_logs.add_argument("--backend", choices=["auto", "rest", "cli"], help="Kaggle API backend.")
    p_logs.set_defaults(func=_cmd_logs)

    # data
    p_data = sub.add_parser("data", help="Publish preprocessed data as a private Kaggle Dataset.")
    p_data.add_argument("action", choices=["push"], help="`push`: create the dataset or upload a new version.")
    p_data.add_argument("folder", nargs="?", help="Folder to upload (default: `data_dir` from krc.json, or ./data).")
    p_data.add_argument("--name", metavar="OWNER/SLUG", help="Dataset name (default: from dataset-metadata.json or krc.json `datasets`).")
    p_data.add_argument("--title", help="Dataset title (only used when creating it).")
    p_data.add_argument("-m", "--message", default="", help="Version notes (when uploading a new version).")
    p_data.add_argument("--public", action="store_true", help="Create the dataset as public (default: private).")
    p_data.add_argument("-p", "--project-dir", default=".", help="Project directory.")
    p_data.set_defaults(func=_cmd_data)

    # history
    p_hist = sub.add_parser("history", help="Show local history of submitted Kaggle runs.")
    p_hist.add_argument("-p", "--project-dir", default=".", help="Project directory.")
    p_hist.add_argument("--json", action="store_true", help="Output result as JSON.")
    p_hist.set_defaults(func=_cmd_history)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    passthrough: list[str] = []
    if "--" in raw_argv:
        sep_idx = raw_argv.index("--")
        passthrough = raw_argv[sep_idx + 1 :]
        raw_argv = raw_argv[:sep_idx]

    normalized = _normalize_accel_flags(raw_argv)

    # Ergonomic shorthand: `krun --gpu T4 train.py` or `kaggle-run --gpu 2xT4 train.py`
    if (
        normalized
        and normalized[0] not in KNOWN_SUBCOMMANDS
        and normalized[0] not in {"-h", "--help", "--version", "-V"}
        and (normalized[0].startswith("-") or _looks_like_script_path(normalized[0]))
    ):
        normalized = ["run", *normalized]

    parser = build_parser()
    args, unknown = parser.parse_known_args(normalized)

    if getattr(args, "entrypoint_pos", None) and not getattr(args, "entrypoint", None):
        args.entrypoint = args.entrypoint_pos

    if unknown:
        entry_val = getattr(args, "entrypoint", None)
        if args.command in {"run", "check"} and entry_val and entry_val in normalized:
            ep_idx = normalized.index(entry_val)
            parser.parse_args(normalized[: ep_idx + 1])
            passthrough = [*unknown, *passthrough]
        else:
            parser.parse_args(normalized)

    args.extra_args = passthrough
    try:
        return int(args.func(args))
    except KaggleAuthError as exc:
        print(f"[Kaggle Auth Error] {exc}", file=sys.stderr)
        return 3
    except (ConfigError, BundleError, KaggleApiError) as exc:
        print(f"[krun Error] {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print(
            "\n[krun] Stopped watching locally "
            "(note: if a kernel is running on Kaggle, it continues in the background).",
            file=sys.stderr,
        )
        return 130


if __name__ == "__main__":
    sys.exit(main())

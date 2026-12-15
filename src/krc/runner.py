"""Remote execution lifecycle on Kaggle GPU compute (Bundle -> Push -> Watch -> Pull Outputs)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Callable

from krc.bundler import BundleResult, prepare_bundle
from krc.config import ProjectConfig, STATE_DIRNAME, save_internal_state
from krc.kaggle_client import DownloadResult, KaggleApiError, KaggleAuthError, KaggleBackend, KernelStatus
from krc.results import detect_gpu_name_from_logs, format_size, parse_krun_finish


HISTORY_FILENAME = "history.json"
MAX_TRANSIENT_ERRORS = 5


@dataclass
class RunRecord:
    """History entry for a remote Kaggle training run."""

    run_id: str
    kernel_slug: str
    entrypoint: str
    accelerator: str
    status: str
    url: str
    started_at: str
    version_number: int | None = None
    finished_at: str | None = None
    duration_seconds: float | None = None
    gpu_name: str = ""
    output_dir: str = ""
    downloaded_files: list[str] = field(default_factory=list)
    failure_message: str = ""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _accelerator_label(config: ProjectConfig) -> str:
    if config.enable_gpu:
        return f"GPU:{config.gpu_type or '2xT4'}"
    if config.enable_tpu:
        return f"TPU:{config.machine_shape}" if config.machine_shape else "TPU"
    return "CPU"


def load_history(project_dir: Path) -> list[RunRecord]:
    hist_path = project_dir.resolve() / STATE_DIRNAME / HISTORY_FILENAME
    if not hist_path.exists():
        return []
    try:
        raw = json.loads(hist_path.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            return []
        valid_fields = set(RunRecord.__dataclass_fields__.keys())
        return [
            RunRecord(**{k: v for k, v in item.items() if k in valid_fields})
            for item in raw
            if isinstance(item, dict)
        ]
    except (OSError, json.JSONDecodeError, TypeError):
        return []


def save_run_record(project_dir: Path, record: RunRecord) -> None:
    state_dir = project_dir.resolve() / STATE_DIRNAME
    state_dir.mkdir(parents=True, exist_ok=True)
    hist_path = state_dir / HISTORY_FILENAME
    records = load_history(project_dir)

    replaced = False
    for idx, existing in enumerate(records):
        if existing.run_id == record.run_id:
            records[idx] = record
            replaced = True
            break
    if not replaced:
        records.insert(0, record)

    trimmed = [asdict(r) for r in records[:50]]
    hist_path.write_text(
        json.dumps(trimmed, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _same_kernel(a: str, b: str) -> bool:
    return a.strip().strip("/").lower() == b.strip().strip("/").lower()


def update_run_record(
    project_dir: Path,
    kernel_id: str,
    *,
    status: KernelStatus | None = None,
    download: DownloadResult | None = None,
) -> RunRecord | None:
    """Refresh the most recent history entry of `kernel_id` after `status` / `pull`.

    Best-effort: returns None (and never raises) if there is no matching entry or the
    history file cannot be written. Real timing is read from the remote runner's log
    (`Finished at ...` / `Finished in ...s`). Without it, `finished_at` falls back to the time
    the terminal status was first observed; `duration_seconds` is then execution time on
    Kaggle only (queue time excluded).
    """
    try:
        record = next(
            (r for r in load_history(project_dir) if _same_kernel(r.kernel_slug, kernel_id)),
            None,
        )
        if record is None:
            return None

        if status is not None and status.status != "unknown":
            record.status = status.status
            if status.failure_message:
                record.failure_message = status.failure_message
            if status.is_terminal and not record.finished_at:
                record.finished_at = _utc_now_iso()

        if download is not None:
            root = download.output_dir
            record.output_dir = str(root)
            record.downloaded_files = [
                p.relative_to(root).as_posix() if p.is_relative_to(root) else str(p)
                for p in download.downloaded_files
            ]
            gpu_detected = detect_gpu_name_from_logs(download.log_text)
            if gpu_detected:
                record.gpu_name = gpu_detected
            # Prefer the real timing printed by the remote runner over the observation time.
            exec_secs, real_finish = parse_krun_finish(download.raw_log_text or download.log_text)
            if real_finish:
                record.finished_at = real_finish
            if exec_secs is not None and record.duration_seconds is None:
                record.duration_seconds = exec_secs

        save_run_record(project_dir, record)
        return record
    except OSError:
        return None


def run_local_smoke_test(
    project_dir: Path,
    config: ProjectConfig,
    extra_args: list[str] | None = None,
    install_requirements: bool = False,
) -> tuple[int, Path, BundleResult]:
    """Run a fast local smoke test of the multi-file bundle without using GPU quota."""
    cfg_dict = config.to_dict()
    if extra_args:
        cfg_dict["args"] = [*config.args, *extra_args]
    cfg_dict["install_requirements"] = install_requirements
    test_cfg = ProjectConfig.from_dict(cfg_dict)

    bundle = prepare_bundle(project_dir, test_cfg)
    local_out = project_dir.resolve() / config.output_dir / "local_check"
    local_out.mkdir(parents=True, exist_ok=True)

    if bundle.kernel_type == "notebook":
        nb_data = json.loads(bundle.code_file_path.read_text(encoding="utf-8"))
        for idx, cell in enumerate(nb_data.get("cells", [])):
            if cell.get("cell_type") == "code":
                src = "".join(cell.get("source", []))
                filtered = "\n".join(
                    line
                    for line in src.splitlines()
                    if not line.lstrip().startswith(("!", "%"))
                )
                compile(filtered, f"{bundle.code_file_path.name}#cell-{idx}", "exec")
        return 0, local_out, bundle

    env = os.environ.copy()
    env["KRC_OUTPUT_DIR"] = str(local_out)
    # Same variable as on Kaggle, pointing at the local copy of the data.
    env["KRC_DATA_DIR"] = str(project_dir.resolve() / config.data_dir)
    proc = subprocess.run([sys.executable, "-u", str(bundle.code_file_path)], env=env)
    return proc.returncode, local_out, bundle


def submit_training_job(
    project_dir: Path,
    config: ProjectConfig,
    client: KaggleBackend,
    wait: bool = True,
    auto_pull: bool = True,
    poll_interval: float = 15.0,
    log_fn: Callable[[str], None] = print,
) -> tuple[RunRecord, DownloadResult | None]:
    """Bundle local code, launch execution on Kaggle GPU compute, and download output artifacts."""
    accel = _accelerator_label(config)
    out_dir = (project_dir.resolve() / config.output_dir).resolve()
    run_id = f"run__{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    started_iso = _utc_now_iso()
    run_t0 = time.monotonic()

    # 1. Bundle local code & push to Kaggle compute
    bundle = prepare_bundle(project_dir, config)
    for warn in bundle.warnings:
        log_fn(f"[Warning] {warn}")

    log_fn(
        f"[krun] Pushing project ({len(bundle.included_files)} file(s), "
        f"{format_size(bundle.archive_size_bytes)}) -> Kaggle Compute [{accel}]"
    )
    push_resp = client.push_kernel(bundle)

    resolved_ref = push_resp.ref or config.normalized_id()
    if "/" in resolved_ref:
        real_owner, real_slug = resolved_ref.split("/", 1)
        save_internal_state(
            project_dir,
            owner=real_owner,
            slug=real_slug,
            entrypoint=config.entrypoint,
            enable_gpu=config.enable_gpu,
            gpu_type=config.gpu_type,
            machine_shape=config.machine_shape,
            enable_tpu=config.enable_tpu,
        )

    record = RunRecord(
        run_id=run_id,
        kernel_slug=resolved_ref,
        entrypoint=config.entrypoint,
        accelerator=accel,
        status="queued",
        url=push_resp.url,
        version_number=push_resp.version_number,
        started_at=started_iso,
        output_dir=str(out_dir),
    )
    save_run_record(project_dir, record)

    ver_str = f" (v{push_resp.version_number})" if push_resp.version_number else ""
    log_fn(f"[krun] Job submitted{ver_str}: {push_resp.url}")

    if not wait:
        log_fn("[krun] Detached run active on Kaggle (`krun status` / `krun pull`).")
        return record, None

    # 2. Poll remote kernel status until completion
    final_status = watch_kernel_until_done(
        kernel_id=record.kernel_slug,
        client=client,
        poll_interval=poll_interval,
        log_fn=log_fn,
    )

    total_elapsed = round(time.monotonic() - run_t0, 1)
    record.status = final_status.status
    record.finished_at = _utc_now_iso()
    record.duration_seconds = total_elapsed
    record.failure_message = final_status.failure_message
    save_run_record(project_dir, record)

    # 3. Automatically pull trained weights, metrics, and clean logs
    dl_result: DownloadResult | None = None
    if auto_pull and final_status.status in {"complete", "error"}:
        log_fn(f"[krun] Pulling outputs into `{out_dir}`...")
        dl_result = client.download_outputs(record.kernel_slug, out_dir)
        record.downloaded_files = [
            str(p.relative_to(out_dir).as_posix()) if p.is_relative_to(out_dir) else str(p)
            for p in dl_result.downloaded_files
        ]
        gpu_detected = detect_gpu_name_from_logs(dl_result.log_text)
        if gpu_detected:
            record.gpu_name = gpu_detected
        save_run_record(project_dir, record)

    return record, dl_result


def watch_kernel_until_done(
    kernel_id: str,
    client: KaggleBackend,
    poll_interval: float = 15.0,
    log_fn: Callable[[str], None] = print,
) -> KernelStatus:
    """Poll Kaggle kernel status periodically until it finishes or fails."""
    start = time.monotonic()
    last_status = ""
    transient_errors = 0
    while True:
        try:
            status = client.get_status(kernel_id)
            transient_errors = 0
        except KaggleAuthError:
            raise
        except KaggleApiError as exc:
            # A network blip or a Kaggle 5xx/429 must not abort a multi-hour wait (the job keeps running).
            code = exc.status_code
            transient = code is None or code >= 500 or code == 429
            transient_errors += 1
            if not transient or transient_errors > MAX_TRANSIENT_ERRORS:
                raise
            log_fn(f"[krun] Status check failed ({exc}); retrying ({transient_errors}/{MAX_TRANSIENT_ERRORS})...")
            time.sleep(max(1.0, poll_interval))
            continue
        elapsed_total = time.monotonic() - start
        elapsed_min, elapsed_sec = divmod(int(elapsed_total), 60)
        stamp = f"{elapsed_min:02d}:{elapsed_sec:02d}"

        if status.status != last_status:
            log_fn(f"[krun] [{stamp}] Status -> {status.status.upper()}")
            last_status = status.status
        else:
            log_fn(f"[krun] [{stamp}] {status.status}...")

        if status.is_terminal:
            if status.failure_message:
                log_fn(f"[krun] Kaggle failure: {status.failure_message}")
            return status

        time.sleep(max(1.0, poll_interval))

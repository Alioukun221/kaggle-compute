"""Run lifecycle: waiting for a kernel and the local run history."""

from __future__ import annotations

import helpers  # noqa: F401  (adds src/ to sys.path)

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from krc.kaggle_client import DownloadResult, KernelStatus
from krc.runner import RunRecord, load_history, save_run_record, update_run_record


class RunnerTests(unittest.TestCase):
    def test_watch_survives_transient_errors_but_not_auth_or_4xx(self) -> None:
        from krc.kaggle_client import KaggleApiError, KaggleAuthError
        from krc.runner import watch_kernel_until_done

        class Flaky:
            def __init__(self, errors):
                self.errors = list(errors)

            def get_status(self, kernel_id):
                if self.errors:
                    raise self.errors.pop(0)
                return KernelStatus("complete", "COMPLETE")

        quiet = lambda _msg: None
        with patch("krc.runner.time.sleep"):
            # network blip (no status code) and a 503, then success
            flaky = Flaky([KaggleApiError("Unable to reach Kaggle"), KaggleApiError("HTTP 503", status_code=503)])
            self.assertEqual(watch_kernel_until_done("a/b", flaky, poll_interval=0, log_fn=quiet).status, "complete")
            # a client error or an auth error is raised immediately
            with self.assertRaises(KaggleApiError):
                watch_kernel_until_done("a/b", Flaky([KaggleApiError("HTTP 404", status_code=404)]), poll_interval=0, log_fn=quiet)
            with self.assertRaises(KaggleAuthError):
                watch_kernel_until_done("a/b", Flaky([KaggleAuthError("expired", status_code=401)]), poll_interval=0, log_fn=quiet)
            # too many consecutive failures gives up
            with self.assertRaises(KaggleApiError):
                watch_kernel_until_done("a/b", Flaky([KaggleApiError("down")] * 10), poll_interval=0, log_fn=quiet)

    def test_update_run_record_after_detached_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp)
            save_run_record(
                proj,
                RunRecord(
                    run_id="run__1",
                    kernel_slug="alice/my-kernel",
                    entrypoint="sweep.py",
                    accelerator="GPU:2xT4",
                    status="queued",
                    url="https://www.kaggle.com/code/alice/my-kernel",
                    started_at="2026-12-10T13:57:28Z",
                ),
            )
            out = proj / "outputs"
            (out / "report").mkdir(parents=True)
            weights = out / "report" / "a.csv"
            weights.write_text("x", encoding="utf-8")
            dl = DownloadResult(
                output_dir=out,
                downloaded_files=[weights],
                log_text="[krun] Detected GPU : 0, Tesla T4, 15360 MiB",
                raw_log_text=(
                    "[krun] Finished in 5069.6s (exit_code=0, 45 output file(s))\n"
                    "[krun] Finished at 2026-12-10T15:22:10Z\n"
                ),
            )

            self.assertIsNone(update_run_record(proj, "bob/other", status=KernelStatus("complete", "COMPLETE")))
            rec = update_run_record(
                proj,
                "alice/my-kernel",
                status=KernelStatus("complete", "COMPLETE"),
                download=dl,
            )
            self.assertIsNotNone(rec)
            saved = load_history(proj)[0]
            self.assertEqual(saved.status, "complete")
            self.assertEqual(saved.finished_at, "2026-12-10T15:22:10Z")
            self.assertEqual(saved.duration_seconds, 5069.6)
            self.assertEqual(saved.downloaded_files, ["report/a.csv"])
            self.assertIn("T4", saved.gpu_name)


if __name__ == "__main__":
    unittest.main()

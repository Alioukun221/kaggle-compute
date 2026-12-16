"""`krun data push`: publishing a data folder as a Kaggle Dataset."""

from __future__ import annotations

import helpers  # noqa: F401  (adds src/ to sys.path)

import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch



class DatasetTests(unittest.TestCase):
    def test_publish_dataset_create_then_version(self) -> None:
        from krc import datasets as ds
        from krc.config import KaggleCredentials
        from krc.kaggle_client import KaggleApiError

        calls: list[list[str]] = []
        state = {"exists": False}

        def fake_run(binary, args, env):
            calls.append(args)
            if args[:2] == ["datasets", "status"]:
                return (0, "ready") if state["exists"] else (1, "404 Not Found")
            state["exists"] = True
            return 0, "Your private Dataset is being created."

        creds = KaggleCredentials(username="alice", key="KGAT_" + "a" * 32, is_bearer=True)
        with tempfile.TemporaryDirectory() as tmp, patch.object(ds, "_run_kaggle", side_effect=fake_run):
            folder = Path(tmp) / "mydata"
            folder.mkdir()
            (folder / "train.npy").write_bytes(b"123")
            (folder / "sub").mkdir()
            (folder / "sub" / "x.txt").write_text("x", encoding="utf-8")

            res = ds.publish_dataset(folder, "alice/my-data", creds=creds, kaggle_bin="kaggle", wait_seconds=1, poll_seconds=0)
            self.assertTrue(res.created)
            self.assertTrue(res.ready)
            self.assertEqual(res.nested_dirs, ["sub"])
            self.assertEqual(calls[1][:2], ["datasets", "create"])
            meta = json.loads((folder / "dataset-metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["id"], "alice/my-data")

            calls.clear()
            res = ds.publish_dataset(folder, "alice/my-data", message="v2", creds=creds, kaggle_bin="kaggle", wait_seconds=1, poll_seconds=0)
            self.assertFalse(res.created)
            self.assertEqual(calls[1][:2], ["datasets", "version"])
            self.assertIn("v2", calls[1])

            with self.assertRaises(KaggleApiError):  # slug too short / not a valid slug
                ds.publish_dataset(folder, "alice/ab", creds=creds, kaggle_bin="kaggle")
            (folder / "dataset-metadata.json").write_text('{"id": "alice/other-data"}', encoding="utf-8")
            with self.assertRaises(KaggleApiError):  # metadata id differs from the requested name
                ds.publish_dataset(folder, "alice/my-data", creds=creds, kaggle_bin="kaggle")

        env = ds.credentials_env(creds)
        self.assertEqual(env["KAGGLE_API_TOKEN"], creds.key)

    def test_broken_kaggle_install_gives_a_clear_error(self) -> None:
        from krc import datasets as ds
        from krc.config import KaggleCredentials
        from krc.kaggle_client import KaggleApiError

        creds = KaggleCredentials(username="alice", key="KGAT_" + "a" * 32, is_bearer=True)
        broken = (1, "Traceback (most recent call last):\nModuleNotFoundError: No module named 'six'")
        with tempfile.TemporaryDirectory() as tmp, patch.object(ds, "_run_kaggle", return_value=broken):
            (Path(tmp) / "train.npy").write_bytes(b"1")
            with self.assertRaises(KaggleApiError) as ctx:
                ds.publish_dataset(Path(tmp), "alice/my-data", creds=creds, kaggle_bin="kaggle")
        self.assertIn("pip install six", str(ctx.exception))
        self.assertIn("No module named 'six'", str(ctx.exception))

    def test_data_push_message_depends_on_krc_json(self) -> None:
        import contextlib

        from krc.cli import main as cli_main
        from krc.config import KaggleCredentials
        from krc.datasets import PublishResult

        creds = KaggleCredentials(username="alice", key="secretkey12345")
        result = PublishResult(ref="alice/my-data", created=True, url="https://www.kaggle.com/datasets/alice/my-data", ready=True)

        def run(datasets):
            with tempfile.TemporaryDirectory() as tmp:
                proj = Path(tmp)
                (proj / "data").mkdir()
                (proj / "data" / "x.npy").write_bytes(b"1")
                (proj / "krc.json").write_text(json.dumps({"kernel_slug": "alice/demo", "datasets": datasets}), encoding="utf-8")
                buf = io.StringIO()
                with patch("krc.cli.load_credentials", return_value=creds), patch("krc.cli.publish_dataset", return_value=result):
                    with contextlib.redirect_stdout(buf):
                        rc = cli_main(["data", "push", "-p", str(proj), "--name", "alice/my-data"])
                self.assertEqual(rc, 0)
                return buf.getvalue()

        self.assertIn("Next: add", run([]))
        out = run(["alice/my-data"])
        self.assertNotIn("Next: add", out)
        self.assertIn("KRC_DATA_DIR", out)


if __name__ == "__main__":
    unittest.main()

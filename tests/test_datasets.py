"""`krun data push`: publishing a data folder as a Kaggle Dataset."""

from __future__ import annotations

import helpers  # noqa: F401  (adds src/ to sys.path)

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


if __name__ == "__main__":
    unittest.main()

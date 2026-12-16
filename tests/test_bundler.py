"""Project bundling: files, limits, secrets, data folder, local smoke test."""

from __future__ import annotations

import helpers  # noqa: F401  (adds src/ to sys.path)

import json
import os
from pathlib import Path
import tempfile
import unittest

from krc.bundler import BundleError, prepare_bundle
from krc.config import ProjectConfig
from krc.runner import run_local_smoke_test


class BundlerTests(unittest.TestCase):
    def test_multifile_bundler_and_local_smoke_execution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp)
            (proj / "src").mkdir()
            (proj / "configs").mkdir()
            (proj / "outputs").mkdir()

            # Fichier lourd ignoré automatiquement (.pt)
            (proj / "old_weights.pt").write_bytes(b"SHOULD_BE_EXCLUDED")

            (proj / "src" / "net.py").write_text(
                "def compute_score(x: int) -> int:\n    return x * 3\n",
                encoding="utf-8",
            )
            (proj / "configs" / "hparams.json").write_text(
                '{"factor": 7}',
                encoding="utf-8",
            )
            (proj / "train.py").write_text(
                "import argparse, json\n"
                "from pathlib import Path\n"
                "from src.net import compute_score\n"
                "parser = argparse.ArgumentParser()\n"
                "parser.add_argument('--epochs', type=int, default=2)\n"
                "args = parser.parse_args()\n"
                "cfg = json.loads(Path('configs/hparams.json').read_text(encoding='utf-8'))\n"
                "val = compute_score(cfg['factor']) + args.epochs\n"
                "Path('checkpoints').mkdir(exist_ok=True)\n"
                "Path('checkpoints/result.json').write_text(json.dumps({'score': val}), encoding='utf-8')\n",
                encoding="utf-8",
            )

            cfg = ProjectConfig(
                kernel_slug="alice/test-bundle",
                title="Test Bundle",
                entrypoint="train.py",
                args=["--epochs", "4"],
            )
            code, local_out, bundle = run_local_smoke_test(proj, cfg)
            self.assertEqual(code, 0)
            self.assertIn("src/net.py", bundle.included_files)
            self.assertIn("configs/hparams.json", bundle.included_files)
            self.assertNotIn("old_weights.pt", bundle.included_files)

            # Le nouveau fichier checkpoints/result.json doit avoir été synchronisé dans les outputs,
            # mais PAS les fichiers sources d'entrée (train.py, src/net.py) !
            res_file = local_out / "checkpoints" / "result.json"
            self.assertTrue(res_file.exists())
            self.assertEqual(json.loads(res_file.read_text(encoding="utf-8"))["score"], 25)
            self.assertFalse((local_out / "train.py").exists())

    def test_notebook_bundler_injects_bootstrap_cell(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp)
            (proj / "utils.py").write_text("MAGIC = 42\n", encoding="utf-8")
            nb = {
                "cells": [
                    {
                        "cell_type": "code",
                        "execution_count": None,
                        "metadata": {},
                        "outputs": [],
                        "source": ["from utils import MAGIC\n", "print(MAGIC)\n"],
                    }
                ],
                "metadata": {},
                "nbformat": 4,
                "nbformat_minor": 5,
            }
            (proj / "exp.ipynb").write_text(json.dumps(nb), encoding="utf-8")

            cfg = ProjectConfig(kernel_slug="alice/nb-exp", title="Nb Exp", entrypoint="exp.ipynb")
            code, _, bundle = run_local_smoke_test(proj, cfg)
            self.assertEqual(code, 0)
            self.assertEqual(bundle.kernel_type, "notebook")
            staged_nb = json.loads(bundle.code_file_path.read_text(encoding="utf-8"))
            self.assertEqual(len(staged_nb["cells"]), 2)
            self.assertIn("krc-bootstrap", staged_nb["cells"][0]["metadata"]["tags"])

    def test_missing_entrypoint_raises_bundle_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = ProjectConfig(kernel_slug="alice/missing", title="Missing", entrypoint="nope.py")
            with self.assertRaises(BundleError):
                prepare_bundle(Path(tmp), cfg)

    def test_bundle_over_kaggle_source_limit_is_rejected_locally(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp)
            (proj / "train.py").write_text("print('hi')\n", encoding="utf-8")
            (proj / "data.dat").write_bytes(os.urandom(900 * 1000))  # incompressible, > 750 KB
            cfg = ProjectConfig.from_dict({"kernel_slug": "alice/demo", "entrypoint": "train.py"})
            with self.assertRaises(BundleError) as ctx:
                prepare_bundle(proj, cfg)
            self.assertIn("1 MB", str(ctx.exception))
            self.assertIn("Dataset", str(ctx.exception))

            (proj / "data.dat").write_bytes(os.urandom(300 * 1000))  # fits
            bundle = prepare_bundle(proj, cfg)
            self.assertLess(bundle.code_file_path.stat().st_size, 1024 * 1024)

    def test_data_dir_env_and_bundle_exclusion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp)
            (proj / "data").mkdir()
            (proj / "data" / "train.dat").write_bytes(os.urandom(900 * 1000))  # would exceed the bundle limit
            (proj / "train.py").write_text(
                "import os, pathlib\n"
                "out = pathlib.Path(os.environ['KRC_OUTPUT_DIR'])\n"
                "(out / 'data_dir.txt').write_text(os.environ.get('KRC_DATA_DIR', ''))\n",
                encoding="utf-8",
            )
            # With a Kaggle Dataset configured, the local data folder is not bundled...
            cfg = ProjectConfig.from_dict(
                {"kernel_slug": "alice/demo", "entrypoint": "train.py", "datasets": ["alice/my-data"], "data_dir": "data"}
            )
            bundle = prepare_bundle(proj, cfg)
            self.assertNotIn("data/train.dat", bundle.included_files)
            runner_src = bundle.code_file_path.read_text(encoding="utf-8")
            self.assertIn("'datasets': ['alice/my-data']", runner_src)
            self.assertIn("KRC_DATA_DIR", runner_src)

            # ...and a local check exposes the same variable, pointing at the local copy.
            code, local_out, _ = run_local_smoke_test(project_dir=proj, config=cfg)
            self.assertEqual(code, 0)
            self.assertEqual(
                Path((local_out / "data_dir.txt").read_text(encoding="utf-8")).resolve(), (proj / "data").resolve()
            )

    def test_secret_files_are_never_bundled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp)
            (proj / "train.py").write_text("print('hi')\n", encoding="utf-8")
            (proj / "util.py").write_text("X = 1\n", encoding="utf-8")
            for name in (".env", ".env.local", "key.pem", "kaggle.json", "id_rsa", ".netrc"):
                (proj / name).write_text("SECRET=1\n", encoding="utf-8")
            # An old krc.json whose own `exclude` list predates the secret rules still protects them.
            cfg = ProjectConfig.from_dict({"kernel_slug": "alice/demo", "entrypoint": "train.py", "exclude": ["__pycache__"]})
            bundle = prepare_bundle(proj, cfg)
            self.assertEqual(sorted(bundle.included_files), ["train.py", "util.py"])


if __name__ == "__main__":
    unittest.main()

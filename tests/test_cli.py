"""End-to-end CLI flows against the mock Kaggle API."""

from __future__ import annotations

import helpers  # noqa: F401  (adds src/ to sys.path)
from helpers import MockKaggleTransport

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from krc.cli import main as cli_main
from krc.runner import load_history


class CliTests(unittest.TestCase):
    def test_end_to_end_cli_with_mock_kaggle_server(self) -> None:
        transport = MockKaggleTransport()

        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp) / "cifar_project"
            proj.mkdir()
            kcfg_dir = Path(tmp) / "kaggle_home"

            (proj / "train.py").write_text("print('Hello Kaggle GPU!')\n", encoding="utf-8")

            old_env = {
                "KAGGLE_CONFIG_DIR": os.environ.get("KAGGLE_CONFIG_DIR"),
                "KAGGLE_API_BASE_URL": os.environ.get("KAGGLE_API_BASE_URL"),
            }
            os.environ["KAGGLE_CONFIG_DIR"] = str(kcfg_dir)
            os.environ["KAGGLE_API_BASE_URL"] = "https://mock.kaggle.local/api/v1"
            try:
                with patch("urllib.request.urlopen", side_effect=transport.urlopen):
                    # 1. Auth
                    rc = cli_main(["auth", "--username", "alice", "--key", "secretkey12345", "--online"])
                    self.assertEqual(rc, 0)

                    # 2. Init
                    rc = cli_main(["init", "-p", str(proj), "--slug", "cnn-cifar10"])
                    self.assertEqual(rc, 0)
                    self.assertTrue((proj / "krc.json").exists())

                    # 3. Run complet (push -> running -> complete -> auto-pull des poids + logs)
                    rc = cli_main(["run", "-p", str(proj), "--poll-interval", "0.01", "--", "--lr", "0.001"])
                    self.assertEqual(rc, 0)

                # Vérifie le payload envoyé à Kaggle
                self.assertIsNotNone(transport.last_push_payload)
                assert transport.last_push_payload is not None
                self.assertTrue(transport.last_push_payload["enableGpu"])
                self.assertEqual(transport.last_push_payload["kernelType"], "script")

                # Vérifie les fichiers téléchargés automatiquement à la fin de l'entraînement
                weights_file = proj / "outputs" / "checkpoints" / "best_model.pt"
                metrics_file = proj / "outputs" / "metrics.json"
                log_file = proj / "outputs" / "cnn-cifar10.log"
                self.assertTrue(weights_file.exists())
                self.assertEqual(weights_file.read_bytes(), b"MOCK_PYTORCH_WEIGHTS_V1")
                self.assertTrue(metrics_file.exists())
                self.assertTrue(log_file.exists())
                saved_log_content = log_file.read_text(encoding="utf-8")
                self.assertIn("Tesla P100", saved_log_content)
                self.assertNotIn("NbConvertApp", saved_log_content)
                self.assertNotIn("mistune.py", saved_log_content)
                self.assertNotIn("SyntaxWarning", saved_log_content)

                # Vérifie l'historique des runs
                history = load_history(proj)
                self.assertEqual(len(history), 1)
                self.assertEqual(history[0].status, "complete")
                self.assertIn("checkpoints/best_model.pt", history[0].downloaded_files)
            finally:
                for k, v in old_env.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v

    def test_zero_config_run_without_krc_json_or_username(self) -> None:
        """L'étudiant a juste train.py + un token KGAT_... (ni krc.json, ni pseudo saisi)."""
        transport = MockKaggleTransport()

        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp) / "tp_deep_learning"
            proj.mkdir()
            kcfg_dir = Path(tmp) / "kaggle_zero"
            (proj / "train.py").write_text("print('Training CNN...')\n", encoding="utf-8")

            old_env = {
                "KAGGLE_CONFIG_DIR": os.environ.get("KAGGLE_CONFIG_DIR"),
                "KAGGLE_API_BASE_URL": os.environ.get("KAGGLE_API_BASE_URL"),
                "KAGGLE_USERNAME": os.environ.pop("KAGGLE_USERNAME", None),
            }
            os.environ["KAGGLE_CONFIG_DIR"] = str(kcfg_dir)
            os.environ["KAGGLE_API_BASE_URL"] = "https://mock.kaggle.local/api/v1"
            try:
                with patch("urllib.request.urlopen", side_effect=transport.urlopen):
                    # 1. Seulement le token KGAT (aucun --username, aucun krc init !)
                    rc = cli_main(["auth", "--token", "KGAT_99887766554433221100"])
                    self.assertEqual(rc, 0)

                    # 2. Lancement direct en 1 commande sans krc.json
                    rc = cli_main(["run", "train.py", "-p", str(proj), "--poll-interval", "0.01"])
                    self.assertEqual(rc, 0)

                # Aucun krc.json n'a pollué le dossier
                self.assertFalse((proj / "krc.json").exists())

                # L'historique et les outputs téléchargés sont bien présents
                history = load_history(proj)
                self.assertEqual(len(history), 1)
                self.assertEqual(history[0].status, "complete")
                self.assertEqual(history[0].gpu_name, "Tesla P100-PCIE-16GB")
                self.assertTrue((proj / "outputs" / "checkpoints" / "best_model.pt").exists())
                self.assertTrue((proj / "outputs" / "metrics.json").exists())
            finally:
                for k, v in old_env.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v

    def test_revoked_token_returns_exit_code_3(self) -> None:
        transport = MockKaggleTransport()
        with tempfile.TemporaryDirectory() as tmp:
            kcfg_dir = Path(tmp) / "kaggle_revoked"
            old_env = {
                "KAGGLE_CONFIG_DIR": os.environ.get("KAGGLE_CONFIG_DIR"),
                "KAGGLE_API_BASE_URL": os.environ.get("KAGGLE_API_BASE_URL"),
                "KAGGLE_API_TOKEN": os.environ.get("KAGGLE_API_TOKEN"),
            }
            os.environ["KAGGLE_CONFIG_DIR"] = str(kcfg_dir)
            os.environ["KAGGLE_API_BASE_URL"] = "https://mock.kaggle.local/api/v1"
            os.environ["KAGGLE_API_TOKEN"] = "KGAT_REVOKED_TOKEN"
            try:
                with patch("urllib.request.urlopen", side_effect=transport.urlopen):
                    rc = cli_main(["auth", "--online"])
                    self.assertEqual(rc, 3)
            finally:
                for k, v in old_env.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v

    def test_cli_gpu_model_selection_shorthand_and_script_args(self) -> None:
        """Teste `run --gpu P100 train.py`, `--gpu T4 train.py --epochs 10`, `--gpu train.py` et raccourci sans `run`."""
        transport = MockKaggleTransport()
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp) / "gpu_select_demo"
            proj.mkdir()
            kcfg_dir = Path(tmp) / "kaggle_gpu_cfg"
            (proj / "train.py").write_text("print('GPU training')\n", encoding="utf-8")

            old_env = {
                "KAGGLE_CONFIG_DIR": os.environ.get("KAGGLE_CONFIG_DIR"),
                "KAGGLE_API_BASE_URL": os.environ.get("KAGGLE_API_BASE_URL"),
                "KAGGLE_API_TOKEN": os.environ.get("KAGGLE_API_TOKEN"),
                "KAGGLE_USERNAME": os.environ.get("KAGGLE_USERNAME"),
            }
            os.environ["KAGGLE_CONFIG_DIR"] = str(kcfg_dir)
            os.environ["KAGGLE_API_BASE_URL"] = "https://mock.kaggle.local/api/v1"
            os.environ["KAGGLE_API_TOKEN"] = "KGAT_VALID_TEST_TOKEN_123456"
            os.environ["KAGGLE_USERNAME"] = "alice"
            try:
                with patch("urllib.request.urlopen", side_effect=transport.urlopen):
                    # 1. `krun run --gpu P100 train.py`
                    rc = cli_main(
                        ["run", "--gpu", "P100", "-p", str(proj), "--no-wait", "train.py"]
                    )
                    self.assertEqual(rc, 0)
                    assert transport.last_push_payload is not None
                    self.assertTrue(transport.last_push_payload["enableGpu"])
                    # P100 retired: falls back to 2xT4
                    self.assertEqual(transport.last_push_payload.get("machineShape"), "NvidiaTeslaT4")
                    self.assertEqual(load_history(proj)[0].accelerator, "GPU:2xT4")

                    # 2. `krun run --gpu 2xT4 train.py --epochs 15 --lr 3e-4` (machineShape NvidiaTeslaT4 + args directs)
                    rc = cli_main(
                        [
                            "run",
                            "--gpu",
                            "2xT4",
                            "-p",
                            str(proj),
                            "--no-wait",
                            "train.py",
                            "--epochs",
                            "15",
                            "--lr",
                            "3e-4",
                        ]
                    )
                    self.assertEqual(rc, 0)
                    self.assertTrue(transport.last_push_payload["enableGpu"])
                    self.assertEqual(transport.last_push_payload.get("machineShape"), "NvidiaTeslaT4")
                    self.assertIn("'--epochs', '15', '--lr', '3e-4'", transport.last_push_payload["text"])
                    self.assertEqual(load_history(proj)[0].accelerator, "GPU:2xT4")

                    # 3. `krun run --gpu train.py` (`--gpu` sans modèle juste avant `train.py`)
                    rc = cli_main(
                        ["run", "-p", str(proj), "--no-wait", "--gpu", "train.py"]
                    )
                    self.assertEqual(rc, 0)
                    self.assertTrue(transport.last_push_payload["enableGpu"])

                    # 4. Raccourci direct sans sous-commande `run` : `krun --gpu T4 train.py`
                    rc = cli_main(
                        ["--gpu", "T4", "-p", str(proj), "--no-wait", "train.py"]
                    )
                    self.assertEqual(rc, 0)
                    self.assertEqual(transport.last_push_payload.get("machineShape"), "NvidiaTeslaT4")
                    self.assertEqual(load_history(proj)[0].accelerator, "GPU:2xT4")

                    # 5. GPU non gratuit / inexistant sur Kaggle free tier (ex: A100, L4, RTX9999) -> code retour 2
                    for unsupported in ("A100", "L4", "RTX9999"):
                        rc_bad = cli_main(
                            ["run", "--gpu", unsupported, "-p", str(proj), "train.py"]
                        )
                        self.assertEqual(rc_bad, 2)
            finally:
                for k, v in old_env.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v


if __name__ == "__main__":
    unittest.main()

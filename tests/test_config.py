"""Credentials and configuration."""

from __future__ import annotations

import helpers  # noqa: F401  (adds src/ to sys.path)

import os
from pathlib import Path
import stat
import tempfile
import unittest

from krc.cli import main as cli_main
from krc.config import (
    import_credentials_file,
    load_credentials,
    save_access_token,
    save_credentials,
)


class ConfigTests(unittest.TestCase):
    def test_credentials_save_import_and_permissions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            kdir = tmp_path / "kaggle_cfg"
            saved = save_credentials("etudiant_dl", "abcdef1234567890", config_dir=kdir)
            mode = stat.S_IMODE(saved.stat().st_mode)
            if os.name == "posix":
                self.assertEqual(mode, 0o600)

            old_env = {k: os.environ.pop(k, None) for k in ("KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN")}
            try:
                creds = load_credentials(config_dir=kdir)
                self.assertEqual(creds.username, "etudiant_dl")
                self.assertEqual(creds.key, "abcdef1234567890")

                # Test import depuis un fichier externe
                dl_file = tmp_path / "downloaded_kaggle.json"
                dl_file.write_text('{"username": "bob", "key": "xyz987654321"}', encoding="utf-8")
                target, imported = import_credentials_file(dl_file, config_dir=tmp_path / "kdir2")
                self.assertTrue(target.exists())
                self.assertEqual(imported.username, "bob")
                # Test du nouveau format Kaggle 2025/2026+ : ~/.kaggle/access_token (KGAT_...)
                kdir_kgat = tmp_path / "kdir_kgat"
                tok_file = save_access_token(
                    "KGAT_00112233445566778899aabbccddeeff",
                    username="aliou_dl",
                    config_dir=kdir_kgat,
                )
                self.assertTrue(tok_file.exists())
                kgat_creds = load_credentials(config_dir=kdir_kgat)
                self.assertTrue(kgat_creds.is_bearer)
                self.assertEqual(kgat_creds.username, "aliou_dl")
                self.assertTrue(kgat_creds.key.startswith("KGAT_"))

                # Test déconnexion propre (`krc auth --logout`)
                rc_logout = cli_main(["auth", "--logout", "--config-dir", str(kdir_kgat)])
                self.assertEqual(rc_logout, 0)
                self.assertFalse(tok_file.exists())
            finally:
                for k, v in old_env.items():
                    if v is not None:
                        os.environ[k] = v


if __name__ == "__main__":
    unittest.main()

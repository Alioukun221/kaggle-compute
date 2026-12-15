"""Suite complète de tests unitaires et d'intégration (avec serveur HTTP mock Kaggle API v1)."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest
from unittest.mock import patch
import urllib.error
import urllib.parse
import urllib.request

# Permet d'exécuter les tests directement sans installation préalable
ROOT_SRC = Path(__file__).resolve().parents[1] / "src"
if str(ROOT_SRC) not in sys.path:
    sys.path.insert(0, str(ROOT_SRC))

from krc.bundler import BundleError, prepare_bundle
from krc.cli import main as cli_main
from krc.config import (
    ProjectConfig,
    import_credentials_file,
    load_credentials,
    save_access_token,
    save_credentials,
    slugify_kaggle,
)
from krc.kaggle_client import RestKaggleClient, normalize_kernel_status
from krc.results import collect_student_artifacts, detect_gpu_name_from_logs
from krc.runner import RunRecord, load_history, run_local_smoke_test, save_run_record, update_run_record
from krc.kaggle_client import DownloadResult, KernelStatus


class _FakeHttpResponse:
    def __init__(self, body: bytes, status: int = 200) -> None:
        self._buf = io.BytesIO(body)
        self.status = status

    def read(self, size: int = -1) -> bytes:
        return self._buf.read(size)

    def __enter__(self) -> "_FakeHttpResponse":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None


class _MockKaggleTransport:
    def __init__(self) -> None:
        self.exists = False
        self.status_calls = 0
        self.last_push_payload: dict | None = None
        self.auth_headers: list[str] = []

    def urlopen(self, req: urllib.request.Request | str, timeout: float = 60.0) -> _FakeHttpResponse:
        if isinstance(req, str):
            url = req
            method = "GET"
            body_bytes = b""
            auth = ""
        else:
            url = req.full_url
            method = req.get_method()
            body_bytes = req.data or b""
            auth = req.headers.get("Authorization", "")

        self.auth_headers.append(auth)
        if "REVOKED" in auth:
            raise urllib.error.HTTPError(
                url, 401, "Unauthorized", hdrs=None, fp=io.BytesIO(b'{"message":"Invalid token"}')  # type: ignore[arg-type]
            )
        parsed = urllib.parse.urlparse(url)

        rpc = parsed.path.removeprefix("/api/v1/") if method == "POST" else ""
        req_json = json.loads(body_bytes.decode("utf-8")) if body_bytes else {}

        if rpc == "kernels.KernelsApiService/ListKernels":
            assert req_json.get("group") == "PROFILE", req_json
            return _FakeHttpResponse(json.dumps({"kernels": [{"ref": "alice/demo"}]}).encode("utf-8"))

        if rpc == "kernels.KernelsApiService/GetKernelSessionStatus":
            if req_json.get("userName") != "alice":
                raise urllib.error.HTTPError(
                    url, 403, "Forbidden", hdrs=None, fp=io.BytesIO(b"{\"message\":\"Permission 'users.get' was denied\"}")  # type: ignore[arg-type]
                )
            if not self.exists:
                raise urllib.error.HTTPError(
                    url, 404, "Not Found", hdrs=None, fp=io.BytesIO(b'{"message":"Notebook not found"}')  # type: ignore[arg-type]
                )
            self.status_calls += 1
            status = "running" if self.status_calls == 1 else "complete"
            return _FakeHttpResponse(
                json.dumps({"status": status, "failureMessage": ""}).encode("utf-8")
            )

        if rpc == "kernels.KernelsApiService/SaveKernel":
            self.last_push_payload = json.loads(body_bytes.decode("utf-8"))
            self.exists = True
            return _FakeHttpResponse(
                json.dumps(
                    {
                        "ref": "/code/alice/cnn-cifar10",
                        "url": "https://www.kaggle.com/code/alice/cnn-cifar10",
                        "versionNumber": 1,
                    }
                ).encode("utf-8")
            )

        if rpc == "kernels.KernelsApiService/ListKernelSessionOutput":
            return _FakeHttpResponse(
                json.dumps(
                    {
                        "files": [
                            {
                                "fileName": "checkpoints/best_model.pt",
                                "url": "https://storage.kaggle.mock/download/best_model.pt",
                            },
                            {
                                "fileName": "metrics.json",
                                "url": "https://storage.kaggle.mock/download/metrics.json",
                            },
                        ],
                        "log": json.dumps(
                            [
                                {"stream_name": "stdout", "data": "[krun] Detected GPU : 0, Tesla P100-PCIE-16GB, 16384 MiB\n"},
                                {"stream_name": "stdout", "data": "Epoch 1/5 - loss: 0.142 - acc: 0.961\n"},
                                {
                                    "stream_name": "stderr",
                                    "data": (
                                        "/usr/local/lib/python3.13/dist-packages/mistune.py:435: "
                                        "SyntaxWarning: invalid escape sequence '\\|'\n"
                                        "  cells[i][c] = re.sub('\\\\\\\\\\|', '|', cell)\n"
                                        "/usr/local/lib/python3.13/dist-packages/nbconvert/filters/filter_links.py:36: "
                                        "SyntaxWarning: invalid escape sequence '\\_'\n"
                                        "  text = re.sub(r'_', '\\_', text) # Escape underscores in display text\n"
                                        "[NbConvertApp] Converting notebook __script__.ipynb to html\n"
                                        "[NbConvertApp] Writing 301691 bytes to __results__.html\n"
                                    ),
                                },
                            ]
                        ),
                    }
                ).encode("utf-8")
            )

        if method == "GET" and parsed.path == "/download/best_model.pt":
            return _FakeHttpResponse(b"MOCK_PYTORCH_WEIGHTS_V1")

        if method == "GET" and parsed.path == "/download/metrics.json":
            return _FakeHttpResponse(json.dumps({"val_acc": 0.961, "epochs": 5}).encode("utf-8"))

        raise AssertionError(f"Route mock non gérée : {method} {url}")


class KaggleRemoteConnectorTests(unittest.TestCase):
    def test_slugify_and_status_normalization(self) -> None:
        self.assertEqual(slugify_kaggle("Mon Projet DL 2026!"), "mon-projet-dl-2026")
        self.assertEqual(normalize_kernel_status("KernelWorkerStatus.COMPLETE"), "complete")
        self.assertEqual(normalize_kernel_status("queued"), "queued")
        self.assertEqual(normalize_kernel_status("RUNNING"), "running")
        self.assertEqual(normalize_kernel_status("error"), "error")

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

    def test_download_outputs_follows_next_page_token(self) -> None:
        from krc.config import KaggleCredentials

        pages = {
            "": {"files": [{"fileName": "a.txt", "url": "https://s.mock/a"}], "nextPageToken": "T2"},
            "T2": {
                "files": [{"fileName": "a.txt", "url": "https://s.mock/a"}, {"fileName": "sub/b.txt", "url": "https://s.mock/b"}],
                "nextPageToken": "T3",
            },
            "T3": {"files": [{"fileName": "c.txt", "url": "https://s.mock/c"}]},
        }

        def fake_urlopen(req, timeout=60.0):
            parsed = urllib.parse.urlparse(req.full_url)
            if parsed.path.endswith("/ListKernelSessionOutput"):
                token = json.loads(req.data).get("pageToken", "")
                return _FakeHttpResponse(json.dumps(pages[token]).encode("utf-8"))
            return _FakeHttpResponse(parsed.path.encode("utf-8"))

        client = RestKaggleClient(KaggleCredentials(username="alice", key="secretkey12345"), base_url="https://mock/v1")
        with tempfile.TemporaryDirectory() as tmp, patch("urllib.request.urlopen", side_effect=fake_urlopen):
            res = client.download_outputs("alice/proj", Path(tmp))
            names = sorted(p.relative_to(Path(tmp).resolve()).as_posix() for p in res.downloaded_files)
        self.assertEqual(names, ["a.txt", "c.txt", "sub/b.txt"])

    def test_rpc_requests_use_official_route_without_fallback(self) -> None:
        from krc.config import KaggleCredentials
        from krc.kaggle_client import KaggleApiError, KaggleAuthError

        calls: list[tuple[str, str, dict]] = []

        def make(code=None, body_code=None):
            def fake_urlopen(req, timeout=60.0):
                calls.append((req.get_method(), req.full_url, json.loads(req.data)))
                if code:
                    raise urllib.error.HTTPError(req.full_url, code, "x", {}, io.BytesIO(b'{"message":"nope"}'))
                if body_code:
                    return _FakeHttpResponse(json.dumps({"code": body_code, "message": "denied"}).encode("utf-8"))
                return _FakeHttpResponse(json.dumps({"status": "COMPLETE"}).encode("utf-8"))
            return fake_urlopen

        creds = KaggleCredentials(username="alice", key="secretkey12345")
        with patch("urllib.request.urlopen", side_effect=make()):
            self.assertEqual(RestKaggleClient(creds).get_status("alice/proj").status, "complete")
        self.assertEqual(
            calls,
            [("POST", "https://api.kaggle.com/v1/kernels.KernelsApiService/GetKernelSessionStatus",
              {"userName": "alice", "kernelSlug": "proj"})],
        )

        # Errors are raised as-is: no legacy fallback, a single request each time.
        for code, exc_type in ((401, KaggleAuthError), (404, KaggleApiError), (501, KaggleApiError)):
            calls.clear()
            with patch("urllib.request.urlopen", side_effect=make(code=code)):
                with self.assertRaises(exc_type):
                    RestKaggleClient(creds).get_status("alice/proj")
            self.assertEqual(len(calls), 1)

        # Failures reported inside a 200 body are errors too.
        with patch("urllib.request.urlopen", side_effect=make(body_code=403)):
            with self.assertRaises(KaggleApiError):
                RestKaggleClient(creds).get_status("alice/proj")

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

    def test_kernel_exists_and_409_safety_net(self) -> None:
        from krc.config import KaggleCredentials
        from krc.kaggle_client import PushResponse

        def http_error(req, code, message):
            body = json.dumps({"code": code, "message": message}).encode("utf-8")
            return urllib.error.HTTPError(req.full_url, code, "x", {}, io.BytesIO(body))

        state = {"pushes": []}

        def fake_urlopen(req, timeout=60.0):
            method = req.full_url.rsplit("/", 1)[-1]
            body = json.loads(req.data)
            if method == "GetKernelSessionStatus":
                if body["kernelSlug"] == "draft":
                    raise http_error(req, 404, "No runs found for this kernel.")
                if body["kernelSlug"] == "ready":
                    return _FakeHttpResponse(json.dumps({"status": "COMPLETE"}).encode("utf-8"))
                raise http_error(req, 403, "Permission 'kernels.get' was denied")
            if method == "SaveKernel":
                state["pushes"].append(body)
                if "slug" not in body:  # treated as new but the title is taken
                    raise http_error(req, 409, 'The requested title "Demo" is already in use by a notebook.')
                return _FakeHttpResponse(json.dumps({"ref": "alice/demo", "versionNumber": 2}).encode("utf-8"))
            raise AssertionError(method)

        client = RestKaggleClient(KaggleCredentials(username="alice", key="secretkey12345"), base_url="https://mock/v1")
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            self.assertTrue(client._kernel_exists("alice", "ready"))
            self.assertTrue(client._kernel_exists("alice", "draft"))  # exists, never ran
            self.assertFalse(client._kernel_exists("alice", "unknown"))

            with tempfile.TemporaryDirectory() as tmp:
                proj = Path(tmp)
                (proj / "train.py").write_text("print('hi')\n", encoding="utf-8")
                cfg = ProjectConfig.from_dict({"kernel_slug": "alice/demo", "title": "Demo", "entrypoint": "train.py"})
                res = client.push_kernel(prepare_bundle(proj, cfg))
            # first push (as new) hit a 409, then was retried as an update of `alice/demo`
            self.assertEqual(len(state["pushes"]), 2)
            self.assertEqual(state["pushes"][1]["slug"], "alice/demo")
            self.assertEqual(res.version_number, 2)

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

    def test_missing_status_field_means_queued(self) -> None:
        from krc.config import KaggleCredentials

        def fake_urlopen(req, timeout=60.0):
            return _FakeHttpResponse(b"{}")  # proto3 JSON omits the zero value (QUEUED)

        client = RestKaggleClient(KaggleCredentials(username="alice", key="secretkey12345"), base_url="https://mock/v1")
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            st = client.get_status("alice/proj")
        self.assertEqual(st.status, "queued")
        self.assertFalse(st.is_terminal)

    def test_end_to_end_cli_with_mock_kaggle_server(self) -> None:
        transport = _MockKaggleTransport()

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
        transport = _MockKaggleTransport()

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

    def test_student_artifacts_collection_and_gpu_detection(self) -> None:
        log = "[KRC] GPU détecté : 0, Tesla T4, 15360 MiB\nEpoch 3/3 - loss: 0.1950\n"
        self.assertEqual(detect_gpu_name_from_logs(log), "Tesla T4")

        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp)
            out = proj / "outputs"
            out.mkdir()
            w = out / "mon_modele.pt"
            w.write_bytes(b"1234567890")
            rep = out / "eval_report.json"
            rep.write_text('{"test_acc": 0.945}', encoding="utf-8")

            arts = collect_student_artifacts(proj, [rep, w])
            self.assertEqual(len(arts), 2)
            self.assertEqual(arts[0].kind, "model")
            self.assertEqual(arts[0].name, "mon_modele.pt")
            self.assertEqual(arts[1].kind, "result")
            self.assertIn("0.945", arts[1].preview)

    def test_revoked_token_returns_exit_code_3(self) -> None:
        transport = _MockKaggleTransport()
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

    def test_cli_gpu_model_selection_shorthand_and_script_args(self) -> None:
        """Teste `run --gpu P100 train.py`, `--gpu T4 train.py --epochs 10`, `--gpu train.py` et raccourci sans `run`."""
        transport = _MockKaggleTransport()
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

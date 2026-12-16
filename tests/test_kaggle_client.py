"""Kaggle API client: RPC routes, errors, pagination, status."""

from __future__ import annotations

import helpers  # noqa: F401  (adds src/ to sys.path)
from helpers import FakeHttpResponse

import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import urllib.error
import urllib.parse
import urllib.request

from krc.bundler import prepare_bundle
from krc.config import (
    ProjectConfig,
    slugify_kaggle,
)
from krc.kaggle_client import RestKaggleClient, normalize_kernel_status


class KaggleClientTests(unittest.TestCase):
    def test_slugify_and_status_normalization(self) -> None:
        self.assertEqual(slugify_kaggle("Mon Projet DL 2026!"), "mon-projet-dl-2026")
        self.assertEqual(normalize_kernel_status("KernelWorkerStatus.COMPLETE"), "complete")
        self.assertEqual(normalize_kernel_status("queued"), "queued")
        self.assertEqual(normalize_kernel_status("RUNNING"), "running")
        self.assertEqual(normalize_kernel_status("error"), "error")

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
                    return FakeHttpResponse(json.dumps({"code": body_code, "message": "denied"}).encode("utf-8"))
                return FakeHttpResponse(json.dumps({"status": "COMPLETE"}).encode("utf-8"))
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
                return FakeHttpResponse(json.dumps(pages[token]).encode("utf-8"))
            return FakeHttpResponse(parsed.path.encode("utf-8"))

        client = RestKaggleClient(KaggleCredentials(username="alice", key="secretkey12345"), base_url="https://mock/v1")
        with tempfile.TemporaryDirectory() as tmp, patch("urllib.request.urlopen", side_effect=fake_urlopen):
            res = client.download_outputs("alice/proj", Path(tmp))
            names = sorted(p.relative_to(Path(tmp).resolve()).as_posix() for p in res.downloaded_files)
        self.assertEqual(names, ["a.txt", "c.txt", "sub/b.txt"])

    def test_kernel_exists_and_409_safety_net(self) -> None:
        from krc.config import KaggleCredentials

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
                    return FakeHttpResponse(json.dumps({"status": "COMPLETE"}).encode("utf-8"))
                raise http_error(req, 403, "Permission 'kernels.get' was denied")
            if method == "SaveKernel":
                state["pushes"].append(body)
                if "slug" not in body:  # treated as new but the title is taken
                    raise http_error(req, 409, 'The requested title "Demo" is already in use by a notebook.')
                return FakeHttpResponse(json.dumps({"ref": "alice/demo", "versionNumber": 2}).encode("utf-8"))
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

    def test_missing_status_field_means_queued(self) -> None:
        from krc.config import KaggleCredentials

        def fake_urlopen(req, timeout=60.0):
            return FakeHttpResponse(b"{}")  # proto3 JSON omits the zero value (QUEUED)

        client = RestKaggleClient(KaggleCredentials(username="alice", key="secretkey12345"), base_url="https://mock/v1")
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            st = client.get_status("alice/proj")
        self.assertEqual(st.status, "queued")
        self.assertFalse(st.is_terminal)


if __name__ == "__main__":
    unittest.main()

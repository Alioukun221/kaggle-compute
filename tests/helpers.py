"""Shared test helpers: a fake `urlopen` response and a mock of Kaggle's API (RPC routes)."""

from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import urllib.error
import urllib.parse
import urllib.request

# Run the tests without installing the package first.
ROOT_SRC = Path(__file__).resolve().parents[1] / "src"
if str(ROOT_SRC) not in sys.path:
    sys.path.insert(0, str(ROOT_SRC))


class FakeHttpResponse:
    def __init__(self, body: bytes, status: int = 200) -> None:
        self._buf = io.BytesIO(body)
        self.status = status

    def read(self, size: int = -1) -> bytes:
        return self._buf.read(size)

    def __enter__(self) -> "FakeHttpResponse":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None


class MockKaggleTransport:
    def __init__(self) -> None:
        self.exists = False
        self.status_calls = 0
        self.last_push_payload: dict | None = None
        self.auth_headers: list[str] = []

    def urlopen(self, req: urllib.request.Request | str, timeout: float = 60.0) -> FakeHttpResponse:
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
            return FakeHttpResponse(json.dumps({"kernels": [{"ref": "alice/demo"}]}).encode("utf-8"))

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
            return FakeHttpResponse(
                json.dumps({"status": status, "failureMessage": ""}).encode("utf-8")
            )

        if rpc == "kernels.KernelsApiService/SaveKernel":
            self.last_push_payload = json.loads(body_bytes.decode("utf-8"))
            self.exists = True
            return FakeHttpResponse(
                json.dumps(
                    {
                        "ref": "/code/alice/cnn-cifar10",
                        "url": "https://www.kaggle.com/code/alice/cnn-cifar10",
                        "versionNumber": 1,
                    }
                ).encode("utf-8")
            )

        if rpc == "kernels.KernelsApiService/ListKernelSessionOutput":
            return FakeHttpResponse(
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
            return FakeHttpResponse(b"MOCK_PYTORCH_WEIGHTS_V1")

        if method == "GET" and parsed.path == "/download/metrics.json":
            return FakeHttpResponse(json.dumps({"val_acc": 0.961, "epochs": 5}).encode("utf-8"))

        raise AssertionError(f"Route mock non gérée : {method} {url}")

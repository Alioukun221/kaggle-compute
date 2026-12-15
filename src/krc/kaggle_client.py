"""Zero-dependency Kaggle API v1 REST client (with optional `kaggle` CLI fallback)."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, Protocol
import urllib.error
import urllib.parse
import urllib.request

from krc import __version__
from krc.bundler import BundleResult
from krc.config import KaggleCredentials, slugify_kaggle, title_from_slug
from krc.results import clean_kaggle_logs


# Official Kaggle API (same as kaggle-cli / kagglesdk): POST <base>/<Service>/<Method> with a JSON body.
DEFAULT_API_BASE = "https://api.kaggle.com/v1"
KERNELS_SERVICE = "kernels.KernelsApiService"
DATASETS_SERVICE = "datasets.DatasetApiService"


class KaggleApiError(RuntimeError):
    """Error returned when calling the Kaggle API."""

    def __init__(self, message: str = "", status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class KaggleAuthError(KaggleApiError):
    """Raised when the Kaggle token is expired, revoked, or invalid (HTTP 401/403)."""


@dataclass
class PushResponse:
    """Result of a `/kernels/push` call."""

    ref: str
    url: str
    version_number: int | None = None
    raw_message: str = ""


@dataclass
class KernelStatus:
    """Current execution status of a Kaggle kernel."""

    status: str  # queued | running | complete | error | cancelled | unknown
    raw_status: str
    failure_message: str = ""

    @property
    def is_terminal(self) -> bool:
        return self.status in {"complete", "error", "cancelled"}

    @property
    def is_success(self) -> bool:
        return self.status == "complete"


@dataclass
class DownloadResult:
    """Downloaded output artifacts and logs from a Kaggle run."""

    output_dir: Path
    downloaded_files: list[Path] = field(default_factory=list)
    log_path: Path | None = None
    log_text: str = ""
    raw_log_text: str = ""


class KaggleBackend(Protocol):
    """Common interface for the built-in REST client and optional `kaggle` CLI wrapper."""

    def verify_credentials(self) -> str: ...
    def discover_username(self) -> str: ...
    def push_kernel(self, bundle: BundleResult) -> PushResponse: ...
    def get_status(self, kernel_id: str) -> KernelStatus: ...
    def download_outputs(self, kernel_id: str, dest_dir: Path) -> DownloadResult: ...


def normalize_kernel_status(raw: str) -> str:
    """Normalize Kaggle kernel status values across REST API and CLI."""
    low = raw.strip().lower()
    if "." in low:
        low = low.rsplit(".", 1)[-1]
    if "complete" in low:
        return "complete"
    if "queue" in low or "pending" in low:
        return "queued"
    if "run" in low or "starting" in low:
        return "running"
    if "cancel" in low:
        return "cancelled"
    if "error" in low or "fail" in low:
        return "error"
    return "unknown"


def _normalize_kernel_ref(ref: str) -> str:
    """Normalize a Kaggle reference (`/code/user/slug`, full URL, or `user/slug`) to `user/slug`."""
    cleaned = ref.strip().strip("/")
    for prefix in ("https://www.kaggle.com/", "http://www.kaggle.com/"):
        if cleaned.lower().startswith(prefix):
            cleaned = cleaned[len(prefix) :].strip("/")
    for route_prefix in ("code/", "kernels/"):
        if cleaned.startswith(route_prefix):
            cleaned = cleaned[len(route_prefix) :].strip("/")
    return cleaned


def _split_kernel_id(kernel_id: str) -> tuple[str, str]:
    normalized = _normalize_kernel_ref(kernel_id)
    if "/" not in normalized:
        raise KaggleApiError(f"Invalid kernel identifier: '{kernel_id}' (expected: username/slug).")
    owner, slug = normalized.split("/", 1)
    if "/" in slug:
        parts = [p for p in normalized.split("/") if p]
        owner, slug = parts[-2], parts[-1]
    return owner.strip(), slug.strip()


def _safe_relpath(file_name: str) -> Path:
    """Prevent path traversal (`../`) when saving downloaded output artifacts."""
    cleaned = file_name.replace("\\", "/").lstrip("/")
    parts = [p for p in cleaned.split("/") if p not in {"", ".", ".."}]
    if not parts:
        return Path("artifact.bin")
    return Path(*parts)


class RestKaggleClient:
    """Pure-Python HTTP client (`urllib`) for Kaggle REST API v1 — zero external dependencies."""

    def __init__(
        self,
        credentials: KaggleCredentials,
        base_url: str | None = None,
        timeout: float = 60.0,
    ) -> None:
        self.credentials = credentials
        self.base_url = (
            base_url
            or os.environ.get("KAGGLE_API_BASE_URL")
            or DEFAULT_API_BASE
        ).rstrip("/")
        self.timeout = timeout

    def _auth_header(self) -> str:
        if self.credentials.is_bearer or self.credentials.key.startswith("KGAT_"):
            return f"Bearer {self.credentials.key}"
        token = f"{self.credentials.username}:{self.credentials.key}".encode("utf-8")
        return f"Basic {base64.b64encode(token).decode('ascii')}"

    def _rpc(self, service: str, method: str, body: dict[str, Any] | None = None) -> Any:
        """POST a JSON request to `<base>/<service>/<method>` (None-valued fields are omitted)."""
        endpoint = f"{service}/{method}"
        url = f"{self.base_url}/{endpoint}"
        json_body = {k: v for k, v in (body or {}).items() if v is not None}

        headers = {
            "Authorization": self._auth_header(),
            "Accept": "application/json",
            "User-Agent": f"kaggle-run/{__version__}",
            "Content-Type": "application/json; charset=utf-8",
        }
        data = json.dumps(json_body).encode("utf-8")

        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                if not raw.strip():
                    return {}
                parsed_resp = json.loads(raw)
            # The API can also report failures inside a 200 body: {"code": 4xx, "message": ...}.
            if isinstance(parsed_resp, dict) and isinstance(parsed_resp.get("code"), int) and parsed_resp["code"] >= 400:
                code = parsed_resp["code"]
                raise KaggleApiError(f"HTTP {code} on {endpoint}: {parsed_resp.get('message', '')}", status_code=code)
            return parsed_resp
        except urllib.error.HTTPError as exc:
            try:
                err_body = exc.read().decode("utf-8", errors="replace")
            finally:
                exc.close()
            detail = err_body
            try:
                parsed = json.loads(err_body)
                if isinstance(parsed, dict):
                    detail = parsed.get("message") or parsed.get("error") or err_body
            except json.JSONDecodeError:
                pass
            detail_str = str(detail)
            low_detail = detail_str.lower()
            if exc.code == 401 or (
                exc.code == 403
                and any(tok in low_detail for tok in ("unauthenticated", "invalid token", "invalid credentials", "expired"))
            ):
                raise KaggleAuthError(
                    f"Invalid, expired, or revoked Kaggle token (HTTP {exc.code}): {detail_str}"
                ) from exc
            raise KaggleApiError(f"HTTP {exc.code} on {endpoint}: {detail_str}", status_code=exc.code) from exc
        except urllib.error.URLError as exc:
            raise KaggleApiError(f"Unable to reach Kaggle ({self.base_url}): {exc.reason}") from exc

    @staticmethod
    def _extract_items(resp: Any, key: str) -> list[dict[str, Any]]:
        if isinstance(resp, list):
            return [x for x in resp if isinstance(x, dict)]
        if isinstance(resp, dict) and isinstance(resp.get(key), list):
            return [x for x in resp[key] if isinstance(x, dict)]
        return []

    def verify_credentials(self) -> str:
        resp = self._rpc(KERNELS_SERVICE, "ListKernels", {"group": "PROFILE", "pageSize": 1})
        detected_user = self.credentials.username
        items = self._extract_items(resp, "kernels")
        if not detected_user and items:
            first = items[0]
            if "/" in str(first.get("ref", "")):
                detected_user = _normalize_kernel_ref(str(first["ref"])).split("/", 1)[0].strip()
        user_label = detected_user or "valid KGAT token"
        return f"Kaggle authentication verified ({user_label})."

    def _kernel_exists(self, owner: str, slug: str) -> bool:
        """True if the kernel exists for this user (even if it has never run)."""
        try:
            self._rpc(KERNELS_SERVICE, "GetKernelSessionStatus", {"userName": owner, "kernelSlug": slug})
            return True
        except KaggleApiError as exc:
            msg = str(exc).lower()
            # A kernel that exists but has no session yet (e.g. a previous push was rejected) answers
            # 404 "No runs found for this kernel": it exists, so it must be updated, not re-created.
            if exc.status_code == 404 and "no runs" in msg:
                return True
            # An unknown kernel answers 403 "Permission 'kernels.get' was denied" (or a plain 404).
            if exc.status_code in (403, 404) or "not found" in msg:
                return False
            raise

    def discover_username(self) -> str:
        """Attempt to auto-discover the Kaggle username associated with the API token."""
        if self.credentials.username and self.credentials.username not in {"auto", "your-kaggle-username", "ton-pseudo-kaggle"}:
            return self.credentials.username
        queries = (
            (KERNELS_SERVICE, "ListKernels", {"group": "PROFILE", "pageSize": 5}, "kernels"),
            (DATASETS_SERVICE, "ListDatasets", {"group": "DATASET_SELECTION_GROUP_MY", "pageSize": 5}, "datasets"),
        )
        for service, method, body, list_key in queries:
            try:
                resp = self._rpc(service, method, body)
                for item in self._extract_items(resp, list_key):
                    if "/" in str(item.get("ref", "")):
                        candidate = _normalize_kernel_ref(str(item["ref"])).split("/", 1)[0].strip()
                        if candidate:
                            return candidate
            except KaggleApiError:
                continue
        return ""

    def push_kernel(self, bundle: BundleResult) -> PushResponse:
        meta = bundle.metadata
        kernel_id = str(meta["id"])
        owner, slug = _split_kernel_id(kernel_id)
        code_text = bundle.code_file_path.read_text(encoding="utf-8")

        unknown_owners = {"", "auto", "your-kaggle-username", "ton-pseudo-kaggle"}
        if owner in unknown_owners:
            discovered = self.discover_username()
            if discovered:
                owner = discovered
                kernel_id = f"{owner}/{slug}"

        has_known_owner = owner not in unknown_owners
        exists = self._kernel_exists(owner, slug) if has_known_owner else False

        desired_title = str(meta.get("title") or title_from_slug(slug))
        if not exists and slugify_kaggle(desired_title) != slug:
            desired_title = title_from_slug(slug)

        payload: dict[str, Any] = {
            "newTitle": desired_title,
            "text": code_text,
            "language": meta.get("language", "python"),
            "kernelType": meta.get("kernel_type", bundle.kernel_type),
            "isPrivate": bool(meta.get("is_private", True)),
            "enableGpu": bool(meta.get("enable_gpu", True)),
            "enableTpu": bool(meta.get("enable_tpu", False)),
            "enableInternet": bool(meta.get("enable_internet", True)),
            "datasetDataSources": list(meta.get("dataset_sources", [])),
            "competitionDataSources": list(meta.get("competition_sources", [])),
            "kernelDataSources": list(meta.get("kernel_sources", [])),
        }
        if meta.get("machine_shape"):
            payload["machineShape"] = str(meta["machine_shape"])
        if exists:
            payload["slug"] = kernel_id
        else:
            payload["id"] = None  # omitted from the request (new kernel)

        try:
            resp = self._rpc(KERNELS_SERVICE, "SaveKernel", payload)
        except KaggleApiError as exc:
            # Safety net: the title is taken by a kernel we thought was new -> update it instead.
            if exc.status_code == 409 and "slug" not in payload and has_known_owner:
                payload.pop("id", None)
                payload["slug"] = kernel_id
                resp = self._rpc(KERNELS_SERVICE, "SaveKernel", payload)
            else:
                raise
        if not isinstance(resp, dict):
            raise KaggleApiError(f"Unexpected Kaggle push response: {resp!r}")

        err = resp.get("error")
        if err:
            raise KaggleApiError(f"Kaggle kernel push failed: {err}")

        ref = _normalize_kernel_ref(str(resp.get("ref") or kernel_id))
        url = str(resp.get("url") or f"https://www.kaggle.com/code/{ref}")
        version = resp.get("versionNumber")
        version_num = int(version) if version is not None else None
        return PushResponse(ref=ref, url=url, version_number=version_num)

    def get_status(self, kernel_id: str) -> KernelStatus:
        owner, slug = _split_kernel_id(kernel_id)
        resp = self._rpc(KERNELS_SERVICE, "GetKernelSessionStatus", {"userName": owner, "kernelSlug": slug})
        if not isinstance(resp, dict):
            return KernelStatus(status="unknown", raw_status=str(resp))
        # QUEUED is the enum's zero value, which the JSON encoding omits: no `status` field means queued.
        raw_status = str(resp.get("status") or "QUEUED")
        failure = str(resp.get("failureMessage") or "")
        return KernelStatus(
            status=normalize_kernel_status(raw_status),
            raw_status=raw_status,
            failure_message=failure,
        )

    def download_outputs(self, kernel_id: str, dest_dir: Path) -> DownloadResult:
        owner, slug = _split_kernel_id(kernel_id)
        target_root = dest_dir.resolve()
        target_root.mkdir(parents=True, exist_ok=True)
        result = DownloadResult(output_dir=target_root)

        # `/kernels/output` is paginated: follow `nextPageToken` until exhausted.
        files: list[Any] = []
        seen_names: set[str] = set()
        log_raw: Any = ""
        seen_tokens: set[str] = set()
        page_token = ""
        while True:
            body: dict[str, Any] = {"userName": owner, "kernelSlug": slug, "pageToken": page_token or None}
            resp = self._rpc(KERNELS_SERVICE, "ListKernelSessionOutput", body)
            if not isinstance(resp, dict):
                break
            for item in resp.get("files") or []:
                name = str(item.get("fileName") or item.get("name") or "") if isinstance(item, dict) else ""
                if name in seen_names:
                    continue
                seen_names.add(name)
                files.append(item)
            if not log_raw:
                log_raw = resp.get("log") or ""
            page_token = str(resp.get("nextPageToken") or "")
            if not page_token or page_token in seen_tokens:
                break
            seen_tokens.add(page_token)

        for item in files:
            if not isinstance(item, dict):
                continue
            fname = str(item.get("fileName") or item.get("name") or "")
            file_url = str(item.get("url") or "")
            if not fname or not file_url:
                continue
            out_path = target_root / _safe_relpath(fname)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            req = urllib.request.Request(
                file_url,
                headers={"User-Agent": f"kaggle-run/{__version__}"},
            )
            # Stream to disk: model weights can be several GB.
            with urllib.request.urlopen(req, timeout=self.timeout) as dl_resp, out_path.open("wb") as fobj:
                shutil.copyfileobj(dl_resp, fobj, length=1024 * 1024)
            result.downloaded_files.append(out_path)

        raw_log_text = self._decode_kaggle_log(log_raw)
        if raw_log_text:
            cleaned_log = clean_kaggle_logs(raw_log_text)
            log_path = target_root / f"{slug}.log"
            log_path.write_text((cleaned_log or raw_log_text.rstrip()) + "\n", encoding="utf-8")
            result.log_path = log_path
            result.raw_log_text = raw_log_text
            result.log_text = cleaned_log

        return result

    @staticmethod
    def _decode_kaggle_log(log_raw: Any) -> str:
        """Decode Kaggle's log payload (plain string or JSON list of streamed chunks)."""
        if isinstance(log_raw, list):
            return "".join(
                str(entry.get("data", "")) if isinstance(entry, dict) else str(entry)
                for entry in log_raw
            )
        text = str(log_raw)
        stripped = text.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, list):
                    return "".join(
                        str(entry.get("data", "")) if isinstance(entry, dict) else str(entry)
                        for entry in parsed
                    )
            except json.JSONDecodeError:
                pass
        return text


class CliKaggleClient:
    """Alternative backend wrapping the official `kaggle` CLI binary if installed."""

    def __init__(self, kaggle_bin: str | None = None) -> None:
        resolved = kaggle_bin or shutil.which("kaggle")
        if not resolved:
            raise KaggleApiError(
                "The `kaggle` CLI binary is not installed. Use `backend: 'rest'` (default) "
                "or install `pip install kaggle`."
            )
        self.kaggle_bin = resolved

    def _run(self, args: list[str]) -> str:
        proc = subprocess.run(
            [self.kaggle_bin, *args],
            capture_output=True,
            text=True,
        )
        output = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
        if proc.returncode != 0:
            raise KaggleApiError(
                f"Command `kaggle {' '.join(args)}` failed (exit code {proc.returncode}):\n{output.strip()}"
            )
        return output.strip()

    def verify_credentials(self) -> str:
        self._run(["kernels", "list", "--mine", "--page-size", "1"])
        return f"Kaggle authentication verified via CLI (`{self.kaggle_bin}`)."

    def discover_username(self) -> str:
        return ""

    def push_kernel(self, bundle: BundleResult) -> PushResponse:
        out = self._run(["kernels", "push", "-p", str(bundle.staging_dir)])
        kernel_id = str(bundle.metadata["id"])
        url_match = re.search(r"(https://www\.kaggle\.com/\S+)", out)
        ver_match = re.search(r"version\s+(\d+)", out, flags=re.IGNORECASE)
        return PushResponse(
            ref=kernel_id,
            url=url_match.group(1) if url_match else f"https://www.kaggle.com/code/{kernel_id}",
            version_number=int(ver_match.group(1)) if ver_match else None,
            raw_message=out,
        )

    def get_status(self, kernel_id: str) -> KernelStatus:
        out = self._run(["kernels", "status", kernel_id])
        m = re.search(r'status\s+"?([A-Za-z0-9_.-]+)"?', out, flags=re.IGNORECASE)
        raw_status = m.group(1) if m else out
        failure = ""
        fail_m = re.search(r"Failure message:\s*(.+)", out, flags=re.IGNORECASE)
        if fail_m:
            failure = fail_m.group(1).strip()
        return KernelStatus(
            status=normalize_kernel_status(raw_status),
            raw_status=raw_status,
            failure_message=failure,
        )

    def download_outputs(self, kernel_id: str, dest_dir: Path) -> DownloadResult:
        target_root = dest_dir.resolve()
        target_root.mkdir(parents=True, exist_ok=True)
        self._run(["kernels", "output", kernel_id, "-p", str(target_root), "--force"])
        after = [p.resolve() for p in sorted(target_root.rglob("*")) if p.is_file()]

        _, slug = _split_kernel_id(kernel_id)
        log_path = target_root / f"{slug}.log"
        raw_log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
        cleaned_log = clean_kaggle_logs(raw_log_text) if raw_log_text else ""
        if log_path.exists() and cleaned_log:
            log_path.write_text(cleaned_log + "\n", encoding="utf-8")
        downloaded = [p for p in after if p != log_path.resolve()]
        return DownloadResult(
            output_dir=target_root,
            downloaded_files=downloaded,
            log_path=log_path if log_path.exists() else None,
            log_text=cleaned_log,
            raw_log_text=raw_log_text,
        )


def create_kaggle_client(backend: str, credentials: KaggleCredentials) -> KaggleBackend:
    """Select the Kaggle API backend ('rest' by default)."""
    mode = backend.strip().lower()
    if mode == "cli":
        return CliKaggleClient()
    if mode in {"auto", "rest"}:
        return RestKaggleClient(credentials=credentials)
    raise KaggleApiError(f"Unknown backend `{backend}` (expected: 'auto', 'rest', or 'cli').")

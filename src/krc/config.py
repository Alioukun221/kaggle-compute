"""Project configuration (`krc.json`) and Kaggle API credentials management."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import re
import shutil
import stat
import sys
from typing import Any


CONFIG_FILENAME = "krc.json"
IGNORE_FILENAME = ".krcignore"
STATE_DIRNAME = ".krc"

# Files that commonly hold credentials. They are ALWAYS left out of the bundle (even when a project's
# own `exclude` list in krc.json predates this rule), because the bundle is stored as the kernel's source.
SECRET_EXCLUDES: list[str] = [
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "kaggle.json",
    "access_token",
    "id_rsa",
    "id_ed25519",
    ".netrc",
]

DEFAULT_EXCLUDES: list[str] = [
    ".git",
    ".github",
    ".vscode",
    ".idea",
    ".krc",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
    "dist",
    "build",
    "outputs",
    "wandb",
    "lightning_logs",
    "runs",
    "*.pyc",
    "*.pyo",
    "*.pt",
    "*.pth",
    "*.ckpt",
    "*.h5",
    "*.keras",
    "*.onnx",
    "*.safetensors",
    "*.bin",
    "*.zip",
    "*.tar",
    "*.tar.gz",
]


class ConfigError(RuntimeError):
    """Error related to project configuration or Kaggle credentials."""


def slugify_kaggle(text: str) -> str:
    """Convert text into a Kaggle-compatible lowercase hyphenated slug."""
    slug = re.sub(r"[^a-z0-9]+", "-", text.strip().lower()).strip("-")
    return slug or "krc-training-job"


def title_from_slug(slug: str) -> str:
    """Generate a clean title whose Kaggle slugification matches `slug`."""
    clean = slugify_kaggle(slug)
    return " ".join(part.capitalize() for part in clean.split("-"))


@dataclass
class KaggleCredentials:
    """Authentication credentials for the official Kaggle API."""

    username: str
    key: str
    source: str = "~/.kaggle/kaggle.json"
    is_bearer: bool = False

    def validate(self) -> None:
        if not self.key or not self.key.strip():
            raise ConfigError("Kaggle API token/key is empty.")
        if not self.is_bearer and (not self.username or not self.username.strip()):
            raise ConfigError("Kaggle `username` is empty.")


def get_kaggle_config_dir(custom_dir: Path | None = None) -> Path:
    """Return the directory containing Kaggle credentials (`~/.kaggle` by default)."""
    if custom_dir is not None:
        return custom_dir.expanduser().resolve()
    env_dir = os.environ.get("KAGGLE_CONFIG_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return (Path.home() / ".kaggle").resolve()


def _read_saved_username(kdir: Path) -> str:
    """Read cached Kaggle username from `~/.kaggle/krc_profile.json` or `kaggle.json`."""
    profile_path = kdir / "krc_profile.json"
    if profile_path.exists():
        try:
            data = json.loads(profile_path.read_text(encoding="utf-8"))
            user = str(data.get("username", "")).strip()
            if user:
                return user
        except (OSError, json.JSONDecodeError):
            pass

    kaggle_json = kdir / "kaggle.json"
    if kaggle_json.exists():
        try:
            data = json.loads(kaggle_json.read_text(encoding="utf-8"))
            user = str(data.get("username", "")).strip()
            if user:
                return user
        except (OSError, json.JSONDecodeError):
            pass
    return ""


def load_credentials(config_dir: Path | None = None) -> KaggleCredentials:
    """Load credentials from `KAGGLE_API_TOKEN`, `~/.kaggle/access_token`, or `~/.kaggle/kaggle.json`."""
    kdir = get_kaggle_config_dir(config_dir)
    env_user = os.environ.get("KAGGLE_USERNAME", "").strip() or _read_saved_username(kdir)
    env_key = os.environ.get("KAGGLE_KEY", "").strip()
    env_token = os.environ.get("KAGGLE_API_TOKEN", "").strip()

    if env_token:
        creds = KaggleCredentials(
            username=env_user,
            key=env_token,
            source="environment variable (KAGGLE_API_TOKEN)",
            is_bearer=True,
        )
        creds.validate()
        return creds

    if env_user and env_key:
        creds = KaggleCredentials(
            username=env_user,
            key=env_key,
            source="environment variables (KAGGLE_USERNAME/KAGGLE_KEY)",
            is_bearer=env_key.startswith("KGAT_"),
        )
        creds.validate()
        return creds

    access_token_file = kdir / "access_token"
    if access_token_file.exists():
        try:
            token = access_token_file.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise ConfigError(f"Failed to read {access_token_file}: {exc}") from exc
        if token:
            creds = KaggleCredentials(
                username=env_user,
                key=token,
                source=str(access_token_file),
                is_bearer=True,
            )
            creds.validate()
            return creds

    kaggle_json = kdir / "kaggle.json"
    if not kaggle_json.exists():
        raise ConfigError(
            f"No Kaggle credentials found in `{access_token_file}` or `{kaggle_json}`.\n"
            "Tip: generate an API token (`KGAT_...`) at https://www.kaggle.com/settings and run:\n"
            "  krun auth -i --online\n"
            "or:\n"
            "  krun auth --token KGAT_your_token --online"
        )

    try:
        raw = json.loads(kaggle_json.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Failed to parse {kaggle_json}: {exc}") from exc

    username = str(raw.get("username", "")).strip() or env_user
    key = str(raw.get("key", "")).strip()
    creds = KaggleCredentials(
        username=username,
        key=key,
        source=str(kaggle_json),
        is_bearer=key.startswith("KGAT_"),
    )
    creds.validate()
    return creds


def save_access_token(
    token: str,
    username: str | None = None,
    config_dir: Path | None = None,
) -> Path:
    """Save a Kaggle personal token (`KGAT_...`) to `~/.kaggle/access_token` with 0600 permissions."""
    clean_token = token.strip()
    if not clean_token:
        raise ConfigError("Kaggle token (`KGAT_...`) is empty.")

    kdir = get_kaggle_config_dir(config_dir)
    kdir.mkdir(parents=True, exist_ok=True)
    target = kdir / "access_token"
    target.write_text(clean_token + "\n", encoding="utf-8")
    _secure_permissions(target)

    if username and username.strip():
        profile_path = kdir / "krc_profile.json"
        profile_path.write_text(
            json.dumps({"username": username.strip()}, indent=2) + "\n",
            encoding="utf-8",
        )
        _secure_permissions(profile_path)

    return target


def save_credentials(
    username: str,
    key: str,
    config_dir: Path | None = None,
) -> Path:
    """Save `kaggle.json` with 0600 permissions."""
    username = username.strip()
    key = key.strip()
    if not username or not key:
        raise ConfigError("Both Kaggle `username` and `key` are required.")

    kdir = get_kaggle_config_dir(config_dir)
    kdir.mkdir(parents=True, exist_ok=True)
    target = kdir / "kaggle.json"
    payload = {"username": username, "key": key}
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _secure_permissions(target)
    return target


def import_credentials_file(
    src_file: Path,
    config_dir: Path | None = None,
) -> tuple[Path, KaggleCredentials]:
    """Import a downloaded `kaggle.json` file and apply chmod 600."""
    src = src_file.expanduser().resolve()
    if not src.exists():
        raise ConfigError(f"Source file does not exist: {src}")

    try:
        raw = json.loads(src.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Invalid JSON file ({src}): {exc}") from exc

    username = str(raw.get("username", "")).strip()
    key = str(raw.get("key", "")).strip()
    if not username or not key:
        raise ConfigError(f"File {src} must contain 'username' and 'key' fields.")

    kdir = get_kaggle_config_dir(config_dir)
    kdir.mkdir(parents=True, exist_ok=True)
    target = kdir / "kaggle.json"
    if src != target:
        shutil.copyfile(src, target)
    _secure_permissions(target)
    creds = KaggleCredentials(username=username, key=key, source=str(target))
    return target, creds


def clear_credentials(config_dir: Path | None = None) -> list[Path]:
    """Remove saved local Kaggle credentials."""
    kdir = get_kaggle_config_dir(config_dir)
    removed: list[Path] = []
    for fname in ("access_token", "kaggle.json", "krc_profile.json"):
        target = kdir / fname
        if target.exists():
            try:
                target.unlink()
                removed.append(target)
            except OSError:
                pass
    return removed


def permissions_note() -> str:
    """Short, OS-accurate description of how credential files are protected."""
    if os.name == "posix":
        return "(chmod 600)"
    return "(in your user profile folder; chmod 600 is not enforced on this OS)"


def _secure_permissions(path: Path) -> None:
    """Apply 0600 permissions (owner read/write only) on Unix/macOS."""
    try:
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
    except OSError:
        pass


DEFAULT_GPU_TYPE = "2xT4"
DEFAULT_GPU_SHAPE = "NvidiaTeslaT4"

# Kaggle retired the P100 (the official `kaggle` CLI reports `NvidiaTeslaP100` as retired and
# the server runs the session on a T4 instead). Old inputs are still accepted, with a warning.
RETIRED_GPU_KEYS = {"p100", "teslap100", "nvidiateslap100"}

SUPPORTED_GPU_SPECS: dict[str, tuple[str, str]] = {
    "": (DEFAULT_GPU_TYPE, DEFAULT_GPU_SHAPE),
    "auto": (DEFAULT_GPU_TYPE, DEFAULT_GPU_SHAPE),
    "true": (DEFAULT_GPU_TYPE, DEFAULT_GPU_SHAPE),
    "1": (DEFAULT_GPU_TYPE, DEFAULT_GPU_SHAPE),
    "default": (DEFAULT_GPU_TYPE, DEFAULT_GPU_SHAPE),
    "gpu": (DEFAULT_GPU_TYPE, DEFAULT_GPU_SHAPE),
    "p100": (DEFAULT_GPU_TYPE, DEFAULT_GPU_SHAPE),
    "teslap100": (DEFAULT_GPU_TYPE, DEFAULT_GPU_SHAPE),
    "nvidiateslap100": (DEFAULT_GPU_TYPE, DEFAULT_GPU_SHAPE),
    "t4": ("2xT4", "NvidiaTeslaT4"),
    "2xt4": ("2xT4", "NvidiaTeslaT4"),
    "t4x2": ("2xT4", "NvidiaTeslaT4"),
    "teslat4": ("2xT4", "NvidiaTeslaT4"),
    "nvidiateslat4": ("2xT4", "NvidiaTeslaT4"),
}

SUPPORTED_TPU_SPECS: dict[str, tuple[str, str]] = {
    "": ("TPU", ""),
    "auto": ("TPU", ""),
    "true": ("TPU", ""),
    "1": ("TPU", ""),
    "default": ("TPU", ""),
    "tpu": ("TPU", ""),
    "v5e8": ("TPU-v5e-8", "TpuV5E8"),
    "tpuv5e8": ("TPU-v5e-8", "TpuV5E8"),
}


def resolve_gpu_spec(spec: str | None) -> tuple[str, str]:
    """Normalize a free-tier Kaggle GPU name ('2xT4' / 'T4') into `(gpu_type, machine_shape)`.

    The retired `P100` is still accepted for old configs: it maps to `2xT4` with a warning.
    """
    raw = (spec or "").strip()
    key = re.sub(r"[\s_-]+", "", raw.lower())
    if key in RETIRED_GPU_KEYS:
        print(
            "[krun Warning] Kaggle retired the P100 GPU: using `2xT4` (2x NVIDIA Tesla T4) instead.",
            file=sys.stderr,
        )
    if key in SUPPORTED_GPU_SPECS:
        return SUPPORTED_GPU_SPECS[key]
    raise ConfigError(
        f"Unsupported GPU on Kaggle's free tier: `{raw}`. "
        "Available free accelerators: `2xT4` (alias `T4`) or TPU (`--tpu`)."
    )


def resolve_tpu_spec(spec: str | None) -> tuple[str, str]:
    """Normalize a Kaggle TPU name into `(tpu_type, machine_shape)`."""
    raw = (spec or "").strip()
    key = re.sub(r"[\s_-]+", "", raw.lower())
    if key in SUPPORTED_TPU_SPECS:
        return SUPPORTED_TPU_SPECS[key]
    raise ConfigError(
        f"Unknown TPU type: `{raw}`. Supported value: `v5e8` (or `--tpu`)."
    )


@dataclass
class ProjectConfig:
    """Project configuration for Kaggle remote execution (`krc.json`)."""

    kernel_slug: str
    title: str
    entrypoint: str = "train.py"
    args: list[str] = field(default_factory=list)
    enable_gpu: bool = True
    gpu_type: str = DEFAULT_GPU_TYPE
    machine_shape: str = DEFAULT_GPU_SHAPE
    enable_tpu: bool = False
    enable_internet: bool = True
    is_private: bool = True
    install_requirements: bool = True
    requirements_file: str = "requirements.txt"
    output_dir: str = "outputs"
    data_dir: str = "data"
    datasets: list[str] = field(default_factory=list)
    competitions: list[str] = field(default_factory=list)
    kernels: list[str] = field(default_factory=list)
    exclude: list[str] = field(default_factory=lambda: list(DEFAULT_EXCLUDES))
    backend: str = "auto"

    @property
    def owner_and_slug(self) -> tuple[str, str]:
        if "/" not in self.kernel_slug:
            raise ConfigError(
                f"Invalid `kernel_slug` ('{self.kernel_slug}'). Expected format: 'kaggle-username/kernel-slug'."
            )
        owner, slug = self.kernel_slug.split("/", 1)
        owner = owner.strip()
        slug = slugify_kaggle(slug)
        if not owner or not slug:
            raise ConfigError(
                f"Invalid `kernel_slug` ('{self.kernel_slug}'). Expected format: 'kaggle-username/kernel-slug'."
            )
        return owner, slug

    def normalized_id(self) -> str:
        owner, slug = self.owner_and_slug
        return f"{owner}/{slug}"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["kernel_slug"] = self.normalized_id()
        return data

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ProjectConfig":
        kernel_slug = str(raw.get("kernel_slug", "")).strip()
        if not kernel_slug:
            raise ConfigError("Missing `kernel_slug` field in krc.json.")
        slug_part = kernel_slug.split("/", 1)[-1]
        title = str(raw.get("title") or title_from_slug(slug_part)).strip()
        enable_gpu = bool(raw.get("enable_gpu", True))
        enable_tpu = bool(raw.get("enable_tpu", False))
        raw_gpu_type = str(raw.get("gpu_type", DEFAULT_GPU_TYPE) or DEFAULT_GPU_TYPE).strip()
        raw_shape = str(raw.get("machine_shape", "") or "").strip()
        if enable_gpu and not raw_shape and raw_gpu_type:
            gpu_label, derived_shape = resolve_gpu_spec(raw_gpu_type)
            raw_gpu_type = gpu_label
            raw_shape = derived_shape

        return cls(
            kernel_slug=kernel_slug,
            title=title,
            entrypoint=str(raw.get("entrypoint", "train.py")),
            args=[str(x) for x in raw.get("args", [])],
            enable_gpu=enable_gpu,
            gpu_type=raw_gpu_type,
            machine_shape=raw_shape,
            enable_tpu=enable_tpu,
            enable_internet=bool(raw.get("enable_internet", True)),
            is_private=bool(raw.get("is_private", True)),
            install_requirements=bool(raw.get("install_requirements", True)),
            requirements_file=str(raw.get("requirements_file", "requirements.txt")),
            output_dir=str(raw.get("output_dir", "outputs")),
            data_dir=str(raw.get("data_dir", "data") or "data"),
            datasets=[str(x) for x in raw.get("datasets", [])],
            competitions=[str(x) for x in raw.get("competitions", [])],
            kernels=[str(x) for x in raw.get("kernels", [])],
            exclude=[str(x) for x in raw.get("exclude", DEFAULT_EXCLUDES)],
            backend=str(raw.get("backend", "auto")),
        )

    def save(self, project_dir: Path) -> Path:
        target = project_dir.resolve() / CONFIG_FILENAME
        target.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return target

    @classmethod
    def load(cls, project_dir: Path) -> "ProjectConfig":
        target = project_dir.resolve() / CONFIG_FILENAME
        if not target.exists():
            raise ConfigError(
                f"No `{CONFIG_FILENAME}` found in {project_dir.resolve()}.\n"
                "Tip: run directly with `krun run --gpu T4 train.py` (zero-config) or run `krun init`."
            )
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigError(f"Failed to read {target}: {exc}") from exc
        return cls.from_dict(raw)

    @classmethod
    def load_or_auto(
        cls,
        project_dir: Path,
        entrypoint: str | None = None,
        config_dir: Path | None = None,
    ) -> "ProjectConfig":
        """Load `krc.json` if present, otherwise build an automatic zero-config profile."""
        root = project_dir.resolve()
        target = root / CONFIG_FILENAME
        if target.exists():
            cfg = cls.load(root)
            if entrypoint:
                cfg.entrypoint = entrypoint
            return cfg

        state_file = root / STATE_DIRNAME / "state.json"
        saved_state: dict[str, Any] = {}
        if state_file.exists():
            try:
                saved_state = json.loads(state_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                saved_state = {}

        kdir = get_kaggle_config_dir(config_dir)
        username = (
            os.environ.get("KAGGLE_USERNAME", "").strip()
            or _read_saved_username(kdir)
            or str(saved_state.get("owner", "")).strip()
            or "auto"
        )
        slug = str(saved_state.get("slug") or slugify_kaggle(root.name))
        resolved_entry = entrypoint or str(saved_state.get("entrypoint") or "train.py")
        enable_gpu = bool(saved_state.get("enable_gpu", True))
        gpu_type = str(saved_state.get("gpu_type") or DEFAULT_GPU_TYPE)
        machine_shape = str(saved_state.get("machine_shape") or "")
        enable_tpu = bool(saved_state.get("enable_tpu", False))
        if enable_gpu and not enable_tpu and not machine_shape:
            # Old state files may still say P100 (retired) or carry no machine shape.
            gpu_type, machine_shape = resolve_gpu_spec(gpu_type)

        return cls(
            kernel_slug=f"{username}/{slug}",
            title=title_from_slug(slug),
            entrypoint=resolved_entry,
            enable_gpu=enable_gpu,
            gpu_type=gpu_type,
            machine_shape=machine_shape,
            enable_tpu=enable_tpu,
            enable_internet=True,
            is_private=True,
            install_requirements=(root / "requirements.txt").is_file(),
            output_dir="outputs",
        )


def save_internal_state(
    project_dir: Path,
    owner: str | None = None,
    slug: str | None = None,
    entrypoint: str | None = None,
    enable_gpu: bool | None = None,
    gpu_type: str | None = None,
    machine_shape: str | None = None,
    enable_tpu: bool | None = None,
    config_dir: Path | None = None,
) -> None:
    """Persist runtime state in `.krc/state.json` without cluttering the project root."""
    root = project_dir.resolve()
    state_dir = root / STATE_DIRNAME
    state_dir.mkdir(parents=True, exist_ok=True)
    state_file = state_dir / "state.json"

    data: dict[str, Any] = {}
    if state_file.exists():
        try:
            data = json.loads(state_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = {}

    if owner and owner not in {"auto", "your-kaggle-username", "ton-pseudo-kaggle"}:
        data["owner"] = owner
        kdir = get_kaggle_config_dir(config_dir)
        if kdir.exists():
            profile_path = kdir / "krc_profile.json"
            try:
                profile_path.write_text(json.dumps({"username": owner}, indent=2) + "\n", encoding="utf-8")
                _secure_permissions(profile_path)
            except OSError:
                pass
    if slug:
        data["slug"] = slugify_kaggle(slug)
    if entrypoint:
        data["entrypoint"] = entrypoint
    if enable_gpu is not None:
        data["enable_gpu"] = enable_gpu
    if gpu_type is not None:
        data["gpu_type"] = gpu_type
    if machine_shape is not None:
        data["machine_shape"] = machine_shape
    if enable_tpu is not None:
        data["enable_tpu"] = enable_tpu

    state_file.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_ignore_patterns(project_dir: Path, config: ProjectConfig) -> list[str]:
    """Merge `exclude` rules from configuration with an optional `.krcignore` file."""
    patterns = list(config.exclude)
    patterns.extend(p for p in SECRET_EXCLUDES if p not in patterns)
    if config.output_dir:
        out_clean = config.output_dir.strip("/ ")
        if out_clean and out_clean not in patterns:
            patterns.append(out_clean)

    # With Kaggle Datasets configured, the local data folder is uploaded separately: never bundle it.
    if config.datasets and config.data_dir:
        data_clean = config.data_dir.strip("/ ")
        if data_clean and data_clean not in patterns:
            patterns.append(data_clean)

    ignore_file = project_dir.resolve() / IGNORE_FILENAME
    if ignore_file.exists():
        for line in ignore_file.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                patterns.append(stripped)
    return patterns

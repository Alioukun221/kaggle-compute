# Kaggle Compute (`krun`)

**Use Kaggle's free GPUs (`P100` and `2xT4`, ~30 hours/week) as remote compute for your local Python & Deep Learning projects in a single CLI command.**

```bash
krun run --gpu P100 train.py
```

Write multi-file projects locally (`train.py`, `src/`, `configs/`, `requirements.txt`), push execution to Kaggle's free GPU cluster, and automatically pull trained weights (`.pt`, `.safetensors`, `.onnx`...), metrics, and clean logs back to your machine when finished.

---

## Installation

With **`uv`**:
```bash
# Add to an existing Python project
uv add kaggle-compute

# Or install globally as a CLI tool
uv tool install kaggle-compute

# Or run directly without installing
uvx kaggle-compute --gpu P100 train.py
```

With **`pip`**:
```bash
pip install kaggle-compute
```

> **CLI binaries:** Installing `kaggle-compute` provides **`krun`** (as well as **`kaggle-compute`** and **`krc`** aliases), avoiding any binary collision with the official `kaggle` CLI.

---

## Why `krun`?

- **Free GPU Selection (`P100` & `2xT4`):** Target Kaggle's free hardware accelerators directly from your terminal (`--gpu P100`, `--gpu 2xT4` / `--gpu T4`, `--tpu`, or `--cpu`).
- **Zero Config Required:** Run `krun run --gpu P100 train.py` inside any local directory without creating configuration files first.
- **Multi-File Project Bundling:** Automatically packages your entire local codebase (`src/`, `configs/`, `requirements.txt`, or `.ipynb` notebooks) while excluding `.venv`, `.git`, and old checkpoints.
- **Zero Wasted GPU Quota:** Uses Kaggle's official Kernels batch API (100% compliant with Kaggle ToS — no SSH tunnel hacks). The GPU spins up when your script starts and shuts down the second training ends, even if you close your laptop.
- **Automatic Artifact & Clean Log Sync:** Only newly created or modified files (`checkpoints/best_model.pt`, `metrics.json`, plots...) are downloaded to `./outputs/`, alongside sanitized execution logs.
- **Zero External Dependencies:** Pure Python standard library (`>= 3.9`), ~33 KB wheel.

---

## Quickstart

### Step 1 — Configure Your Kaggle API Token (One-Time Setup)

1. Go to **[https://www.kaggle.com/settings](https://www.kaggle.com/settings)**.
   > **Important:** Make sure your Kaggle account is **phone-verified** in Settings — Kaggle requires phone verification to enable free GPU accelerators and Internet access inside Kernels.
2. Scroll to the **API** section and click **Create New Token** to generate a personal `KGAT_...` token (or download `kaggle.json`).
3. Save your token locally (stored in `~/.kaggle/` with `chmod 600` permissions) using any of the options below:

```bash
# Option A (Recommended): Interactive hidden prompt (keeps your token out of shell history)
krun auth -i --online

# Option B: Direct one-liner with a KGAT_... token (username is auto-detected if omitted)
krun auth --token KGAT_your_token_here --online

# Option C: Import from a downloaded kaggle.json file
krun auth --from-file ~/Downloads/kaggle.json --online
```

- **CI/CD & Docker:** Set `export KAGGLE_API_TOKEN=KGAT_...` (or `KAGGLE_USERNAME` + `KAGGLE_KEY`) — no `krun auth` step needed.
- **Already using Kaggle locally?** If `~/.kaggle/access_token` or `~/.kaggle/kaggle.json` already exists on your machine, `krun` detects it automatically.
- **Log out / shared machine cleanup:** Run `krun auth --logout` to delete local credentials.

---

### Step 2 — Run Training on Kaggle Free GPUs

```bash
# Run train.py on an NVIDIA Tesla P100 (16 GB VRAM)
krun run --gpu P100 train.py

# Run on Dual NVIDIA Tesla T4 (2x 16 GB VRAM) and forward arguments to train.py
krun run --gpu 2xT4 train.py --epochs 20 --lr 3e-4

# Shorthand (you can omit `run`)
krun --gpu P100 train.py --epochs 20

# Smoke-test your multi-file bundle locally in 1 second (0 GPU quota used)
krun check train.py --epochs 1

# Detached mode: start training on Kaggle in the background and close your laptop
krun run --gpu P100 --no-wait train.py --epochs 50

# Check remote progress and pull weights + logs later
krun status --watch
krun pull --print-logs
krun logs
krun history
```

### Supported Free Kaggle Hardware

| CLI Flag | Allocated Kaggle Compute |
| :--- | :--- |
| `--gpu P100` *(or `--gpu`)* | 1× NVIDIA Tesla P100 (16 GB VRAM) |
| `--gpu 2xT4` *(or `--gpu T4`)* | 2× NVIDIA Tesla T4 (2× 16 GB VRAM, `NvidiaTeslaT4`) |
| `--tpu` *(or `--tpu v5e8`)* | Google Cloud TPU v5e-8 (`TpuV5E8`) |
| `--cpu` | CPU-only worker (preserves your 30h/week GPU quota) |

### Loading Datasets

- **Direct download in Python (Recommended):** Internet is enabled by default inside the container (`~2 Gbps`), so `datasets.load_dataset(...)` (Hugging Face), `torchvision.datasets`, `kagglehub`, URLs, or S3 work out of the box inside `train.py`.
- **Attach existing Kaggle Datasets or Competitions:**
  ```bash
  krun run --gpu P100 \
    --dataset username/my-kaggle-dataset \
    --competition titanic \
    train.py
  ```
  Attached sources are mounted at `/kaggle/input/<slug>/`.

---

## Optional Project Config (`krc.json` & `.krcignore`)

If you want to commit default run settings for a repository:

```bash
krun init --gpu P100 --entrypoint train.py
```

This creates `krc.json` and `.krcignore`:

```json
{
  "kernel_slug": "your-username/my-dl-project",
  "title": "My Dl Project",
  "entrypoint": "train.py",
  "args": ["--epochs", "10"],
  "enable_gpu": true,
  "gpu_type": "P100",
  "machine_shape": "",
  "enable_tpu": false,
  "enable_internet": true,
  "is_private": true,
  "install_requirements": true,
  "requirements_file": "requirements.txt",
  "output_dir": "outputs",
  "datasets": [],
  "competitions": [],
  "kernels": []
}
```

---

## Development & Publishing to PyPI

```bash
# Run the unit & integration test suite
python3 -m unittest discover -s tests -v

# Build wheel (.whl) and source distribution (.tar.gz)
uv build

# Publish to PyPI (or push a `v0.1.0` tag via the included GitHub Actions workflow)
uv publish
```

## License

MIT — see [LICENSE](LICENSE).

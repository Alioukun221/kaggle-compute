# Kaggle Compute (`krun`)

**Use Kaggle's free GPUs (`2xT4`, ~30 hours/week) and TPUs as remote compute for your local Python and deep learning projects in a single CLI command.**

```bash
krun run --gpu T4 train.py
```

<p align="center">
  <img src="https://raw.githubusercontent.com/Alioukun221/kaggle-compute/main/docs/krun-architecture.svg" alt="How krun works: your machine sends code and data to Kaggle, Kaggle trains on a free GPU or TPU, and krun pulls the results back" width="100%">
</p>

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
uvx kaggle-compute --gpu T4 train.py
```

With **`pip`**:
```bash
pip install kaggle-compute
```

> **CLI binaries:** Installing `kaggle-compute` provides **`krun`** (as well as **`kaggle-compute`** and **`krc`** aliases), avoiding any binary collision with the official `kaggle` CLI.

---

## Why `krun`?

- **Free GPU and TPU selection:** Target Kaggle's free accelerators directly from your terminal (`--gpu 2xT4` / `--gpu T4`, `--tpu`, or `--cpu`).
- **Zero config required:** Run `krun run --gpu T4 train.py` inside any local directory without creating configuration files first.
- **Multi-file project bundling:** Automatically packages your entire local codebase (`src/`, `configs/`, `requirements.txt`, or `.ipynb` notebooks) while excluding `.venv`, `.git`, and old checkpoints.
- **Quota used only while your script runs:** Jobs run as regular Kaggle batch kernels, through the same API as the official `kaggle` CLI (no SSH tunnel). Once the script ends, the session ends, even if you close your laptop.
- **Automatic artifact and clean log sync:** Only newly created or modified files (`checkpoints/best_model.pt`, `metrics.json`, plots...) are downloaded to `./outputs/`, alongside sanitized execution logs.
- **Zero external dependencies:** Pure Python standard library (Python 3.9+). Tested on Linux, macOS and Windows.

---

## Scope: compute only

`krun` is meant for one workflow: you prepare everything locally (data pipeline, model, training script), then borrow Kaggle's compute to run the training. It does **not** preprocess or manage your data. Small files travel with your code; larger data goes through a private Kaggle Dataset (`krun data push`), or a download inside your script.

Things to know:
- **Kaggle's limits apply:** free GPU/TPU quota, session time limits, and phone verification of your account. `krun` cannot change them.
- **Code bundle limit (about 750 KB compressed):** Kaggle rejects a kernel whose source is 1 MB or more, and your project travels inside that source. Only code and small files fit. For anything bigger, use a private Kaggle Dataset (see below) or download the data from your script.
- **Depends on Kaggle's API:** `krun` calls the same API as the official CLI, but Kaggle does not guarantee it stays stable. If a Kaggle update breaks `krun`, please open an issue.

### Larger data: use a private Kaggle Dataset

Preprocess locally, put the ready-to-use files (tensors, `.npy`, `.parquet`...) in a folder (`./data` by default), then publish it once as a private dataset:

```bash
pip install "kaggle-compute[kaggle-cli]"   # or just `pip install kaggle`: only this command needs it (it does the upload)
krun data push                # uploads ./data (creates the dataset, or a new version if it exists)
krun data push ./my-folder --name your-username/my-data -m "v2"
```

Then list the dataset in `krc.json`:

```json
{ "datasets": ["your-username/my-data"], "data_dir": "data" }
```

In your training script, read the data from `KRC_DATA_DIR`. `krun` sets it to the local `data_dir` for `krun check`, and to the dataset's mount point on Kaggle (`/kaggle/input/datasets/<owner>/<dataset-name>`), so the same code runs in both places:

```python
import os
from pathlib import Path

data_dir = Path(os.environ.get("KRC_DATA_DIR", "data"))   # "data" when you run `python train.py` yourself
train = torch.load(data_dir / "train.pt")
```

Notes:
- With `datasets` set, the local `data_dir` is **not** bundled with your code (it would exceed the size limit). Keep raw downloads outside the project folder, or add them to `exclude` in `krc.json` (for example `"data_raw"`): anything else in the folder counts toward the code size limit.
- The dataset is uploaded once and reused by every run, and no extra token is needed (a private Hugging Face token, for instance, would otherwise end up in your kernel's source).
- `krun data push` was tested with `kaggle` 2.2.5, which needs Python 3.11 or newer. The rest of `krun` works on Python 3.9+.
- `krun data push` looks for the `kaggle` command on your `PATH`. If it says the Kaggle CLI is missing although it is installed in a virtual environment, activate that environment first (or add its `bin` folder to `PATH`).
- Sub-folders are zipped for upload and extracted by Kaggle. If you list several datasets, `KRC_DATA_DIR` points to the first one; use the full `/kaggle/input/datasets/...` path for the others.
- Keep your results in the folder given by `KRC_OUTPUT_DIR`, and `krun pull` brings them back.

---

## Quickstart

### Step 1 — Configure your Kaggle API token (one-time setup)

1. Go to **[https://www.kaggle.com/settings](https://www.kaggle.com/settings)**.
   > **Important:** Make sure your Kaggle account is **phone-verified** in Settings — Kaggle requires phone verification to enable free GPU accelerators and Internet access inside Kernels.
2. Scroll to the **API** section and click **Create New Token** to generate a personal `KGAT_...` token (or download `kaggle.json`).
3. Save your token locally (stored in `~/.kaggle/`, with `chmod 600` permissions on Linux and macOS) using any of the options below:

```bash
# Option A (recommended): Interactive hidden prompt (keeps your token out of shell history)
krun auth -i --online

# Option B: Direct one-liner with a KGAT_... token (username is auto-detected if omitted)
krun auth --token KGAT_your_token_here --online

# Option C: Import from a downloaded kaggle.json file
krun auth --from-file ~/Downloads/kaggle.json --online
```

- **CI/CD and Docker:** Set `export KAGGLE_API_TOKEN=KGAT_...` (or `KAGGLE_USERNAME` + `KAGGLE_KEY`) — no `krun auth` step needed.
- **Already using Kaggle locally?** If `~/.kaggle/access_token` or `~/.kaggle/kaggle.json` already exists on your machine, `krun` detects it automatically.
- **Log out / shared machine cleanup:** Run `krun auth --logout` to delete local credentials.

---

### Step 2 — Run training on Kaggle's free accelerators

```bash
# Run train.py on dual NVIDIA Tesla T4 (2x 16 GB VRAM) and forward arguments
krun run --gpu T4 train.py
krun run --gpu 2xT4 train.py --epochs 20 --lr 3e-4

# Run on a Kaggle TPU instead
krun run --tpu train.py

# Shorthand (you can omit `run`)
krun --gpu T4 train.py --epochs 20

# Smoke-test your multi-file bundle locally in 1 second (0 GPU quota used)
krun check train.py --epochs 1

# Detached mode: start training on Kaggle in the background and close your laptop
krun run --gpu T4 --no-wait train.py --epochs 50

# Check remote progress and pull weights + logs later
krun status --watch
krun pull --print-logs
krun logs
krun history
```

### Supported free Kaggle hardware

| CLI flag | Allocated Kaggle compute |
| :--- | :--- |
| `--gpu 2xT4` *(or `--gpu T4`, or `--gpu`)* | 2× NVIDIA Tesla T4 (2× 16 GB VRAM, `NvidiaTeslaT4`) |
| `--tpu` *(or `--tpu v5e8`)* | TPU v5e-8 *(experimental: Kaggle accepts the job, but it may wait a long time in the queue)* |
| `--cpu` | CPU-only worker (preserves your 30h/week GPU quota) |

> **P100 retired:** Kaggle no longer offers the P100. `--gpu P100` (and old `krc.json` files) still work but fall back to `2xT4` with a warning.

---

## Optional project config (`krc.json` and `.krcignore`)

`krun run train.py` works without any config file. If you want to save default settings for a repository, run `krun init` (for example `krun init --gpu T4 --entrypoint train.py`). It creates `krc.json` and `.krcignore`.

Here is what `krun init` writes for a folder named `my-dl-project` (the `exclude` list is shortened here):

```json
{
  "kernel_slug": "your-username/my-dl-project",
  "title": "My Dl Project",
  "entrypoint": "train.py",
  "args": [],
  "enable_gpu": true,
  "gpu_type": "2xT4",
  "machine_shape": "NvidiaTeslaT4",
  "enable_tpu": false,
  "enable_internet": true,
  "is_private": true,
  "install_requirements": true,
  "requirements_file": "requirements.txt",
  "output_dir": "outputs",
  "data_dir": "data",
  "datasets": [],
  "competitions": [],
  "kernels": [],
  "exclude": [".git", ".venv", "__pycache__", "outputs", "..."]
}
```

### Where the values come from

| Field | How it is chosen |
| :--- | :--- |
| `kernel_slug` | `<your-username>/<project-name>`. The username comes from `--username`, otherwise from your saved Kaggle credentials. The project name comes from `--slug`, otherwise from **the name of your project folder**, lowercased, with every run of other characters turned into a hyphen (the folder `My Project_2026` becomes `my-project-2026`). |
| `title` | `--title`, otherwise built from the project name with a capital letter on each word. You can set any title you like, as long as it turns into the same project name once lowercased and hyphenated: Kaggle builds the notebook's address from the title. |
| `entrypoint` | `--entrypoint`, otherwise the first of `train.py`, `main.py`, `run.py`, `finetune.py`, then the first notebook, then the first `.py` file. |
| `enable_gpu`, `gpu_type`, `enable_tpu` | `--gpu`, `--tpu` or `--cpu`. The default is the `2xT4` GPU. |
| `enable_internet`, `is_private` | On and private by default. Use `--no-internet` and `--public` to change them. |
| `output_dir` | `--output-dir`, otherwise `outputs`. |
| `data_dir`, `datasets` | Not set by `krun init`. See [Larger data](#larger-data-use-a-private-kaggle-dataset). |

Without a `krc.json`, `krun run` applies the same rules on the fly: the project name comes from the folder name, and your username is detected from your credentials.

Files that commonly hold credentials (`.env`, `*.pem`, `*.key`, `kaggle.json`, `id_rsa`...) are **never** sent to Kaggle, whatever your `exclude` list says.

---

## Development and publishing to PyPI

```bash
# Run the unit & integration test suite
python3 -m unittest discover -s tests -v

# Build wheel (.whl) and source distribution (.tar.gz)
uv build

# Publish to PyPI (or push a `v*` tag via the included GitHub Actions workflow)
uv publish
```

## License

MIT — see [LICENSE](LICENSE).

# Modal Compute

Runs Python (GPU T4) on Modal from GitHub Actions.

## Setup

Add these repository secrets (Settings -> Secrets and variables -> Actions):

- `MODAL_TOKEN_ID` — Modal API token ID (from modal.com/settings -> API tokens)
- `MODAL_TOKEN_SECRET` — Modal API token secret

## Run

Actions -> **modal-compute** -> **Run workflow**.

The log prints a JSON line with `torch`, `cuda_available`, `device`, `gpu_count`, `matmul_mean`, `numpy_sum`.

Edit `modal_app.py` to change what gets computed. `gpu="T4"` can be changed to another Modal GPU (see modal.com/pricing).

# Modal Compute

Runs Python (GPU T4) on Modal from GitHub Actions.

## Setup

Add these repository secrets (Settings -> Secrets and variables -> Actions):

- `MODAL_TOKEN_ID` — Modal API token ID (from modal.com/settings -> API tokens)
- `MODAL_TOKEN_SECRET` — Modal API token secret

## Run

Actions -> **modal-compute** -> **Run workflow**.

The log prints a JSON line with `cuda_available`, `numpy_sum`, `python`, `torch`.

`modal_app.py` runs `cpu_check` (no GPU, works without a payment method). Modal requires a payment method on the account to run GPU functions: after adding one, run `modal run modal_gpu.py` instead (T4 GPU test).

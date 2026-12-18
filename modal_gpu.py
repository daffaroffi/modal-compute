import modal

app = modal.App("freemilk-compute-gpu")
image = modal.Image.debian_slim().pip_install("numpy", "torch")


@app.function(image=image, gpu="T4", timeout=600)
def gpu_check():
    import json

    import numpy as np
    import torch

    info = {
        "torch": str(torch.__version__),
        "cuda_available": bool(torch.cuda.is_available()),
        "device": str(torch.cuda.get_device_name(0)) if torch.cuda.is_available() else None,
        "gpu_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
    }
    if torch.cuda.is_available():
        x = torch.randn(2048, 2048, device="cuda")
        info["matmul_mean"] = float((x @ x).mean().item())
    arr = np.random.default_rng(0).normal(size=(2000, 2000))
    info["numpy_sum"] = float(arr.sum())
    out = json.dumps(info)
    print(out)
    return out


@app.local_entrypoint()
def main():
    print(gpu_check.remote())

import modal

app = modal.App("freemilk-compute")
image = modal.Image.debian_slim().pip_install("numpy", "torch")


@app.function(image=image, gpu="T4", timeout=600)
def gpu_check():
    import json

    import numpy as np
    import torch

    info = {
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
    }
    if torch.cuda.is_available():
        x = torch.randn(2048, 2048, device="cuda")
        info["matmul_mean"] = float((x @ x).mean().item())
    arr = np.random.default_rng(0).normal(size=(2000, 2000))
    info["numpy_sum"] = float(arr.sum())
    print(json.dumps(info))
    return info


@app.function(image=image, timeout=600)
def cpu_check():
    import json
    import platform

    import numpy as np
    import torch

    arr = np.random.default_rng(0).normal(size=(2000, 2000))
    info = {
        "cuda_available": torch.cuda.is_available(),
        "numpy_sum": float(arr.sum()),
        "python": platform.python_version(),
        "torch": torch.__version__,
    }
    print(json.dumps(info))
    return info


@app.local_entrypoint()
def main():
    print(cpu_check.remote())

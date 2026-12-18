import modal

app = modal.App("freemilk-compute")
image = modal.Image.debian_slim().pip_install("numpy", "torch")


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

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
        "cuda_available": bool(torch.cuda.is_available()),
        "numpy_sum": float(arr.sum()),
        "python": str(platform.python_version()),
        "torch": str(torch.__version__),
    }
    out = json.dumps(info)
    print(out)
    return out


@app.local_entrypoint()
def main():
    print(cpu_check.remote())

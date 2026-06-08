# Version: 1.0.0
# Co-authored-by: Fabián Alonso Gómez Quesada <Alonso11> and GLM (opencode-go/glm-5.1)

"""Hardware detection utilities.

Auto-selects the best available device:
  1. CUDA (NVIDIA GPU)
  2. MPS (Apple Silicon)
  3. CPU (fallback)

Usage:
    from env_utils import get_device, device_summary
    device = get_device()
    print(device_summary())
"""

from __future__ import annotations

import torch


def get_device() -> torch.device:
    """Return the best available torch device.

    Priority: CUDA > MPS > CPU.
    """
    if torch.cuda.is_available():
        return torch.device(f"cuda:{torch.cuda.current_device()}")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_summary() -> dict[str, str | int | bool]:
    """Return a dict with device information for logging."""
    info: dict[str, str | int | bool] = {
        "torch_version": torch.__version__,
        "device": str(get_device()),
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda or "N/A",
    }

    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_count"] = torch.cuda.device_count()
        info["compute_capability"] = f"{torch.cuda.get_device_capability(0)}"

    return info


def print_device_info() -> None:
    """Print a human-readable device summary."""
    info = device_summary()
    print(f"PyTorch {info['torch_version']}")
    print(f"Device: {info['device']}")
    print(f"CUDA:   {info['cuda_available']} (v{info['cuda_version']})")
    if info.get("gpu_name"):
        print(f"GPU:    {info['gpu_name']} x{info['gpu_count']}")
        print(f"CC:     {info['compute_capability']}")


if __name__ == "__main__":
    print_device_info()

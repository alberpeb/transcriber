"""Hardware detection and device selection. Standard library only."""

import subprocess


def parse_nvidia_smi(text):
    """First GPU from `nvidia-smi --query-gpu=name,memory.total,driver_version`."""
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3 and parts[0]:
            try:
                vram = int(float(parts[1]))
            except ValueError:
                vram = 0
            return {"name": parts[0], "vram_mb": vram, "driver": parts[2]}
    return None


def nvidia_gpu():
    """NVIDIA GPU details, or None if there is none (or the driver is not working)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            check=True, timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return parse_nvidia_smi(out.stdout)


def asr_device(force_cpu, system, has_nvidia, has_cuda_libs):
    """ctranslate2 only uses a GPU through CUDA: on macOS it always runs on CPU."""
    if force_cpu or system == "Darwin":
        return "cpu"
    return "cuda" if has_nvidia and has_cuda_libs else "cpu"


def diar_device(force_cpu, system, machine, has_nvidia):
    """pyannote uses CUDA with NVIDIA and MPS on Apple Silicon."""
    if force_cpu:
        return "cpu"
    if system == "Darwin":
        return "mps" if machine == "arm64" else "cpu"
    return "cuda" if has_nvidia else "cpu"


def torch_backend(system, has_nvidia):
    """Value of `uv pip install --torch-backend` for the diarization environment.

    None keeps the default torch from PyPI: on Linux it already ships with CUDA
    and on macOS with MPS. On Windows the PyPI one is CPU only, so with NVIDIA it
    is reinstalled from the PyTorch index; "auto" makes uv pick the CUDA build
    from the driver reported by nvidia-smi.
    """
    return "auto" if system == "Windows" and has_nvidia else None

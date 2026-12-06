import pytest

from transcriber import envs, hardware
from transcriber._diar import batch_size_for, resolve_device
from transcriber.doctor import MISSING, OK, WARN, gated_check


def test_parse_nvidia_smi():
    gpu = hardware.parse_nvidia_smi("NVIDIA GeForce RTX 5070 Ti, 16303, 617.42\n")
    assert gpu == {"name": "NVIDIA GeForce RTX 5070 Ti", "vram_mb": 16303, "driver": "617.42"}
    two = "NVIDIA GeForce GTX 1650, 4096, 580.95.05\nNVIDIA RTX A2000, 12282, 580.95.05\n"
    assert hardware.parse_nvidia_smi(two)["vram_mb"] == 4096
    assert hardware.parse_nvidia_smi("") is None
    assert hardware.parse_nvidia_smi("No devices were found\n") is None


@pytest.mark.parametrize("force_cpu, system, nvidia, libs, expected", [
    (False, "Linux", True, True, "cuda"),
    (False, "Windows", True, True, "cuda"),
    (True, "Linux", True, True, "cpu"),          # --cpu
    (False, "Linux", True, False, "cpu"),        # GPU present but the env has no cuBLAS
    (False, "Linux", False, True, "cpu"),        # libraries without a GPU (or a dead driver)
    (False, "Darwin", False, False, "cpu"),
    (False, "Darwin", True, True, "cpu"),        # ctranslate2 has no GPU on macOS
])
def test_asr_device(force_cpu, system, nvidia, libs, expected):
    assert hardware.asr_device(force_cpu, system, nvidia, libs) == expected


@pytest.mark.parametrize("force_cpu, system, machine, nvidia, expected", [
    (False, "Linux", "x86_64", True, "cuda"),
    (False, "Windows", "AMD64", True, "cuda"),
    (False, "Linux", "x86_64", False, "cpu"),
    (False, "Darwin", "arm64", False, "mps"),    # Apple Silicon
    (False, "Darwin", "x86_64", False, "cpu"),   # Intel Mac
    (True, "Darwin", "arm64", False, "cpu"),
    (True, "Windows", "AMD64", True, "cpu"),
])
def test_diar_device(force_cpu, system, machine, nvidia, expected):
    assert hardware.diar_device(force_cpu, system, machine, nvidia) == expected


def test_torch_backend_only_needed_on_windows_with_nvidia():
    assert hardware.torch_backend("Windows", True) == "auto"
    assert hardware.torch_backend("Windows", False) is None
    assert hardware.torch_backend("Linux", True) is None       # PyPI's already has CUDA
    assert hardware.torch_backend("Darwin", False) is None


GPU = {"name": "RTX", "vram_mb": 16000, "driver": "617.42"}


def test_plan_nvidia_on_linux_and_windows():
    linux = envs.plan("Linux", "x86_64", GPU)
    assert "nvidia-cublas-cu12" in linux["asr"] and "nvidia-cudnn-cu12" in linux["asr"]
    assert linux["torch_backend"] is None
    assert (linux["asr_device"], linux["diar_device"]) == ("cuda", "cuda")

    windows = envs.plan("Windows", "AMD64", GPU)
    assert "nvidia-cublas-cu12" in windows["asr"]
    assert windows["torch_backend"] == "auto"
    assert envs.plan("Windows", "AMD64", GPU, torch_backend="cu128")["torch_backend"] == "cu128"


def test_plan_without_gpu_or_forcing_cpu_does_not_install_cuda():
    for plan in (envs.plan("Linux", "x86_64", None), envs.plan("Windows", "AMD64", GPU, True)):
        assert not any(p.startswith("nvidia-") for p in plan["asr"])
        assert plan["torch_backend"] is None
        assert (plan["asr_device"], plan["diar_device"]) == ("cpu", "cpu")


def test_plan_macos():
    plan = envs.plan("Darwin", "arm64", None)
    assert not any(p.startswith("nvidia-") for p in plan["asr"])
    assert (plan["asr_device"], plan["diar_device"]) == ("cpu", "mps")


def test_plan_always_two_environments_and_pyannote_4():
    plan = envs.plan("Linux", "x86_64", GPU)
    assert any(p.startswith("faster-whisper") for p in plan["asr"])
    assert "pyannote.audio>=4" in plan["diar"]
    assert not any("pyannote" in p or "torch" in p for p in plan["asr"])
    assert not any("whisper" in p or "nvidia" in p for p in plan["diar"])


def test_batch_size_drops_on_small_gpus():
    assert batch_size_for(4.0, 32) == 8         # the 4 GB GTX
    assert batch_size_for(5.9, 32) == 8
    assert batch_size_for(16.0, 32) is None     # the model's own is kept
    assert batch_size_for(None, 32) is None     # CPU or MPS
    assert batch_size_for(4.0, 32, override="2") == 2
    assert batch_size_for(16.0, 32, override="64") == 64
    assert batch_size_for(4.0, 32, override="") == 8


def test_batch_size_never_raises_the_model_value():
    assert batch_size_for(4.0, 8) is None
    assert batch_size_for(4.0, 1) is None
    assert batch_size_for(4.0, None) is None


def test_resolve_device_falls_back_to_cpu_if_torch_lacks_it():
    assert resolve_device("cuda", cuda_ok=True, mps_ok=False) == "cuda"
    assert resolve_device("cuda", cuda_ok=False, mps_ok=False) == "cpu"
    assert resolve_device("mps", cuda_ok=False, mps_ok=True) == "mps"
    assert resolve_device("mps", cuda_ok=False, mps_ok=False) == "cpu"
    assert resolve_device("cpu", cuda_ok=True, mps_ok=True) == "cpu"


def test_gated_check():
    assert gated_check(200)[0] == OK
    assert gated_check(302)[0] == OK            # redirect to the file: access granted
    assert gated_check(401)[0] == MISSING
    state, detail = gated_check(403)
    assert state == MISSING and "pyannote/speaker-diarization-community-1" in detail
    assert gated_check(None)[0] == WARN
    assert gated_check(500)[0] == WARN

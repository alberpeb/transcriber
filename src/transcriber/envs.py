"""`transcriber setup`: creates the two isolated environments with uv.

There are two on purpose, on all three platforms: ctranslate2 (Whisper) needs
CUDA 12 and the torch that pyannote brings ships with another CUDA. In the same
environment they blow up with CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH.
"""

import json
import platform
import shutil
import subprocess
from importlib import resources

from . import hardware, paths
from .util import ffmpeg_hint, log, token_hint

PYTHON = "3.12"
ASR_PACKAGES = ["faster-whisper>=1.1"]
ASR_CUDA = ["nvidia-cublas-cu12", "nvidia-cudnn-cu12"]
# pyannote 4 is the first one with the community-1 model and the DiarizeOutput
# result. Without the floor, uv can resolve an old 3.x that does not import with
# the current torch.
DIAR_PACKAGES = ["pyannote.audio>=4", "pydub"]

PROBE_ASR = (
    "import json, faster_whisper, ctranslate2\n"
    "try:\n    n = ctranslate2.get_cuda_device_count()\n"
    "except Exception:\n    n = 0\n"
    "print(json.dumps({'faster_whisper': faster_whisper.__version__,"
    " 'ctranslate2': ctranslate2.__version__, 'cuda': n > 0}))"
)
PROBE_DIAR = (
    "import json, warnings\n"
    "warnings.simplefilter('ignore')\n"
    "import torch\n"
    "import pyannote.audio as pa\n"
    "mps = getattr(torch.backends, 'mps', None)\n"
    "print(json.dumps({'pyannote': pa.__version__, 'torch': torch.__version__,"
    " 'cuda': torch.cuda.is_available(),"
    " 'mps': bool(mps and mps.is_available())}))"
)


def plan(system, machine, gpu, force_cpu=False, torch_backend=None):
    """What goes into each environment for this hardware. Pure function."""
    nvidia = gpu is not None and not force_cpu and system != "Darwin"
    return {
        "asr": ASR_PACKAGES + (ASR_CUDA if nvidia else []),
        "diar": list(DIAR_PACKAGES),
        "torch_backend": torch_backend or hardware.torch_backend(system, nvidia),
        "asr_device": "cuda" if nvidia else "cpu",
        "diar_device": hardware.diar_device(force_cpu, system, machine, gpu is not None),
    }


def uv(*args):
    subprocess.run(["uv", *[str(a) for a in args]], check=True)


def probe(python, code, env=None, timeout=300):
    """Run `code` in an environment and return the JSON it prints, or {'error': ...}."""
    try:
        out = subprocess.run(
            [str(python), "-c", code], capture_output=True, text=True,
            encoding="utf-8", errors="replace", env=env, timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError) as e:
        return {"error": f"{type(e).__name__}: {e}"}
    lines = out.stdout.strip().splitlines()
    if out.returncode != 0 or not lines:
        detail = (out.stderr or out.stdout).strip().splitlines()
        return {"error": detail[-1] if detail else f"exit code {out.returncode}"}
    try:
        return json.loads(lines[-1])
    except ValueError:
        return {"error": lines[-1]}


def probe_asr(python):
    return probe(python, PROBE_ASR, env=paths.asr_child_env(python))


def probe_diar(python):
    return probe(python, PROBE_DIAR)


def create_env(target, packages):
    if target.exists():
        shutil.rmtree(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    uv("venv", "--python", PYTHON, target)
    python = paths.venv_python(target)
    uv("pip", "install", "--python", python, *packages)
    return python


def installed_version(python, dist):
    out = subprocess.run(
        [str(python), "-c",
         f"import importlib.metadata as m; print(m.version('{dist}'))"],
        capture_output=True, text=True, encoding="utf-8", check=True,
    )
    return out.stdout.strip().split("+")[0]


def swap_torch(python, backend):
    """Replace torch and torchaudio with the `backend` build, same version.

    It is a second step, and not `--torch-backend` on the whole install, because
    uv would also take torchcodec (a pyannote dependency) to the PyTorch index,
    and there are no CUDA torchcodec wheels for Windows there.
    """
    pins = [f"{d}=={installed_version(python, d)}" for d in ("torch", "torchaudio")]
    try:
        uv("pip", "install", "--python", python, "--no-deps",
           "--reinstall-package", "torch", "--reinstall-package", "torchaudio",
           *pins, "--torch-backend", backend)
    except subprocess.CalledProcessError:
        log(f"Warning: could not install {' '.join(pins)} with --torch-backend {backend}. "
            "The diarization environment stays on CPU. Try another value: "
            "transcriber setup --force --torch-backend cu128")
        return False
    return True


def copy_context_example():
    target = paths.context_path()
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    example = resources.files(paths.APP) / "context.example.md"
    target.write_text(example.read_text(encoding="utf-8"), encoding="utf-8")
    log(f"==> {target} (copied from the example: edit it)")


def main(args):
    if shutil.which("uv") is None:
        raise SystemExit("uv is not on the PATH. Install it from https://docs.astral.sh/uv/")

    system, machine = platform.system(), platform.machine()
    gpu = hardware.nvidia_gpu()
    todo = plan(system, machine, gpu, args.cpu, args.torch_backend)

    if gpu:
        log(f"GPU: {gpu['name']}, {gpu['vram_mb']} MB, driver {gpu['driver']}")
    elif system == "Darwin":
        log("macOS: Whisper runs on CPU (ctranslate2 does not use the Apple GPU); "
            f"diarization on {todo['diar_device']}.")
    else:
        log("No NVIDIA GPU: everything runs on CPU, about 20 times slower.")

    labels = {"asr": "Whisper (ASR)", "diar": "pyannote (speaker diarization)"}
    for kind in ("asr", "diar"):
        python, origin = paths.find_env(kind)
        if origin == "variable":
            log(f"==> {labels[kind]}: using {python} ({paths.PYTHON_VAR[kind]}); "
                "leaving it alone.")
            continue
        if origin == "uv tool" and not args.force:
            log(f"==> {labels[kind]}: still using the v0.1 `uv tool` environment\n"
                f"    {python}\n    To create the new one: transcriber setup --force")
            continue
        if origin == "setup" and not args.force:
            log(f"==> {labels[kind]}: already exists ({python}). --force rebuilds it.")
            continue

        target = paths.data_dir() / "envs" / kind
        log(f"==> {labels[kind]}: creating {target}")
        python = create_env(target, todo[kind])
        if kind == "diar" and todo["torch_backend"]:
            log(f"==> torch with GPU (--torch-backend {todo['torch_backend']})")
            swap_torch(python, todo["torch_backend"])

        info = probe_asr(python) if kind == "asr" else probe_diar(python)
        if "error" in info:
            raise SystemExit(f"The environment is broken: {info['error']}")
        log("    " + ", ".join(f"{k} {v}" for k, v in info.items()))

    copy_context_example()

    pending = []
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pending.append(f"Install ffmpeg: {ffmpeg_hint(system)}")
    if paths.hf_token()[0] is None:
        pending.append(
            "Accept the model conditions at "
            "https://huggingface.co/pyannote/speaker-diarization-community-1,\n"
            "    create a read token at https://huggingface.co/settings/tokens and set it:\n"
            f"    {token_hint(system)}"
        )
    if pending:
        log("\nStill to do:")
        for i, item in enumerate(pending, 1):
            log(f"  {i}. {item}")
    log("\nDone. Check everything with: transcriber doctor")
    return 0

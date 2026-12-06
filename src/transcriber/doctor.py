"""`transcriber doctor`: checks the installation and says, one line per item,
what is missing and how to fix it."""

import platform
import shutil
import subprocess
import urllib.error
import urllib.request

from . import envs, hardware, paths
from ._diar import MODEL
from .util import ffmpeg_hint, token_hint

OK, WARN, MISSING = "ok", "warn", "missing"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Does not follow redirects, so the token is never sent to another host."""

    def redirect_request(self, *args, **kwargs):
        return None


def gated_status(token, timeout=15):
    """HTTP code when requesting a file of the gated model; None if offline."""
    request = urllib.request.Request(
        f"https://huggingface.co/{MODEL}/resolve/main/config.yaml",
        method="HEAD",
        headers={"Authorization": f"Bearer {token}", "User-Agent": "transcriber-doctor"},
    )
    try:
        with urllib.request.build_opener(_NoRedirect).open(request, timeout=timeout) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code
    except (urllib.error.URLError, OSError):
        return None


def gated_check(status):
    """Translate the HTTP code into (state, detail). Pure function."""
    url = f"https://huggingface.co/{MODEL}"
    if status is None:
        return WARN, "could not reach huggingface.co (offline?)"
    if 200 <= status < 400:
        return OK, "access granted"
    if status == 401:
        return MISSING, ("the token is not valid: create another one at "
                         "https://huggingface.co/settings/tokens")
    if status == 403:
        return MISSING, f"sign in and accept the conditions at {url}"
    return WARN, f"unexpected response from huggingface.co (HTTP {status})"


def uv_version():
    try:
        out = subprocess.run(["uv", "--version"], capture_output=True, text=True,
                             encoding="utf-8", check=True, timeout=20)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def checks():
    """List of (state, name, detail)."""
    system, machine = platform.system(), platform.machine()
    rows = []

    for tool in ("ffmpeg", "ffprobe"):
        exe = shutil.which(tool)
        rows.append((OK, tool, exe) if exe else (MISSING, tool, ffmpeg_hint(system)))

    uv = uv_version()
    rows.append((OK, "uv", uv) if uv else
                (WARN, "uv", "not on the PATH (needed for `transcriber setup`): "
                             "https://docs.astral.sh/uv/"))

    gpu = hardware.nvidia_gpu()
    if gpu:
        rows.append((OK, "GPU", f"{gpu['name']}, {gpu['vram_mb']} MB, driver {gpu['driver']}"))
    elif system == "Darwin":
        chip = "Apple Silicon (MPS for diarization)" if machine == "arm64" else "Intel (all CPU)"
        rows.append((OK, "GPU", chip))
    else:
        rows.append((WARN, "GPU", "no NVIDIA: everything runs on CPU, about 20 times slower"))

    asr_python, asr_origin = paths.find_env("asr")
    asr_info = {}
    if asr_python is None:
        rows.append((MISSING, "Whisper env", "run: transcriber setup"))
    else:
        asr_info = envs.probe_asr(asr_python)
        if "error" in asr_info:
            rows.append((MISSING, "Whisper env",
                         f"{asr_python} does not work ({asr_info['error']}): "
                         "transcriber setup --force"))
        else:
            rows.append((OK, "Whisper env",
                         f"faster-whisper {asr_info['faster_whisper']}, ctranslate2 "
                         f"{asr_info['ctranslate2']} — {asr_python} ({asr_origin})"))

    diar_python, diar_origin = paths.find_env("diar")
    diar_info = {}
    if diar_python is None:
        rows.append((MISSING, "diarization env", "run: transcriber setup"))
    else:
        diar_info = envs.probe_diar(diar_python)
        if "error" in diar_info:
            rows.append((MISSING, "diarization env",
                         f"{diar_python} does not work ({diar_info['error']}): "
                         "transcriber setup --force"))
        else:
            rows.append((OK, "diarization env",
                         f"pyannote {diar_info['pyannote']}, torch {diar_info['torch']} "
                         f"— {diar_python} ({diar_origin})"))

    if asr_python is not None and diar_python is not None:
        asr_dev = hardware.asr_device(
            False, system, gpu is not None,
            paths.has_cuda_libs(paths.env_dir_of(asr_python), system),
        )
        diar_dev = hardware.diar_device(False, system, machine, gpu is not None)
        if diar_dev == "cuda" and not diar_info.get("cuda", True):
            diar_dev = "cpu"
        if diar_dev == "mps" and not diar_info.get("mps", True):
            diar_dev = "cpu"
        detail = f"Whisper: {asr_dev} · diarization: {diar_dev}"
        wasted = gpu is not None and "cpu" in (asr_dev, diar_dev)
        if wasted:
            detail += (" — there is a GPU but one environment does not use it: "
                       "transcriber setup --force")
        rows.append((WARN if wasted else OK, "device", detail))

    token, origin = paths.hf_token()
    if token is None:
        rows.append((MISSING, "HuggingFace token", token_hint(system)))
        rows.append((WARN, "diarization model", "cannot check access without a token"))
    else:
        rows.append((OK, "HuggingFace token", origin))
        state, detail = gated_check(gated_status(token))
        rows.append((state, "diarization model", detail))

    claude = shutil.which("claude")
    rows.append((OK, "claude", claude) if claude else
                (WARN, "claude", "not on the PATH: step 4 (names) is skipped and the raw "
                                 "version stays"))

    context = paths.context_path()
    rows.append((OK, "context", str(context)) if context.exists() else
                (WARN, "context", f"{context} does not exist (optional; `transcriber setup` "
                                  "copies an example)"))
    return rows


def main(args):
    rows = checks()
    width = max(len(name) for _, name, _ in rows)
    for state, name, detail in rows:
        print(f"[{state:^7}] {name:<{width}}  {detail}")
    missing = sum(1 for state, _, _ in rows if state == MISSING)
    print()
    print("All good." if not missing
          else f"{missing} item(s) marked [missing] still need fixing.")
    return 1 if missing else 0

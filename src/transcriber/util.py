"""Helpers shared by the commands. Standard library only."""

import platform
import shutil
import subprocess
import sys
from pathlib import Path


def utf8_console():
    """On Windows the console is cp1252 and breaks on accents and ñ."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def hhmmss(sec):
    h, rem = divmod(int(sec), 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def srt_time(sec, sep=","):
    ms = int(round(sec * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def ffmpeg_hint(system=None):
    system = system or platform.system()
    if system == "Windows":
        return "winget install Gyan.FFmpeg  (then open a new terminal)"
    if system == "Darwin":
        return "brew install ffmpeg"
    return "sudo dnf install ffmpeg  /  sudo apt install ffmpeg"


def token_hint(system=None):
    system = system or platform.system()
    if system == "Windows":
        how = "setx HF_TOKEN hf_...   (then open a new terminal)"
    elif system == "Darwin":
        how = "echo 'export HF_TOKEN=hf_...' >> ~/.zshrc"
    else:
        how = "echo 'export HF_TOKEN=hf_...' >> ~/.bashrc"
    return f"{how}   — or: hf auth login"


def require(tool):
    """Path of an executable on the PATH, or exit saying how to install it."""
    exe = shutil.which(tool)
    if exe is None:
        hint = ffmpeg_hint() if tool in ("ffmpeg", "ffprobe") else "check the installation"
        raise SystemExit(f"{tool} is not on the PATH. {hint}")
    return exe


def duration_of(path: Path) -> float:
    out = subprocess.run(
        [require("ffprobe"), "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True, encoding="utf-8", check=True,
    )
    return float(out.stdout.strip())


def to_wav16k(src: Path, dst: Path):
    """pyannote and whisper want 16 kHz mono; ffmpeg reads any container."""
    subprocess.run(
        [require("ffmpeg"), "-loglevel", "error", "-y", "-i", str(src),
         "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(dst)],
        check=True,
    )

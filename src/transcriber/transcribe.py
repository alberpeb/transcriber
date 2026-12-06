"""transcribe — turns audio or video into text with Whisper, without diarization.

It uses the same environment and the same ASR step as `transcribe-speakers`,
so it inherits its safeguards: VAD off, language voted over several windows and
retry of the stretches that came out without text.
"""

import argparse
import json
import platform
import tempfile
from pathlib import Path

from . import hardware, paths
from .pipeline import run_asr
from .util import duration_of, log, srt_time, to_wav16k, utf8_console

FORMATS = ("txt", "srt", "vtt", "tsv", "json")

EPILOG = """\
Examples
  transcribe lecture.mp4                     # text next to the video
  transcribe -l es -f srt interview.mkv      # Spanish subtitles
  transcribe -m medium --cpu podcast.mp3
"""


def render(fmt, result):
    """Text of the output file in the requested format. Pure function."""
    segments = [
        {"start": s["start"], "end": s["end"], "text": s["text"].strip()}
        for s in result["segments"]
        if s["text"].strip()
    ]
    if fmt == "txt":
        return "".join(f"{s['text']}\n" for s in segments)
    if fmt == "srt":
        return "".join(
            f"{i}\n{srt_time(s['start'])} --> {srt_time(s['end'])}\n{s['text']}\n\n"
            for i, s in enumerate(segments, 1)
        )
    if fmt == "vtt":
        return "WEBVTT\n\n" + "".join(
            f"{srt_time(s['start'], '.')} --> {srt_time(s['end'], '.')}\n{s['text']}\n\n"
            for s in segments
        )
    if fmt == "tsv":
        return "start\tend\ttext\n" + "".join(
            f"{round(s['start'] * 1000)}\t{round(s['end'] * 1000)}\t"
            f"{s['text'].replace(chr(9), ' ')}\n"
            for s in segments
        )
    if fmt == "json":
        payload = {
            "text": " ".join(s["text"] for s in segments),
            "segments": [
                {"id": i, "start": round(s["start"], 3), "end": round(s["end"], 3),
                 "text": s["text"]}
                for i, s in enumerate(segments)
            ],
            "language": result["language"],
        }
        return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    raise ValueError(f"unknown format: {fmt}")


def write_outputs(result, src: Path, outdir: Path, fmt):
    written = []
    for f in (FORMATS if fmt == "all" else (fmt,)):
        path = outdir / f"{src.stem}.{f}"
        path.write_text(render(f, result), encoding="utf-8")
        written.append(path)
    return written


def transcribe_one(src: Path, python, args, device):
    """Return the result of the ASR step, or None if it failed."""
    seconds = duration_of(src)
    with tempfile.TemporaryDirectory() as tmp:
        wav, out = Path(tmp) / "a.wav", Path(tmp) / "asr.json"
        to_wav16k(src, wav)
        for dev in dict.fromkeys((device, "cpu")):       # GPU and, if it fails, CPU
            code = run_asr(python, wav, out, args.model, dev, seconds,
                           language=args.language, threads=8, check=False)
            if code == 0:
                return json.loads(out.read_text(encoding="utf-8"))
            if dev == "cuda":
                log("transcribe: failed on GPU, retrying on CPU...")
    return None


def main(argv=None):
    utf8_console()
    p = argparse.ArgumentParser(
        prog="transcribe",
        description="Turn audio or video into text with Whisper (no diarization).",
        epilog=EPILOG, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("files", nargs="+", type=Path, metavar="file")
    p.add_argument("-m", "--model", default="large-v3-turbo",
                   help="tiny | base | small | medium | large-v3 | large-v3-turbo "
                        "(default: large-v3-turbo)")
    p.add_argument("-l", "--lang", "--language", dest="language",
                   help="es, en, fr... (default: auto-detect)")
    p.add_argument("-f", "--format", default="txt", choices=(*FORMATS, "all"),
                   help="output format (default: txt)")
    p.add_argument("-o", "--output-dir", type=Path,
                   help="where to write the result (default: next to the file)")
    dev = p.add_mutually_exclusive_group()
    dev.add_argument("--cpu", action="store_true", help="force CPU")
    dev.add_argument("--gpu", "--cuda", dest="gpu", action="store_true", help="force GPU")
    args = p.parse_args(argv)

    python, _ = paths.find_env("asr")
    if python is None:
        raise SystemExit("The Whisper environment is missing. Run: transcriber setup")

    system = platform.system()
    if args.gpu:
        device = "cuda"
    else:
        device = hardware.asr_device(
            args.cpu, system, hardware.nvidia_gpu() is not None,
            paths.has_cuda_libs(paths.env_dir_of(python), system),
        )

    status = 0
    for src in args.files:
        if not src.is_file():
            log(f"transcribe: '{src}' does not exist")
            status = 1
            continue
        log(f"==> {src}  (model {args.model}, {device})")
        result = transcribe_one(src, python, args, device)
        if result is None:
            status = 1
            continue
        outdir = args.output_dir or src.parent
        outdir.mkdir(parents=True, exist_ok=True)
        for path in write_outputs(result, src, outdir, args.format):
            log(str(path))
    return status


if __name__ == "__main__":
    raise SystemExit(main())

"""Transcribe audio/video, tell who is speaking and leave a reviewed version.

Four steps; the heavy ones each run in their own process and environment:

  1. Audio          ffmpeg converts it to 16 kHz mono WAV.
  2. ASR            Whisper (faster-whisper), with recovery of lost stretches.
  3. Diarization    pyannote, which says when the voice changes.
  4. Review         a language model assigns the real names by reading the
                    content, because diarization alone gets it wrong when the
                    recording is poor.

ASR and diarization run separately on purpose: ctranslate2 uses CUDA 12 and
pyannote's torch ships another CUDA, and in the same process their cuDNN
libraries clash. This orchestrator uses only the standard library.
"""

import argparse
import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

from . import hardware, paths
from .util import duration_of, hhmmss, log, srt_time, to_wav16k, token_hint, utf8_console


def vocabulary(context: str) -> str:
    """Terms from the context, to bias recognition towards them."""
    words = []
    for line in context.splitlines():
        line = line.strip()
        if line.startswith("- **"):                      # people's names
            words.append(line.split("**")[1])
        elif line and not line.startswith(("#", "-", ">")) and "," in line:
            words += [w.strip() for w in line.split(",") if 2 < len(w.strip()) < 40]
    seen = list(dict.fromkeys(words))[:60]
    return ", ".join(seen) + "." if seen else ""


def run_worker(python, script, args, step, env=None, check=True):
    """Run a step in its environment. Always an argument list, never a shell."""
    code = subprocess.run(
        [str(python), str(paths.worker(script)), *[str(a) for a in args]], env=env,
    ).returncode
    if code and check:
        raise SystemExit(
            f"{step} failed (exit code {code}). "
            "Run `transcriber doctor` to check the installation."
        )
    return code


def run_asr(python, wav, out, model, device, seconds, language=None, prompt_file=None,
            threads=0, check=True):
    args = [wav, out, "--model", model, "--device", device, "--duration", seconds,
            "--threads", threads]
    if language:
        args += ["--language", language]
    if prompt_file:
        args += ["--prompt", prompt_file]
    return run_worker(python, "_asr.py", args, "Transcription",
                      env=paths.asr_child_env(python), check=check)


def run_diar(python, wav, device, min_spk, max_spk, out):
    return run_worker(
        python, "_diar.py", [wav, device, min_spk or "-", max_spk or "-", out],
        "Speaker diarization",
    )


def speaker_at(turns, start, end):
    """Speaker that overlaps [start, end] the most; if none does, the nearest one."""
    best, best_overlap = None, 0.0
    for t in turns:
        overlap = min(end, t["end"]) - max(start, t["start"])
        if overlap > best_overlap:
            best, best_overlap = t["speaker"], overlap
    if best:
        return best
    mid = (start + end) / 2
    nearest = min(
        turns,
        key=lambda t: 0 if t["start"] <= mid <= t["end"]
        else min(abs(mid - t["start"]), abs(mid - t["end"])),
        default=None,
    )
    return nearest["speaker"] if nearest else None


def group(words, turns):
    """Group consecutive words from the same speaker into blocks."""
    blocks = []
    for w in words:
        spk = speaker_at(turns, w["start"], w["end"])
        if blocks and blocks[-1]["speaker"] == spk:
            blocks[-1]["end"] = w["end"]
            blocks[-1]["text"] += w["word"]
        else:
            blocks.append(
                {"speaker": spk, "start": w["start"], "end": w["end"], "text": w["word"]}
            )
    for b in blocks:
        b["text"] = b["text"].strip()
    return [b for b in blocks if b["text"]]


def write_outputs(blocks, src: Path, outdir: Path, language: str):
    base = outdir / src.stem

    with open(f"{base}.speakers.txt", "w", encoding="utf-8") as f:
        for b in blocks:
            f.write(f"[{hhmmss(b['start'])}] {b['speaker'] or '?'}: {b['text']}\n")

    with open(f"{base}.speakers.srt", "w", encoding="utf-8") as f:
        for i, b in enumerate(blocks, 1):
            f.write(f"{i}\n{srt_time(b['start'])} --> {srt_time(b['end'])}\n")
            f.write(f"{b['speaker'] or '?'}: {b['text']}\n\n")

    payload = {
        "source": str(src),
        "language": language,
        "speakers": sorted({b["speaker"] or "?" for b in blocks}),
        "duration": round(blocks[-1]["end"], 2) if blocks else 0,
        "blocks": [
            {"speaker": b["speaker"] or "?", "start": round(b["start"], 2),
             "end": round(b["end"], 2), "text": b["text"]}
            for b in blocks
        ],
    }
    with open(f"{base}.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    return base, payload


def main(argv=None):
    utf8_console()
    context_default = paths.context_path()
    p = argparse.ArgumentParser(
        prog="transcribe-speakers",
        description="Transcribe video/audio, tell who is speaking and review the result.",
    )
    p.add_argument("input", type=Path)
    p.add_argument("-o", "--output-dir", type=Path)
    p.add_argument("-l", "--language", help="es, en... (default: auto-detect)")
    p.add_argument("-m", "--model", default="large-v3-turbo")
    p.add_argument("--min-speakers", type=int)
    p.add_argument("--max-speakers", type=int)
    p.add_argument("--context", type=Path, default=context_default,
                   help=f"Who speaks and the vocabulary (default: {context_default})")
    p.add_argument("--no-refine", action="store_true",
                   help="Skip the final review by the language model")
    p.add_argument("--cpu", action="store_true", help="Force CPU (~20x slower)")
    args = p.parse_args(argv)

    if not args.input.exists():
        raise SystemExit(f"File not found: {args.input}")

    asr_python, _ = paths.find_env("asr")
    diar_python, _ = paths.find_env("diar")
    if asr_python is None or diar_python is None:
        raise SystemExit(
            "The Whisper and pyannote environments are missing. Run: transcriber setup"
        )
    if paths.hf_token()[0] is None:
        raise SystemExit(
            "The HuggingFace token for the diarization model is missing.\n"
            f"  {token_hint()}\n"
            "And accept the conditions at "
            "https://huggingface.co/pyannote/speaker-diarization-community-1"
        )

    system = platform.system()
    gpu = hardware.nvidia_gpu()
    asr_device = hardware.asr_device(
        args.cpu, system, gpu is not None,
        paths.has_cuda_libs(paths.env_dir_of(asr_python), system),
    )
    diar_device = hardware.diar_device(args.cpu, system, platform.machine(), gpu is not None)
    if diar_device == "cpu":
        log("Warning: without a GPU diarization is ~20x slower.")

    outdir = args.output_dir or args.input.parent
    outdir.mkdir(parents=True, exist_ok=True)

    context = args.context.read_text(encoding="utf-8") if args.context.exists() else ""
    seconds = duration_of(args.input)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        wav, asr_out, diar_out = tmp / "a.wav", tmp / "asr.json", tmp / "diar.json"
        prompt_file = tmp / "prompt.txt"
        prompt_file.write_text(vocabulary(context), encoding="utf-8")

        log(f"[1/4] Extracting audio from {args.input.name} ({hhmmss(seconds)})...")
        to_wav16k(args.input, wav)

        log(f"[2/4] Transcribing ({args.model}, {asr_device})...")
        run_asr(asr_python, wav, asr_out, args.model, asr_device, seconds,
                language=args.language, prompt_file=prompt_file)

        log(f"[3/4] Separating speakers ({diar_device})...")
        run_diar(diar_python, wav, diar_device, args.min_speakers, args.max_speakers, diar_out)

        asr = json.loads(asr_out.read_text(encoding="utf-8"))
        turns = json.loads(diar_out.read_text(encoding="utf-8"))

    if asr["gaps_checked"]:
        log(f"      {asr['gaps_checked']} stretch(es) without text retried, "
            f"{asr['words_recovered']} words recovered")

    blocks = group(asr["words"], turns)
    base, payload = write_outputs(blocks, args.input, outdir, asr["language"])

    raw = Path(f"{base}.speakers.txt")
    # The file name stays in Spanish: it is what v0.1 wrote and people's scripts
    # and habits depend on it.
    reviewed = Path(f"{base}.revisado.txt")
    done = False
    if args.no_refine:
        log("[4/4] Review skipped (--no-refine)")
    else:
        log("[4/4] Reviewing and assigning names...")
        meta = (f"File: {args.input.name}. Duration: {hhmmss(payload['duration'])}. "
                f"Detected language: {payload['language']}. "
                f"Automatic diarization found {len(payload['speakers'])} voices.")
        had_old = reviewed.exists()
        done = subprocess.run(
            [sys.executable, str(paths.worker("_refine.py")), str(raw), str(args.context),
             meta, str(reviewed)]
        ).returncode == 0
        if not done:
            log("      No review: the raw version stays. To enable it, open a terminal,")
            log("      run 'claude' once to renew the session, and run this again.")
            if had_old:
                log(f"      Note: {reviewed.name} is from an earlier run, not this one.")

    log(f"\n{payload['language']}  ·  {hhmmss(payload['duration'])}  ·  "
        f"{len(asr['words'])} words  ·  {len(payload['speakers'])} speakers")
    log(f"\n{reviewed if done else raw}")
    if done:
        log(f"{raw}  (raw, with the automatic labels)")
    log(f"{base}.speakers.srt\n{base}.json")


if __name__ == "__main__":
    main()

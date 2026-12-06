"""Diarization step — runs in the pyannote environment (torch).

It goes in a separate process and environment from ASR on purpose: ctranslate2
uses CUDA 12 and pyannote's torch ships another CUDA; together their cuDNN clash.
"""

import json
import os
import sys
import wave

MODEL = "pyannote/speaker-diarization-community-1"
SMALL_GPU_GB = 6.0      # below this, a batch of 32 does not fit
SMALL_BATCH = 8


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def batch_size_for(vram_gb, current, override=None):
    """Segmentation and embedding batch; None keeps the model's own.

    On 4 GB GPUs the batch set by the model fills the memory: the run finishes
    fine, but it floods the log with OOM warnings from the CUDA allocator. It is
    only lowered, never raised (unless asked for with TRANSCRIBER_DIAR_BATCH).
    """
    if override:
        return max(1, int(override))
    small = vram_gb is not None and vram_gb < SMALL_GPU_GB
    if small and isinstance(current, int) and current > SMALL_BATCH:
        return SMALL_BATCH
    return None


def resolve_device(requested, cuda_ok, mps_ok):
    """Fall back to CPU if the requested device is not available in this torch."""
    if requested == "cuda" and not cuda_ok:
        return "cpu"
    if requested == "mps" and not mps_ok:
        return "cpu"
    return requested


def token_help():
    return (
        "Could not download the diarization model. You need:\n"
        f"  1. To accept the conditions at https://huggingface.co/{MODEL}\n"
        "  2. A read token (https://huggingface.co/settings/tokens) in the\n"
        "     HF_TOKEN variable, or to have run `hf auth login`.\n"
        "Run `transcriber doctor` to see what is missing."
    )


def main(argv):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    wav, device, min_spk, max_spk, out = argv[:5]

    # If MPS lacks some operation, fall back to CPU instead of aborting.
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

    import torch
    from pyannote.audio import Pipeline

    mps_ok = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
    actual = resolve_device(device, torch.cuda.is_available(), mps_ok)
    if actual != device:
        log(f"      Warning: '{device}' is not available in this environment; using CPU "
            "(~1x real time). Check with `transcriber doctor`.")
        device = actual

    # token=None makes huggingface_hub use the token saved by `hf auth login`.
    try:
        pipeline = Pipeline.from_pretrained(MODEL, token=os.environ.get("HF_TOKEN") or None)
    except Exception as e:
        log(f"{type(e).__name__}: {e}\n\n{token_help()}")
        return 3
    if pipeline is None:
        log(token_help())
        return 3

    vram_gb = None
    if device == "cuda":
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    for attr in ("segmentation_batch_size", "embedding_batch_size"):
        batch = batch_size_for(
            vram_gb, getattr(pipeline, attr, None), os.environ.get("TRANSCRIBER_DIAR_BATCH")
        )
        if batch and hasattr(pipeline, attr):
            setattr(pipeline, attr, batch)

    kwargs = {}
    if min_spk != "-":
        kwargs["min_speakers"] = int(min_spk)
    if max_spk != "-":
        kwargs["max_speakers"] = int(max_spk)

    # The WAV is already 16 kHz mono 16-bit PCM: it is loaded with the standard
    # library and handed to pyannote in memory. That way it does not depend on
    # torchcodec or on FFmpeg's shared libraries, which are usually missing on
    # Windows and macOS.
    with wave.open(wav, "rb") as w:
        rate, channels = w.getframerate(), w.getnchannels()
        if w.getsampwidth() != 2:
            raise SystemExit("The WAV must be 16-bit PCM.")
        frames = bytearray(w.readframes(w.getnframes()))
    waveform = torch.frombuffer(frames, dtype=torch.int16).float() / 32768.0
    waveform = waveform.reshape(-1, channels).mean(dim=1).unsqueeze(0)
    audio = {"waveform": waveform, "sample_rate": rate}

    def run(dev):
        pipeline.to(torch.device(dev))
        return pipeline(audio, **kwargs)

    try:
        output = run(device)
    except Exception as e:
        if device != "mps":
            raise
        log(f"      Warning: failed on MPS ({type(e).__name__}); retrying on CPU.")
        output = run("cpu")

    # pyannote 4 returns a DiarizeOutput; the annotation is in speaker_diarization.
    ann = output.speaker_diarization
    turns = [
        {"start": seg.start, "end": seg.end, "speaker": label}
        for seg, _, label in ann.itertracks(yield_label=True)
    ]

    with open(out, "w", encoding="utf-8") as f:
        json.dump(turns, f)
    return 0


if __name__ == "__main__":
    # This file is run by path: Python puts its folder first on sys.path, and the
    # package's modules (util.py, paths.py...) would shadow any other module with
    # the same name. It is removed before importing anything heavy.
    _here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != _here]
    sys.exit(main(sys.argv[1:]))

"""ASR step — runs in the faster-whisper environment (ctranslate2, CUDA 12).

Besides transcribing:

- It detects the language by voting over several windows spread across the
  audio. Whisper only looks at the first 30 s, and a show that starts with
  music came out detected as English (and all translated).
- It decodes again, on its own, any long stretch that was left without text.
  Whisper sometimes skips quiet or noisy audio, and this way real speech is not
  lost (it has happened: a 6-minute stretch came out almost empty).

The pure functions at the top do not import faster-whisper: they can be tested
without the heavy environment.
"""

import argparse
import json
import os
import sys
import wave
from pathlib import Path

SAMPLE_RATE = 16000
GAP = 40.0                      # seconds without a single word that trigger a retry
WINDOW = 30.0                   # what Whisper looks at to detect the language
POSITIONS = (0.1, 0.5, 0.9)     # where the windows sit, as a fraction of the audio
LOW_CONFIDENCE = 0.6


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def add_dll_dirs():
    """Windows: register the cuBLAS and cuDNN DLLs before importing ctranslate2."""
    if not hasattr(os, "add_dll_directory"):
        return
    for d in os.environ.get("TRANSCRIBER_DLL_DIRS", "").split(os.pathsep):
        if d and os.path.isdir(d):
            os.add_dll_directory(d)


def load_wav(path):
    """16 kHz 16-bit PCM WAV -> mono float32 in [-1, 1].

    It is read with the standard library and numpy instead of faster-whisper's
    decoder: that one uses PyAV, and faster-whisper 1.2.1 breaks with recent PyAV
    versions. Since ffmpeg already left the WAV in the exact format, the result
    is the same.
    """
    import numpy as np

    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2 or w.getframerate() != SAMPLE_RATE:
            raise SystemExit("The WAV must be 16-bit PCM at 16 kHz.")
        channels = w.getnchannels()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data.astype(np.float32) / 32768.0


def find_gaps(words, duration, gap=GAP):
    """Stretches (start, end) longer than `gap` seconds without a single word."""
    gaps, cursor = [], 0.0
    for w in words:
        if w["start"] - cursor > gap:
            gaps.append((cursor, w["start"]))
        cursor = max(cursor, w["end"])
    if duration - cursor > gap:
        gaps.append((cursor, duration))
    return gaps


def language_windows(duration, window=WINDOW, positions=POSITIONS):
    """Start, in seconds, of each window where the language is detected."""
    if duration <= window:
        return [0.0]
    starts = []
    for p in positions:
        start = min(max(duration * p - window / 2, 0.0), duration - window)
        if all(abs(start - s) >= window / 2 for s in starts):
            starts.append(round(start, 2))
    return starts


def vote_language(votes):
    """Pick the language by adding up the probabilities of all the windows.

    `votes` is a list with one {language: probability} dict per window.
    Returns (language, confidence, unanimous). Confidence is the winner's mean
    probability: if a window landed on music and voted something else, it drops.
    """
    votes = [v for v in votes if v]
    if not votes:
        return None, 0.0, False
    totals = {}
    for probs in votes:
        for lang, p in probs.items():
            totals[lang] = totals.get(lang, 0.0) + p
    best = max(totals, key=totals.get)
    winners = {max(v, key=v.get) for v in votes}
    return best, totals[best] / len(votes), len(winners) == 1


def detect_window(model, chunk):
    """Language probabilities for a stretch of up to 30 s."""
    if hasattr(model, "detect_language"):            # faster-whisper >= 1.1
        _, _, probs = model.detect_language(audio=chunk)
    else:
        # transcribe() detects the language before returning; the segments are a
        # generator that is never consumed, so nothing gets decoded.
        _, info = model.transcribe(chunk, vad_filter=False)
        probs = info.all_language_probs or [(info.language, info.language_probability)]
    return dict(probs)


def detect_language(model, audio, duration):
    if not model.model.is_multilingual:
        return "en", 1.0, True, []
    votes, all_probs = [], []
    for start in language_windows(duration):
        a = int(start * SAMPLE_RATE)
        probs = detect_window(model, audio[a:a + int(WINDOW * SAMPLE_RATE)])
        top = max(probs, key=probs.get)
        votes.append({"start": start, "language": top, "probability": round(probs[top], 3)})
        all_probs.append(probs)
    language, confidence, unanimous = vote_language(all_probs)
    return language, confidence, unanimous, votes


def parse_args(argv):
    p = argparse.ArgumentParser(prog="_asr.py")
    p.add_argument("wav", help="16 kHz mono 16-bit PCM WAV")
    p.add_argument("out", help="output JSON")
    p.add_argument("--model", default="large-v3-turbo")
    p.add_argument("--device", default="cpu", choices=("cuda", "cpu"))
    p.add_argument("--duration", type=float, required=True)
    p.add_argument("--language", default=None)
    p.add_argument("--prompt", default=None, help="file with the initial_prompt")
    p.add_argument("--threads", type=int, default=0, help="CPU threads (0: let it choose)")
    return p.parse_args(argv)


def main(argv):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    args = parse_args(argv)
    language, duration = args.language or None, args.duration

    add_dll_dirs()
    from faster_whisper import WhisperModel

    # Bias recognition towards the project's names and vocabulary.
    initial_prompt = None
    if args.prompt and Path(args.prompt).exists():
        initial_prompt = Path(args.prompt).read_text(encoding="utf-8").strip() or None

    compute = "int8_float16" if args.device == "cuda" else "int8"
    model = WhisperModel(
        args.model, device=args.device, compute_type=compute, cpu_threads=args.threads
    )

    common = dict(
        vad_filter=False,          # VAD was dropping real speech in phone recordings
        word_timestamps=True,
        condition_on_previous_text=False,
        hallucination_silence_threshold=2,
        initial_prompt=initial_prompt,
    )

    # The WAV is already 16 kHz mono: it is loaded once, and the language windows
    # and the gap slices come out of it.
    audio = load_wav(args.wav)

    confidence, votes = 1.0, []
    if not language:
        language, confidence, unanimous, votes = detect_language(model, audio, duration)
        detail = ", ".join(f"{v['language']} {v['probability']:.2f}" for v in votes)
        log(f"      Detected language: {language} "
            f"(confidence {confidence:.2f}; windows: {detail})")
        if confidence < LOW_CONFIDENCE or not unanimous:
            log(f"      Warning: language detection is not reliable. If the text comes "
                f"out wrong or translated, set it by hand: -l {language}")

    def decode(samples, offset=0.0):
        found, _ = model.transcribe(samples, language=language, **common)
        segments, words = [], []
        for seg in found:
            segments.append(
                {"start": seg.start + offset, "end": seg.end + offset, "text": seg.text}
            )
            words += [
                {"start": w.start + offset, "end": w.end + offset, "word": w.word}
                for w in (seg.words or [])
            ]
        return segments, words

    segments, words = decode(audio)

    # Stretches longer than 40 s without a single word: retried on their own.
    gaps = find_gaps(words, duration)
    recovered = 0
    for start, end in gaps:
        more_segments, more_words = decode(
            audio[int(start * SAMPLE_RATE):int(end * SAMPLE_RATE)], offset=start
        )
        recovered += len(more_words)
        segments.extend(more_segments)
        words.extend(more_words)
    if gaps:
        segments.sort(key=lambda s: s["start"])
        words.sort(key=lambda w: w["start"])

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "language": language,
                "language_probability": round(confidence, 3),
                "language_votes": votes,
                "segments": segments,
                "words": words,
                "gaps_checked": len(gaps),
                "words_recovered": recovered,
            },
            f,
        )


if __name__ == "__main__":
    # This file is run by path: Python puts its folder first on sys.path, and the
    # package's modules (util.py, paths.py...) would shadow any other module with
    # the same name. It is removed before importing anything heavy.
    _here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != _here]
    main(sys.argv[1:])

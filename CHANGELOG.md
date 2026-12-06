# Changelog

Notable changes in each version. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow
[SemVer](https://semver.org/).

## Unreleased

### Changed

- Everything is in English: README, messages, `--help`, comments, tests and
  this changelog. The Spanish README is gone.
- The review prompt is in English and asks the model to keep the language of
  the recording and never translate it.
- `transcriber doctor` states are now `ok`, `warn` and `missing`.
- `record-call` saves to `~/Recordings/call-<date>.m4a`. If `~/Grabaciones`
  exists (v0.1), it keeps saving there.

### Compatibility

- The reviewed file is still called `X.revisado.txt`, as in v0.1.

## [0.2.0] - 2026-11-19

Cross-platform: Linux, Windows and macOS.

### Added

- Installable package with `uv tool install .`. The orchestrator uses only the
  standard library; Whisper and pyannote live in two separate environments.
- `transcriber setup`: creates both environments for the hardware (NVIDIA on
  Linux and Windows, MPS on Apple Silicon, CPU elsewhere).
- `transcriber doctor`: checks ffmpeg, uv, environments, GPU, token, model
  access and `claude`, and says how to fix what is missing.
- `install.ps1` for Windows. `install.sh` now works on macOS too.
- `TRANSCRIBER_CONTEXT`, `TRANSCRIBER_HOME`, `TRANSCRIBER_ASR_PYTHON`,
  `TRANSCRIBER_DIAR_PYTHON` and `TRANSCRIBER_DIAR_BATCH` variables.
- The token saved by `hf auth login` is accepted, besides `HF_TOKEN`.
- Tests with pytest, lint with ruff and CI on Linux, Windows and macOS.

### Changed

- The language is detected by voting over three windows (10%, 50% and 90% of
  the audio) instead of the first 30 seconds. It warns when detection is not
  reliable.
- `transcribe` (Whisper only) is rewritten in Python on top of the pipeline's
  ASR step: it inherits the voted language and the gap retry. It no longer
  depends on `whisper-ctranslate2`, so **it does not accept extra options after
  `--`**.
- The review prompt reaches `claude` through stdin, not as an argument.
- On GPUs with less than 6 GB the pyannote batch drops to 8, to avoid the OOM
  warnings.
- The audio is loaded with the standard library, without PyAV or torchcodec.
- The example context moved to `src/transcriber/context.example.md`.
- The `HF_TOKEN` and ffmpeg messages give the command for each system.

### Fixed

- Every file is read and written in UTF-8 (accents and ñ broke on Windows),
  and the console is set to UTF-8.
- Hardcoded Linux paths (`~/.local/share/uv/tools/...`, `lib/python3.12/...`).
- Fresh installs broken by the incompatibility between faster-whisper 1.2.1 and
  recent PyAV versions.

### Compatibility

- If the v0.1 environments exist (`whisper-ctranslate2` and `pyannote-audio`
  from `uv tool`) and the new ones have not been created yet, they keep being
  used untouched.
- `record-call` is still Linux only.

## [0.1.0] - 2026-11-19

Original version: Linux with an NVIDIA GPU.

- `transcribe-speakers`: ffmpeg → Whisper → pyannote → review with `claude`.
- `transcribe` (Whisper only) and `record-call`, as bash scripts.
- `install.sh` with `uv tool install` and links in `~/.local/bin`.

[0.2.0]: https://github.com/alberpeb/transcriber/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/alberpeb/transcriber/releases/tag/v0.1.0

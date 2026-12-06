"""Final review: reassigns the speakers by content and cleans up the text.

Automatic diarization gets it wrong when the recording is poor (all the voices
come out of the same loudspeaker and lose their timbre). A language model can
solve it by reading the content: who gets named, who reports on what. This step
calls the Claude CLI; if it is not available, the pipeline goes on without it.
"""

import shutil
import subprocess
import sys
from pathlib import Path

TIMEOUT = 900

INSTRUCTIONS = """\
You are a transcript editor. You receive a transcript whose voices were separated
automatically (SPEAKER_00, SPEAKER_01...). That separation GETS IT WRONG: it mixes two
people under one label, splits one person into several, and cuts turns in the middle
of a sentence.

Your job is to rewrite it assigning the real names, using the content as evidence:
who is named, who reports on which topic, who asks and who answers. The SPEAKER_XX
labels are only a hint; if the content contradicts them, the names win.

Rules, in order of importance:

1. Do NOT summarize, omit or shorten turns. The whole dialogue goes in, start to finish.
2. If a block contains two people, split it into the turns that correspond.
3. If you cannot tell who is speaking, put the most likely name followed by " (?)".
   If you have no idea, put "(?)". Never invent a certainty you do not have.
4. Fix obvious recognition errors using the vocabulary from the context. Change
   nothing else: do not rephrase ideas or add things that were not said.
5. Remove filler words and stutter repetitions ("um", "uh", "the the") so it reads
   well. The content must stay intact.
6. Keep the timestamps that are already there, at the start of the turn. For a turn
   that comes from splitting a block, use "[~mm:ss]" as an estimate, or no timestamp.
7. Keep the language of the transcript: never translate what was said. Write the
   title and the "Participants" and "Note" lines in that same language too.

Exact output format, with nothing before or after:

TITLE (date and duration if they can be inferred from the context)

Participants: list of the names that appear.
Note: one line saying that the speakers were assigned by content and that (?) marks
what is doubtful.

────────────────────────────────────────────────────────────

[mm:ss] Name: text of the turn.

[mm:ss] Other: text of the turn.

Return only that, with no code blocks and no comments of your own.
"""


def build_prompt(raw_text: str, context: str, meta: str) -> str:
    return (
        f"{INSTRUCTIONS}\n\n## Context\n\n{context}\n\n## Data\n\n{meta}"
        f"\n\n## Transcript to review\n\n{raw_text}"
    )


def refine(raw_text: str, context: str, meta: str) -> str | None:
    # On Windows `claude` can be claude.cmd: the full path has to be resolved, and
    # cmd.exe cuts the command line at 8191 characters. That is why everything
    # (instructions, context and transcript) travels through stdin.
    exe = shutil.which("claude")
    if exe is None:
        print("refine: 'claude' is not on the PATH", file=sys.stderr)
        return None
    try:
        proc = subprocess.run(
            [exe, "-p"],
            input=build_prompt(raw_text, context, meta),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=TIMEOUT,
        )
    except OSError as e:
        print(f"refine: could not run claude ({e})", file=sys.stderr)
        return None
    except subprocess.TimeoutExpired:
        print("refine: the model took too long, keeping the raw version", file=sys.stderr)
        return None

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip().splitlines()
        print(f"refine: {detail[-1] if detail else 'failed'}", file=sys.stderr)
        return None

    text = proc.stdout.strip()

    # Guard against summarizing or trimming: removing filler words takes away
    # some text, but losing more than a third means content is missing.
    raw_words, new_words = len(raw_text.split()), len(text.split())
    if new_words < 0.65 * raw_words:
        print(
            f"refine: the review lost content ({new_words} of {raw_words} words), "
            "keeping the raw version",
            file=sys.stderr,
        )
        return None

    return text


def main(argv):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    raw_path, ctx_path, meta, out_path = argv[:4]
    ctx = Path(ctx_path)
    context = ctx.read_text(encoding="utf-8") if ctx.is_file() else "(no context)"
    result = refine(Path(raw_path).read_text(encoding="utf-8"), context, meta)
    if result is None:
        return 2
    Path(out_path).write_text(result + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

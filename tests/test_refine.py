import subprocess
from types import SimpleNamespace

import pytest

from transcriber import _refine

RAW = " ".join(f"word{i}" for i in range(100))       # 100 words
CONTEXT = "- **Ana** — leads the team, with accents and ñ: Mrs. Muñoz, José."


@pytest.fixture
def claude(monkeypatch):
    """Fake CLI: records how it was called and returns whatever it is set up with."""
    calls = SimpleNamespace(argv=None, kwargs=None, stdout="", returncode=0, stderr="",
                            raises=None)

    def fake_run(argv, **kwargs):
        calls.argv, calls.kwargs = argv, kwargs
        if calls.raises:
            raise calls.raises
        return SimpleNamespace(returncode=calls.returncode, stdout=calls.stdout,
                               stderr=calls.stderr)

    monkeypatch.setattr(_refine.shutil, "which", lambda name: "/usr/bin/claude")
    monkeypatch.setattr(_refine.subprocess, "run", fake_run)
    return calls


def words(n):
    return " ".join(["text"] * n)


def test_accepts_a_complete_review(claude):
    claude.stdout = f"\n{words(90)}\n"
    assert _refine.refine(RAW, CONTEXT, "meta") == words(90)


def test_65_percent_guard(claude):
    claude.stdout = words(65)                 # right at the limit: accepted
    assert _refine.refine(RAW, CONTEXT, "meta") == words(65)
    claude.stdout = words(64)                 # it summarized: discarded
    assert _refine.refine(RAW, CONTEXT, "meta") is None


def test_discards_a_summary_and_says_so(claude, capsys):
    claude.stdout = "Summary: they talked about the migration."
    assert _refine.refine(RAW, CONTEXT, "meta") is None
    assert "lost content (6 of 100 words)" in capsys.readouterr().err


def test_everything_goes_through_stdin_and_the_command_line_stays_short(claude):
    claude.stdout = words(100)
    long = "x" * 20000                        # more than cmd.exe's 8191 characters
    _refine.refine(RAW, CONTEXT + long, "File: reunión.ogg")
    assert claude.argv == ["/usr/bin/claude", "-p"]
    sent = claude.kwargs["input"]
    assert _refine.INSTRUCTIONS in sent
    assert CONTEXT in sent and long in sent
    assert "File: reunión.ogg" in sent
    assert sent.rstrip().endswith(RAW)
    assert claude.kwargs["encoding"] == "utf-8"
    assert claude.kwargs["timeout"] == _refine.TIMEOUT == 900
    assert "shell" not in claude.kwargs


def test_prompt_asks_to_keep_the_transcript_language():
    assert "never translate" in _refine.INSTRUCTIONS


def test_without_claude_on_the_path_does_not_break(monkeypatch):
    monkeypatch.setattr(_refine.shutil, "which", lambda name: None)
    monkeypatch.setattr(_refine.subprocess, "run",
                        lambda *a, **k: pytest.fail("should not run anything"))
    assert _refine.refine(RAW, CONTEXT, "meta") is None


def test_expired_session_returns_none_and_shows_why(claude, capsys):
    claude.returncode, claude.stderr = 1, "warning\nOAuth session expired\n"
    assert _refine.refine(RAW, CONTEXT, "meta") is None
    assert "OAuth session expired" in capsys.readouterr().err


def test_timeout_returns_none(claude):
    claude.raises = subprocess.TimeoutExpired("claude", 900)
    assert _refine.refine(RAW, CONTEXT, "meta") is None


def test_cannot_run_it_returns_none(claude):
    claude.raises = PermissionError("denied")
    assert _refine.refine(RAW, CONTEXT, "meta") is None


def test_main_exits_2_and_leaves_the_previous_review_alone(claude, tmp_path):
    raw, ctx, out = tmp_path / "x.speakers.txt", tmp_path / "context.md", tmp_path / "x.rev.txt"
    raw.write_text(RAW, encoding="utf-8")
    out.write_text("from an earlier run", encoding="utf-8")
    claude.stdout = "short summary"
    assert _refine.main([str(raw), str(ctx), "meta", str(out)]) == 2
    assert out.read_text(encoding="utf-8") == "from an earlier run"
    assert "(no context)" in claude.kwargs["input"]


def test_main_writes_the_review_in_utf8(claude, tmp_path):
    raw, ctx, out = tmp_path / "x.speakers.txt", tmp_path / "context.md", tmp_path / "x.rev.txt"
    raw.write_text("[00:00:00] SPEAKER_00: Buen día, señora Muñoz.", encoding="utf-8")
    ctx.write_text(CONTEXT, encoding="utf-8")
    claude.stdout = "[00:00] Ana: Buen día, señora Muñoz."
    assert _refine.main([str(raw), str(ctx), "meta", str(out)]) == 0
    assert out.read_text(encoding="utf-8") == "[00:00] Ana: Buen día, señora Muñoz.\n"
    assert "señora Muñoz".encode() in out.read_bytes()

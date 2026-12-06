import json

from transcriber.pipeline import group, speaker_at, vocabulary, write_outputs
from transcriber.util import hhmmss, srt_time

TURNS = [
    {"start": 0.0, "end": 5.0, "speaker": "SPEAKER_00"},
    {"start": 5.0, "end": 9.0, "speaker": "SPEAKER_01"},
    {"start": 20.0, "end": 25.0, "speaker": "SPEAKER_00"},
]


def test_speaker_at_picks_the_largest_overlap():
    assert speaker_at(TURNS, 1.0, 2.0) == "SPEAKER_00"
    assert speaker_at(TURNS, 4.5, 6.5) == "SPEAKER_01"      # 0.5 s against 1.5 s
    assert speaker_at(TURNS, 3.0, 5.5) == "SPEAKER_00"      # 2.0 s against 0.5 s


def test_speaker_at_without_overlap_uses_the_nearest_turn():
    assert speaker_at(TURNS, 10.0, 11.0) == "SPEAKER_01"    # 1.5 s from the end of 01
    assert speaker_at(TURNS, 18.0, 19.0) == "SPEAKER_00"    # 1.5 s from the 20 s turn
    assert speaker_at(TURNS, 100.0, 101.0) == "SPEAKER_00"


def test_speaker_at_zero_length_word_is_never_left_without_speaker():
    assert speaker_at(TURNS, 6.0, 6.0) == "SPEAKER_01"


def test_speaker_at_without_turns():
    assert speaker_at([], 0.0, 1.0) is None


def test_group_joins_consecutive_words_of_the_same_speaker():
    words = [
        {"start": 0.0, "end": 0.5, "word": " Hi"},
        {"start": 0.5, "end": 1.0, "word": " Ana."},
        {"start": 5.5, "end": 6.0, "word": " How"},
        {"start": 6.0, "end": 6.5, "word": " are you?"},
        {"start": 21.0, "end": 21.5, "word": " Fine."},
    ]
    blocks = group(words, TURNS)
    assert [(b["speaker"], b["text"]) for b in blocks] == [
        ("SPEAKER_00", "Hi Ana."),
        ("SPEAKER_01", "How are you?"),
        ("SPEAKER_00", "Fine."),
    ]
    assert (blocks[0]["start"], blocks[0]["end"]) == (0.0, 1.0)
    assert (blocks[1]["start"], blocks[1]["end"]) == (5.5, 6.5)


def test_group_drops_empty_blocks_and_never_leaves_a_speaker_unassigned():
    words = [
        {"start": 12.0, "end": 12.5, "word": "  "},
        {"start": 13.0, "end": 13.5, "word": " uh"},
    ]
    blocks = group(words, TURNS)
    assert len(blocks) == 1
    assert blocks[0]["speaker"] == "SPEAKER_01"


def test_hhmmss():
    assert hhmmss(0) == "00:00:00"
    assert hhmmss(59.9) == "00:00:59"
    assert hhmmss(3661) == "01:01:01"
    assert hhmmss(36000) == "10:00:00"


def test_srt_time():
    assert srt_time(0) == "00:00:00,000"
    assert srt_time(1.5) == "00:00:01,500"
    assert srt_time(3661.25) == "01:01:01,250"
    assert srt_time(59.9996) == "00:01:00,000"              # rounds, does not truncate
    assert srt_time(1.5, ".") == "00:00:01.500"             # WebVTT


def test_vocabulary_extracts_names_and_terms():
    context = """# Context

## Who takes part

- **Ana** — leads the team.
- **Bruno** — back end.

## Vocabulary

Product names, repos, acronyms and jargon that come up often and that
recognition tends to misspell:

staging, rollback, pull request, Ñandú

- "pull rec" → pull request
> a quote, with a comma
"""
    assert vocabulary(context).endswith(".")
    terms = vocabulary(context).rstrip(".").split(", ")
    assert terms[:2] == ["Ana", "Bruno"]
    assert {"staging", "rollback", "pull request", "Ñandú"} <= set(terms)
    assert not any("pull rec" in t or "quote" in t for t in terms)


def test_vocabulary_without_repeats_with_a_cap_and_empty():
    assert vocabulary("") == ""
    assert vocabulary("one, two, one, two") == "one, two."
    many = ", ".join(f"term{i}" for i in range(200))
    assert len(vocabulary(many).split(", ")) == 60


def test_write_outputs_in_utf8_and_with_spaces_in_the_name(tmp_path):
    blocks = [
        {"speaker": "SPEAKER_00", "start": 0.0, "end": 2.5, "text": "Buen día, señora Muñoz."},
        {"speaker": None, "start": 3.0, "end": 4.0, "text": "¿Cómo está?"},
    ]
    src = tmp_path / "WhatsApp Ptt 2026-11-19 at 11.58.49 AM.ogg"
    base, payload = write_outputs(blocks, src, tmp_path, "es")

    txt = (tmp_path / "WhatsApp Ptt 2026-11-19 at 11.58.49 AM.speakers.txt").read_text("utf-8")
    assert txt == "[00:00:00] SPEAKER_00: Buen día, señora Muñoz.\n[00:00:03] ?: ¿Cómo está?\n"

    srt = (tmp_path / "WhatsApp Ptt 2026-11-19 at 11.58.49 AM.speakers.srt").read_text("utf-8")
    assert srt.startswith("1\n00:00:00,000 --> 00:00:02,500\nSPEAKER_00: Buen día")

    data = json.loads((tmp_path / "WhatsApp Ptt 2026-11-19 at 11.58.49 AM.json").read_bytes())
    assert data == payload
    assert data["speakers"] == ["?", "SPEAKER_00"]
    assert data["duration"] == 4.0
    assert data["language"] == "es"
    assert data["blocks"][0]["text"] == "Buen día, señora Muñoz."

"""The pure parts of the ASR step import without faster-whisper installed."""

from types import SimpleNamespace

import pytest

from transcriber._asr import (
    detect_language,
    detect_window,
    find_gaps,
    language_windows,
    parse_args,
    vote_language,
)


def w(start, end):
    return {"start": start, "end": end, "word": " x"}


def test_find_gaps_no_gaps():
    assert find_gaps([w(0, 1), w(30, 31), w(60, 61)], 70) == []


def test_find_gaps_at_the_start_middle_and_end():
    words = [w(50, 51), w(52, 53), w(120, 121)]
    assert find_gaps(words, 200) == [(0.0, 50), (53, 120), (121, 200)]


def test_find_gaps_threshold_is_strict():
    assert find_gaps([w(0, 1), w(41, 42)], 82) == []
    assert find_gaps([w(0, 1), w(41.1, 42)], 82.2) == [(1, 41.1), (42, 82.2)]


def test_find_gaps_without_any_word_retries_everything():
    assert find_gaps([], 360) == [(0.0, 360)]
    assert find_gaps([], 30) == []


def test_find_gaps_overlapping_words_do_not_move_the_cursor_back():
    words = [w(0, 100), w(10, 11), w(141, 142)]
    assert find_gaps(words, 150) == [(100, 141)]


def test_language_windows_short_audio_uses_a_single_one():
    assert language_windows(12) == [0.0]
    assert language_windows(30) == [0.0]


def test_language_windows_spread_at_10_50_and_90():
    assert language_windows(3600) == [345.0, 1785.0, 3225.0]


def test_language_windows_stay_inside_and_do_not_overlap():
    for duration in (31, 45, 60, 90, 200):
        starts = language_windows(duration)
        assert all(0 <= s <= duration - 30 for s in starts)
        assert all(b - a >= 15 for a, b in zip(starts, starts[1:], strict=False))
    assert language_windows(31) == [0.0]


def test_vote_language_intro_music_does_not_win():
    votes = [
        {"en": 0.80, "es": 0.10},           # opening music
        {"es": 0.98, "en": 0.01},
        {"es": 0.97, "pt": 0.02},
    ]
    language, confidence, unanimous = vote_language(votes)
    assert language == "es"
    assert confidence == pytest.approx((0.10 + 0.98 + 0.97) / 3)
    assert not unanimous


def test_vote_language_unanimous():
    language, confidence, unanimous = vote_language([{"es": 0.99}, {"es": 0.97}])
    assert (language, unanimous) == ("es", True)
    assert confidence == pytest.approx(0.98)


def test_vote_language_no_votes():
    assert vote_language([]) == (None, 0.0, False)
    assert vote_language([{}, {}]) == (None, 0.0, False)


class FakeModel:
    """Mimics the part of WhisperModel that language detection uses."""

    def __init__(self, answers, multilingual=True):
        self.answers = list(answers)
        self.model = SimpleNamespace(is_multilingual=multilingual)
        self.chunks = []

    def detect_language(self, audio):
        self.chunks.append(len(audio))
        probs = self.answers.pop(0)
        top = max(probs, key=lambda p: p[1])
        return top[0], top[1], probs


def test_detect_language_votes_over_the_three_windows():
    model = FakeModel([
        [("en", 0.7), ("es", 0.2)],
        [("es", 0.99), ("en", 0.0)],
        [("es", 0.98), ("en", 0.01)],
    ])
    audio = [0.0] * (16000 * 600)
    language, confidence, unanimous, votes = detect_language(model, audio, 600)
    assert language == "es"
    assert not unanimous
    assert 0.6 < confidence < 0.8
    assert [v["language"] for v in votes] == ["en", "es", "es"]
    assert model.chunks == [16000 * 30] * 3


def test_detect_language_english_only_model_does_not_detect():
    model = FakeModel([], multilingual=False)
    assert detect_language(model, [0.0] * 16000, 1) == ("en", 1.0, True, [])
    assert model.chunks == []


def test_detect_window_with_old_faster_whisper_uses_transcribe():
    class Old:
        def transcribe(self, chunk, vad_filter):
            assert vad_filter is False
            info = SimpleNamespace(language="es", language_probability=0.9,
                                   all_language_probs=[("es", 0.9), ("en", 0.1)])
            return iter(()), info

    assert detect_window(Old(), [0.0]) == {"es": 0.9, "en": 0.1}


def test_parse_args_accepts_paths_with_spaces_and_optional_language():
    args = parse_args(["C:/a b/audio 1.wav", "C:/a b/out.json", "--duration", "12.5",
                       "--device", "cuda", "--model", "small"])
    assert args.wav == "C:/a b/audio 1.wav"
    assert args.language is None
    assert args.prompt is None
    assert (args.duration, args.device, args.model, args.threads) == (12.5, "cuda", "small", 0)

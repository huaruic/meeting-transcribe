from meeting_transcribe.providers.asr import filename_language_hint


def test_filename_eng_tag_routes_en():
    assert filename_language_hint("demo4(ENG).mp4") == "en"
    assert filename_language_hint("Keynote 2 (EN).mp4") == "en"
    assert filename_language_hint("english-roundtable.mp4") == "en"


def test_filename_cjk_routes_zh():
    assert filename_language_hint("英文圆桌.mp4") == "zh"
    assert filename_language_hint("会议-2026-06-08.mp4") == "zh"


def test_filename_ambiguous_returns_none():
    assert filename_language_hint("demo2.mp4") is None
    assert filename_language_hint("audio-001.mp3") is None

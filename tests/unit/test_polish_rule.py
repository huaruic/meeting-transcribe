from meeting_transcribe.providers.polish import rule_clean


def test_rule_clean_strips_fillers():
    out = rule_clean("我嗯觉得呃这个 chatgpt 啊真的不错")
    assert "嗯" not in out
    assert "呃" not in out


def test_rule_clean_inserts_cjk_latin_space():
    out = rule_clean("我用ChatGPT写代码")
    assert "用 ChatGPT 写代码" in out


def test_rule_clean_normalizes_punctuation():
    out = rule_clean("好的,这是一个测试.")
    assert "好的，这是一个测试。" in out


def test_rule_clean_handles_empty():
    assert rule_clean("") == ""

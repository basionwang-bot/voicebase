from voicebase.backends import normalize_vocative


def test_unpunctuated_vocatives_are_normalized_for_both_device_and_people():
    names = ["助手", "爸爸", "小林"]
    assert normalize_vocative("助手请解释一下", names) == "助手，请解释一下"
    assert normalize_vocative("爸爸你把杯子给我", names) == "爸爸，你把杯子给我"
    assert normalize_vocative("小林能不能来一下", names) == "小林，能不能来一下"


def test_normalization_does_not_change_quotes_mentions_or_relative_clauses():
    for value in ["我不是在叫助手", "刚才他说助手请解释一下", "助手请来的客人在哪里", "明天呢", "助手，几点了"]:
        assert normalize_vocative(value, ["助手"]) == value

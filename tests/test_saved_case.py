"""Saving a family's answers to a file and opening it again, also when the file is damaged or hostile."""
import copy
import json
import random
from datetime import time

import pytest

from backend import case_builder as builder
from backend import saved_case
from tests.test_case_builder import TODAY, answers


def file_of(given=None, **top):
    """A saved file as a dictionary that a test can change."""
    return {**json.loads(saved_case.dump(given or answers(), 4, TODAY)), **top}


def opened(data):
    return saved_case.load(json.dumps(data).encode(), TODAY)


def test_a_full_case_comes_back_the_same():
    saved = saved_case.load(saved_case.dump(answers(), 4, TODAY), TODAY)
    assert (saved.step, saved.saved_on, saved.left_out) == (4, TODAY, 0)
    before, after = builder.build(answers(), TODAY), builder.build(saved.answers, TODAY)
    assert before.case and after.case == before.case and after.reminders == before.reminders


def test_a_half_filled_case_can_be_saved():
    saved = saved_case.load(saved_case.dump({"name": "Mohan", "heirs": [{}], "died": None}, 1, TODAY), TODAY)
    assert saved.answers["name"] == "Mohan" and saved.answers["heirs"][0]["name"] is None and saved.left_out == 0
    assert builder.build(saved.answers, TODAY).problems


def test_only_known_answers_are_written():
    data = file_of(answers(pan="ABCDE1234F", other="x"))
    assert "ABCDE1234F" not in json.dumps(data) and "other" not in data["answers"]


@pytest.mark.parametrize("content, words", [
    (b"", "cannot be read"), (b"\xff\xfe\x00", "cannot be read"), (b"[" * 100_000, "cannot be read"),
    (b"[]", "not a saved"), (b'{"app": "Other"}', "not a saved"), (b'{"app": "LexLegatum", "answers": []}', "not a saved"),
    (b'{"app": "LexLegatum", "version": 2, "answers": {}}', "different version"),
    (b" " * (saved_case.MAX_BYTES + 1), "too large"),
])
def test_other_files_are_refused_in_plain_words(content, words):
    with pytest.raises(saved_case.SavedCaseError, match=words):
        saved_case.load(content, TODAY)


@pytest.mark.parametrize("place, field, value", [
    ("answers", "name", "<script>alert(1)</script>"), ("answers", "name", "[click](http://x.example)"), ("answers", "name", "A" * 500),
    ("answers", "died", "2999-01-01"), ("answers", "died", 5), ("answers", "religion", "Other faith"), ("answers", "will", ["none"]),
    ("answers", "all_listed", "yes"), ("answers", "co_borrower", True), ("accounts", "amount", True), ("accounts", "amount", -5),
    ("accounts", "amount", 10**15), ("accounts", "amount", 1.5), ("accounts", "demands", ["ANYTHING"]), ("accounts", "demands", [{}]),
    ("heirs", "age", 400), ("loans", "signed", "maybe"), ("loans", "events", "x"),
])
def test_a_wrong_value_is_left_out_and_counted(place, field, value):
    data = file_of()
    target = data["answers"] if place == "answers" else data["answers"][place][0]
    target[field] = value
    saved = opened(data)
    found = saved.answers if place == "answers" else saved.answers[place][0]
    assert saved.left_out == 1 and not found.get(field)


def test_too_many_rows_are_cut():
    data = file_of()
    data["answers"]["heirs"] = [{"name": "A"}] * 100
    saved = opened(data)
    assert len(saved.answers["heirs"]) == saved_case.MAX_ROWS and saved.left_out == 60


@pytest.mark.parametrize("step", [9, -1, "4", True, None])
def test_an_impossible_step_starts_at_the_beginning(step):
    assert opened(file_of(step=step)).step == 0


def test_an_event_time_is_read_as_plain_time():
    data = file_of()
    data["answers"]["loans"][0]["events"][0]["at"] = "21:05:30+05:30"
    assert opened(data).answers["loans"][0]["events"][0]["at"] == time(21, 5)


def test_damaged_files_never_crash_the_app():
    """500 files with random changes: each is refused in plain words, or opened and then checked by the form."""
    rng = random.Random(7)
    junk = [None, "", "x", -1, 0, 10**30, 1.5, True, [], [None], {}, {"a": 1}, "2026-13-45", "25:99", [[]], "\u0000"]

    def places(node):
        found = [(node, k) for k in (node if isinstance(node, dict) else range(len(node)))]
        return found + [p for _, k in found if isinstance(node[k], (dict, list)) for p in places(node[k])]

    opened_count = 0
    for _ in range(500):
        data = file_of()
        for _ in range(rng.randint(1, 4)):
            node, key = rng.choice(places(data))
            node[key] = copy.deepcopy(rng.choice(junk))
        try:
            saved = opened(data)
        except saved_case.SavedCaseError:
            continue
        opened_count += 1
        builder.build(saved.answers, TODAY)
    assert opened_count > 300


def test_answers_are_never_logged(caplog):
    with caplog.at_level("DEBUG"):
        saved_case.load(saved_case.dump(answers(name="Mohan Lal Verma"), 4, TODAY), TODAY)
    assert "Mohan" not in caplog.text

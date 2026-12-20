import csv

import pytest

from lesionlab.evaluate import hand_check


def test_marks_are_read_as_the_page_writes_them():
    text = "My marks:\n1 yes\n2 no (cites the wrong page (twice))\n3 Yes\n"
    assert hand_check.read_marks(text, 3) == {
        1: (True, ""),
        2: (False, "cites the wrong page (twice)"),
        3: (True, ""),
    }


@pytest.mark.parametrize("text", ["1 yes\n2 not marked", "1 yes", "1 yes\n2 no\n3 no"])
def test_every_answer_needs_a_mark(text):
    with pytest.raises(ValueError, match="no mark"):
        hand_check.read_marks(text, 2)


def test_marking_twice_is_refused():
    with pytest.raises(ValueError, match="twice"):
        hand_check.read_marks("1 yes\n1 no", 1)


def test_agreement_and_both_kinds_of_error(tmp_path):
    key = [(n, "local" if n % 2 else "azure", f"one-{n:02d}", n <= 30) for n in range(1, 41)]
    for name, head, rows in (
        ("hand_check_key.csv", ["number", "model", "id", "code_says"], key),
        ("hand_check.csv", ["number", "question"], [(n, "?") for n in range(1, 41)]),
    ):
        with (tmp_path / name).open("w", encoding="utf-8", newline="") as f:
            csv.writer(f).writerows([head, *rows])
    marks = tmp_path / "marks.txt"
    marks.write_text("\n".join(f"{n} {'yes' if 2 < n <= 32 else 'no'}" for n in range(1, 41)))
    result = hand_check.main(str(marks), tmp_path)
    assert result["agree"] == [36, 40] and result["code_can_be_trusted"]
    assert result["code_says_right_hand_says_not"] == [1, 2]
    assert result["hand_says_right_code_says_not"] == [31, 32]
    assert result["right_by_hand"] == {"azure": [15, 20], "local": [15, 20]}
    marks.write_text("\n".join(f"{n} {'yes' if 3 < n <= 32 else 'no'}" for n in range(1, 41)))
    assert not hand_check.main(str(marks), tmp_path)["code_can_be_trusted"]

import polars as pl

from kep.gsm8k import classify, last_number


def test_last_number_reads_the_final_number_and_where_it_starts():
    assert last_number("3 + 4 = 7\n**Answer:** $1,234.50.") == (1234.5, 23)
    assert last_number("no digits here") is None


def test_classes_split_the_correct_problems_by_margin_and_keep_the_wrong_apart():
    problems = pl.DataFrame(
        {
            "correct": [True, True, True, False],
            "margin": [0.1, 2.0, 9.0, 8.0],
        }
    )
    assert classify(problems)["class"].to_list() == ["unsure", "mid", "sure", "wrong"]

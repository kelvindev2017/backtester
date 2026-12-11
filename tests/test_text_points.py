from analysis.text_points import as_points, sentences


def test_sentences_keep_abbreviations_and_decimals():
    text = "Growth is 2.5% a year, e.g. for NVDA. Price vs. value is shown. The end."
    assert sentences(text) == ["Growth is 2.5% a year, e.g. for NVDA.", "Price vs. value is shown.", "The end."]


def test_as_points_only_for_long_multi_sentence_text():
    long = "First sentence is here and it is long enough. " * 3 + "Last one (with brackets) ends here."
    bullets = as_points(long)
    assert bullets.startswith("- First sentence") and bullets.count("\n- ") == 3
    assert as_points("Short. Text.") == "Short. Text."
    assert as_points("x" * 200) == "x" * 200
    assert as_points("- already\n- a list " + "y" * 200) == "- already\n- a list " + "y" * 200
    assert as_points(None) is None


def test_long_sentences_split_at_top_level_semicolons():
    long = "First part runs on (a; b) " + "x" * 120 + "; second part " + "y" * 100 + ". Short end here, fine."
    bullets = as_points(long).split("\n")
    assert len(bullets) == 3
    assert bullets[0].startswith("- First part runs on (a; b)")
    assert bullets[1].startswith("- second part")

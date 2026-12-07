import pytest

from shakespeare_lora.baselines import BASELINES, copy_baseline, rule_baseline
from shakespeare_lora.metrics import is_archaic
from shakespeare_lora.style import StyleClassifier, features


def test_copy_baseline_returns_the_input():
    assert copy_baseline("You are late.") == "You are late."


@pytest.mark.parametrize("modern,expected", [
    ("You are late.", "Thou art late."),
    ("Do you know your name?", "Dost thou know thy name?"),
    ("It is cold and she has a cat.", "'Tis cold and she hath a cat."),
    ("He doesn't care.", "He doth not care."),
    ("Stop it, please.", "Cease it, prithee."),
])
def test_rule_baseline(modern, expected):
    assert rule_baseline(modern) == expected


def test_rule_baseline_leaves_other_sentences_alone():
    assert rule_baseline("The cat sat on the mat.") == "The cat sat on the mat."


def test_rule_baseline_output_is_archaic():
    assert is_archaic(rule_baseline("You have your book."))


def test_baselines_registry():
    assert set(BASELINES) == {"copy", "rules"}


def test_features_include_words_bigrams_and_characters():
    f = features("Thou art")
    assert "w:thou" in f and "b:thou art" in f and "c:tho" in f


def test_style_classifier_separates_the_two_styles(pairs):
    classifier = StyleClassifier.from_pairs(pairs)
    assert classifier.accuracy(pairs) > 0.9
    assert classifier.predict(["Thou hath a cat, verily.", "You have a dog."]) == [1, 0]


def test_style_probability_is_a_probability(pairs):
    classifier = StyleClassifier.from_pairs(pairs)
    for text in ["Thou art weary.", "You are late.", "zzz qqq", ""]:
        assert 0 <= classifier.probability(text) <= 1
    assert classifier.probability("Thou art weary.") > 0.5 > classifier.probability("You are late.")


def test_style_classifier_ignores_unseen_features(pairs):
    classifier = StyleClassifier.from_pairs(pairs)
    assert classifier.log_odds("zzz") == pytest.approx(0)       # equal priors, nothing known

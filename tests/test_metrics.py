import numpy as np
import pytest

from shakespeare_lora import metrics as M

HYPS = ["Thou art late to the meeting.", "She hath secured the position!", "I am weary",
        "It is cold", "Verily, the cat sat upon the mat."]
REFS = ["Thou art tardy to the gathering.", "She hath won the post!", "I am most weary today",
        "'Tis cold", "The cat sat on the mat, verily."]
SRCS = ["You are late to the meeting.", "She got the job!", "I'm tired", "It is cold",
        "The cat sat on the mat."]


def test_chrf_identical_is_100_and_disjoint_is_0():
    assert M.chrf(["hello world"], ["hello world"]) == pytest.approx(100)
    assert M.chrf(["aaaa"], ["zzzz"]) == 0


def test_chrf_ignores_whitespace():
    assert M.chrf(["a b c d"], ["abcd"]) == pytest.approx(100)


def test_chrf_empty_hypothesis():
    assert M.chrf([""], ["something"]) == 0


def test_chrf_matches_sacrebleu_on_a_corpus():
    sacrebleu = pytest.importorskip("sacrebleu")
    expected = sacrebleu.corpus_chrf(HYPS, [REFS]).score
    assert M.chrf(HYPS, REFS) == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("i", range(len(HYPS)))
def test_chrf_matches_sacrebleu_on_sentences(i):
    sacrebleu = pytest.importorskip("sacrebleu")
    expected = sacrebleu.sentence_chrf(HYPS[i], [REFS[i]]).score
    assert M.chrf([HYPS[i]], [REFS[i]]) == pytest.approx(expected, abs=1e-6)


def test_lcs_length():
    assert M.lcs_length(list("ABCBDAB"), list("BDCABA")) == 4
    assert M.lcs_length([], ["a"]) == 0
    assert M.lcs_length(["a", "b"], ["a", "b"]) == 2


def test_rouge_l_bounds():
    assert M.rouge_l("the cat sat", "the cat sat") == 1
    assert M.rouge_l("dog", "the cat sat") == 0
    assert M.rouge_l("", "the cat sat") == 0


def test_rouge_l_by_hand():
    # LCS "the cat" = 2 words; precision 2/3, recall 2/4
    assert M.rouge_l("the cat ran", "the black cat sat") == pytest.approx(2 * (2 / 3) * 0.5 / (2 / 3 + 0.5))


@pytest.mark.parametrize("i", range(len(HYPS)))
def test_rouge_l_matches_rouge_score(i):
    rouge_scorer = pytest.importorskip("rouge_score.rouge_scorer")
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    expected = scorer.score(REFS[i], HYPS[i])["rougeL"].fmeasure
    assert M.rouge_l(HYPS[i], REFS[i]) == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("text", [
    "Thou art late.", "She hath a cat.", "'Tis cold.", "He doth protest.", "It endureth for ever.",
    "Dost thou know him?", "Verily, I say.", "What sayest thou?", "Art thou mad?", "I prithee, stay.",
    "It is thy turn.", "’Tis done."])
def test_archaic_sentences_are_recognised(text):
    assert M.is_archaic(text)


@pytest.mark.parametrize("text", [
    "You are late.", "She has a cat.", "It is cold.", "This is the best art gallery in the west.",
    "My teeth hurt.", "Elizabeth came on the twentieth.", "That is the greatest test.",
    "He is honest and modest."])
def test_modern_sentences_are_not(text):
    assert not M.is_archaic(text)


def test_archaic_markers_lists_what_it_found():
    assert M.archaic_markers("Thou hast it, and he maketh more.") == ["thou", "hast", "maketh"]


def test_is_copy_ignores_case_and_punctuation():
    assert M.is_copy("you are LATE", "You are late!")
    assert not M.is_copy("Thou art late!", "You are late!")


def test_score_keys_and_ranges():
    result = M.score(HYPS, REFS, SRCS, n_resamples=200)
    for key in ("chrf", "rouge_l", "archaic_rate", "copy_rate"):
        low, high = result[f"{key}_ci"]
        assert low <= result[key] <= high
    assert result["n"] == 5
    assert result["copy_rate"] == pytest.approx(1 / 5)          # only "It is cold" is a copy
    assert result["archaic_rate"] == pytest.approx(3 / 5)
    assert "style_accuracy" not in result and "perplexity" not in result


def test_score_with_style_and_likelihood():
    result = M.score(HYPS, REFS, SRCS, style=[1, 1, 0, 0, 1], nll=[2.0, 4.0, 6.0, 8.0, 10.0],
                     n_tokens=[1, 2, 3, 4, 5], n_resamples=100)
    assert result["style_accuracy"] == pytest.approx(0.6)
    assert result["loss"] == pytest.approx(30 / 15)             # per token, not per sentence
    assert result["perplexity"] == pytest.approx(np.exp(2.0))
    assert result["perplexity_ci"][0] <= result["perplexity"] <= result["perplexity_ci"][1]


def test_score_is_deterministic_for_a_seed():
    a = M.score(HYPS, REFS, SRCS, n_resamples=100, seed=1)
    assert a == M.score(HYPS, REFS, SRCS, n_resamples=100, seed=1)
    assert a["chrf_ci"] != M.score(HYPS, REFS, SRCS, n_resamples=100, seed=2)["chrf_ci"]


def test_aggregate_of_all_rows_equals_corpus_metric():
    table = M.sentence_table(HYPS, REFS, SRCS)
    assert M.aggregate(table)["chrf"] == pytest.approx(M.chrf(HYPS, REFS))
    rows = np.array([0, 0, 3])
    assert M.aggregate(table, rows)["chrf"] == pytest.approx(
        M.chrf([HYPS[0], HYPS[0], HYPS[3]], [REFS[0], REFS[0], REFS[3]]))


def test_bootstrap_interval_narrows_with_more_sentences():
    width = lambda r: r["rouge_l_ci"][1] - r["rouge_l_ci"][0]
    small = M.score(HYPS, REFS, SRCS, n_resamples=300)
    large = M.score(HYPS * 20, REFS * 20, SRCS * 20, n_resamples=300)
    assert width(large) < width(small) / 2


def test_bootstrap_rows_shape_and_range():
    rows = M.bootstrap_rows(7, n_resamples=50, seed=0)
    assert rows.shape == (50, 7) and rows.min() >= 0 and rows.max() <= 6


def test_paired_difference_sign_and_interval():
    good = M.sentence_table(REFS, REFS, SRCS)
    bad = M.sentence_table(SRCS, REFS, SRCS)
    diff = M.paired_difference(good, bad, "chrf", n_resamples=300)
    assert diff["difference"] > 0 and diff["ci"][0] > 0 and diff["share_a_better"] == 1
    same = M.paired_difference(good, good, "chrf", n_resamples=50)
    assert same["difference"] == 0 and same["ci"] == [0, 0]

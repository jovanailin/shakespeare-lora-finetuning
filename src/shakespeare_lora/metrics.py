"""Metrics for the rewrites, written out and checked in the tests against sacrebleu and
rouge-score.

- chrF: overlap of character n-grams (n = 1..6) between a rewrite and the reference,
  combined into an F-score that weights recall twice as much as precision. 0 to 100.
- ROUGE-L: F1 of the longest common subsequence of words. 0 to 1.
- archaic rate: share of rewrites with at least one Early Modern English marker
  (thou, thy, doth, hath, 'tis, verbs in -eth ...). It says whether the style is there at
  all, independent of the reference.
- copy rate: share of rewrites that are the input sentence again.

Two more numbers come from models and are passed in: the style accuracy (style.py) and the
perplexity that the language model gives to the reference rewrite.
"""

from __future__ import annotations

import re
from collections import Counter

import numpy as np

CHRF_ORDER = 6
CHRF_BETA = 2.0


# ---------------------------------------------------------------- chrF

def _char_ngrams(text: str, n: int) -> Counter:
    text = "".join(text.split())                      # whitespace does not count
    return Counter(text[i:i + n] for i in range(len(text) - n + 1))


def chrf_statistics(hypothesis: str, reference: str) -> np.ndarray:
    """For every n-gram order: (n-grams in the hypothesis, in the reference, in both)."""
    stats = []
    for n in range(1, CHRF_ORDER + 1):
        hyp, ref = _char_ngrams(hypothesis, n), _char_ngrams(reference, n)
        stats += [sum(hyp.values()), sum(ref.values()), sum((hyp & ref).values())]
    return np.array(stats, dtype=float)


def chrf_from_statistics(stats: np.ndarray) -> float:
    """chrF2 from summed statistics: average the precision and the recall over the n-gram
    orders, then F-beta."""
    precisions, recalls = [], []
    for i in range(CHRF_ORDER):
        n_hyp, n_ref, n_match = stats[3 * i:3 * i + 3]
        if n_hyp > 0 and n_ref > 0:
            precisions.append(n_match / n_hyp)
            recalls.append(n_match / n_ref)
    if not precisions:
        return 0.0
    p, r = float(np.mean(precisions)), float(np.mean(recalls))
    if p + r == 0:
        return 0.0
    beta2 = CHRF_BETA ** 2
    return 100 * (1 + beta2) * p * r / (beta2 * p + r)


def chrf(hypotheses: list[str], references: list[str]) -> float:
    """Corpus chrF: the n-gram counts are summed over all sentences before the F-score."""
    stats = sum(chrf_statistics(h, r) for h, r in zip(hypotheses, references))
    return chrf_from_statistics(stats)


# ---------------------------------------------------------------- ROUGE-L

def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def lcs_length(a: list[str], b: list[str]) -> int:
    """Length of the longest common subsequence, by dynamic programming."""
    previous = [0] * (len(b) + 1)
    for x in a:
        current = [0]
        for j, y in enumerate(b):
            current.append(previous[j] + 1 if x == y else max(previous[j + 1], current[j]))
        previous = current
    return previous[-1]


def rouge_l(hypothesis: str, reference: str) -> float:
    hyp, ref = words(hypothesis), words(reference)
    if not hyp or not ref:
        return 0.0
    lcs = lcs_length(hyp, ref)
    if lcs == 0:
        return 0.0
    precision, recall = lcs / len(hyp), lcs / len(ref)
    return 2 * precision * recall / (precision + recall)


# ---------------------------------------------------------------- style and copying

ARCHAIC_WORDS = {
    "thou", "thee", "thy", "thine", "thyself", "ye", "doth", "dost", "hath", "hast", "shalt",
    "wilt", "canst", "wouldst", "shouldst", "couldst", "didst", "wert", "tis", "twas", "twere",
    "twill", "verily", "prithee", "forsooth", "methinks", "anon", "betwixt", "ere", "oft",
    "nay", "hither", "thither", "whither", "thence", "whence", "wherefore", "alas",
    "perchance", "mayhap", "naught", "aught", "yonder", "fie", "hark", "morrow", "o'er",
    "e'er", "ne'er", "behold", "sirrah", "knave",
}
# verbs in -eth ("maketh", "endureth"); modern words with that ending are excluded
_ETH = re.compile(r"\b[a-z]{2,}eth\b")
_NOT_ARCHAIC = {"teeth", "beth", "seth", "elizabeth", "macbeth", "twentieth", "thirtieth",
                "fortieth", "fiftieth", "sixtieth", "seventieth", "eightieth", "ninetieth"}
# "art" and verbs in -est only count next to "thou" ("thou art", "thou knowest")
_THOU_VERB = re.compile(r"\bthou (art|[a-z]{2,}est)\b|\bart thou\b")


def archaic_markers(text: str) -> list[str]:
    """Early Modern English markers found in a text."""
    lowered = text.lower().replace("\u2019", "'").replace("'tis", "tis").replace("'twas", "twas")
    found = [t for t in re.findall(r"[a-z]+(?:'[a-z]+)?", lowered) if t in ARCHAIC_WORDS]
    found += [m for m in _ETH.findall(lowered) if m not in _NOT_ARCHAIC]
    found += [m.group(0) for m in _THOU_VERB.finditer(lowered)]
    return found


def is_archaic(text: str) -> bool:
    return bool(archaic_markers(text))


def is_copy(hypothesis: str, source: str) -> bool:
    return words(hypothesis) == words(source)


# ---------------------------------------------------------------- scores with bootstrap intervals

def sentence_table(hypotheses: list[str], references: list[str], sources: list[str],
                   style: list[int] | None = None, nll: list[float] | None = None,
                   n_tokens: list[int] | None = None) -> dict:
    """Per-sentence quantities from which every metric (and any resample of it) is computed.

    `style` holds the style classifier's verdict for every hypothesis (1 = Shakespearean).
    `nll` and `n_tokens` hold, for every pair, the summed negative log-likelihood that the
    model gives to the reference and the number of reference tokens.
    """
    table = {
        "chrf_stats": np.stack([chrf_statistics(h, r) for h, r in zip(hypotheses, references)]),
        "rouge_l": np.array([rouge_l(h, r) for h, r in zip(hypotheses, references)]),
        "archaic": np.array([float(is_archaic(h)) for h in hypotheses]),
        "copy": np.array([float(is_copy(h, s)) for h, s in zip(hypotheses, sources)]),
    }
    if style is not None:
        table["style"] = np.array(style, dtype=float)
    if nll is not None:
        table["nll"] = np.array(nll, dtype=float)
        table["n_tokens"] = np.array(n_tokens, dtype=float)
    return table


def aggregate(table: dict, rows: np.ndarray | None = None) -> dict[str, float]:
    if rows is None:
        rows = np.arange(len(table["rouge_l"]))
    result = {
        "chrf": chrf_from_statistics(table["chrf_stats"][rows].sum(axis=0)),
        "rouge_l": float(table["rouge_l"][rows].mean()),
        "archaic_rate": float(table["archaic"][rows].mean()),
        "copy_rate": float(table["copy"][rows].mean()),
    }
    if "style" in table:
        result["style_accuracy"] = float(table["style"][rows].mean())
    if "nll" in table:
        result["loss"] = float(table["nll"][rows].sum() / table["n_tokens"][rows].sum())
        result["perplexity"] = float(np.exp(result["loss"]))
    return result


def bootstrap_rows(n: int, n_resamples: int = 2000, seed: int = 0) -> np.ndarray:
    """Row indices of `n_resamples` bootstrap samples: n rows drawn with replacement."""
    return np.random.default_rng(seed).integers(0, n, size=(n_resamples, n))


def score(hypotheses: list[str], references: list[str], sources: list[str], *,
          style: list[int] | None = None, nll: list[float] | None = None,
          n_tokens: list[int] | None = None, n_resamples: int = 2000, seed: int = 0) -> dict:
    """All metrics with 95% percentile bootstrap intervals over the sentences."""
    table = sentence_table(hypotheses, references, sources, style, nll, n_tokens)
    result = aggregate(table)
    if n_resamples:
        samples = [aggregate(table, rows) for rows in bootstrap_rows(len(hypotheses), n_resamples, seed)]
        for key in list(result):
            values = np.array([s[key] for s in samples])
            result[f"{key}_ci"] = [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]
    result["n"] = len(hypotheses)
    return result


def paired_difference(table_a: dict, table_b: dict, metric: str = "chrf", n_resamples: int = 2000,
                      seed: int = 0) -> dict:
    """Difference a - b of one metric between two systems scored on the same sentences, with a
    paired bootstrap interval: both are evaluated on the same resampled sentences every time."""
    n = len(table_a["rouge_l"])
    diffs = np.array([aggregate(table_a, rows)[metric] - aggregate(table_b, rows)[metric]
                      for rows in bootstrap_rows(n, n_resamples, seed)])
    return {"difference": aggregate(table_a)[metric] - aggregate(table_b)[metric],
            "ci": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
            "share_a_better": float(np.mean(diffs > 0))}

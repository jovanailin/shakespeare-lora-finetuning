"""A small style classifier: is a sentence modern or Shakespearean?

Multinomial naive Bayes on word unigrams, word bigrams and character 3-grams, trained on the
two sides of the training pairs. It is independent of the language model, so it can judge
the style of a rewrite without a reference: "style accuracy" is the share of rewrites that
it calls Shakespearean.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from .data import Pair


def features(text: str) -> list[str]:
    tokens = re.findall(r"[a-z]+(?:'[a-z]+)?|[0-9]+|[^\sa-z0-9]", text.lower())
    grams = [f"w:{t}" for t in tokens]
    grams += [f"b:{a} {b}" for a, b in zip(tokens, tokens[1:])]
    padded = f" {' '.join(tokens)} "
    grams += [f"c:{padded[i:i + 3]}" for i in range(len(padded) - 2)]
    return grams


class StyleClassifier:
    """Naive Bayes with add-one smoothing. Class 1 is Shakespearean, class 0 modern."""

    def __init__(self, smoothing: float = 1.0):
        self.smoothing = smoothing

    def fit(self, texts: list[str], labels: list[int]) -> "StyleClassifier":
        self.counts = {0: Counter(), 1: Counter()}
        n = Counter(labels)
        for text, label in zip(texts, labels):
            self.counts[label].update(features(text))
        self.vocabulary = set(self.counts[0]) | set(self.counts[1])
        self.totals = {c: sum(self.counts[c].values()) for c in (0, 1)}
        self.log_prior = {c: math.log(n[c] / len(labels)) for c in (0, 1)}
        return self

    @classmethod
    def from_pairs(cls, pairs: list[Pair]) -> "StyleClassifier":
        texts = [p.modern for p in pairs] + [p.shakespearean for p in pairs]
        return cls().fit(texts, [0] * len(pairs) + [1] * len(pairs))

    def log_odds(self, text: str) -> float:
        """log P(Shakespearean | text) - log P(modern | text). Unseen features are ignored."""
        score = self.log_prior[1] - self.log_prior[0]
        v = len(self.vocabulary)
        for f in features(text):
            if f in self.vocabulary:
                score += math.log((self.counts[1][f] + self.smoothing) / (self.totals[1] + self.smoothing * v))
                score -= math.log((self.counts[0][f] + self.smoothing) / (self.totals[0] + self.smoothing * v))
        return score

    def probability(self, text: str) -> float:
        return 1 / (1 + math.exp(-max(-50.0, min(50.0, self.log_odds(text)))))

    def predict(self, texts: list[str]) -> list[int]:
        return [int(self.log_odds(t) > 0) for t in texts]

    def accuracy(self, pairs: list[Pair]) -> float:
        """Share of held-out sentences (both sides of the pairs) given the right style."""
        predictions = self.predict([p.modern for p in pairs] + [p.shakespearean for p in pairs])
        truth = [0] * len(pairs) + [1] * len(pairs)
        return sum(p == t for p, t in zip(predictions, truth)) / len(truth)

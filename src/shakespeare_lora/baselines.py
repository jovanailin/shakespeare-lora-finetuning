"""Two baselines that need no model.

- copy: return the modern sentence unchanged. Any useful rewriter must beat it on chrF,
  because a rewrite shares many words with its source.
- rules: swap a few dozen words for their Early Modern English forms (you -> thou,
  does -> doth ...). It shows how far a dictionary gets.
"""

from __future__ import annotations

import re

REPLACEMENTS = [
    (r"\byou are\b", "thou art"), (r"\byou're\b", "thou art"), (r"\bare you\b", "art thou"),
    (r"\byou have\b", "thou hast"), (r"\byou've\b", "thou hast"), (r"\bhave you\b", "hast thou"),
    (r"\byou do\b", "thou dost"), (r"\bdo you\b", "dost thou"), (r"\byou will\b", "thou wilt"),
    (r"\byou'll\b", "thou wilt"), (r"\byou can\b", "thou canst"), (r"\bcan you\b", "canst thou"),
    (r"\byourself\b", "thyself"), (r"\byours\b", "thine"), (r"\byour\b", "thy"),
    (r"\byou\b", "thou"),
    (r"\bit is\b", "'tis"), (r"\bit's\b", "'tis"), (r"\bit was\b", "'twas"),
    (r"\bdoesn't\b", "doth not"), (r"\bdoes not\b", "doth not"), (r"\bdoes\b", "doth"),
    (r"\bhasn't\b", "hath not"), (r"\bhas\b", "hath"), (r"\bdon't\b", "do not"),
    (r"\bisn't\b", "is not"), (r"\bcan't\b", "cannot"), (r"\bwon't\b", "shall not"),
    (r"\bwill\b", "shall"), (r"\bi'm\b", "I am"), (r"\bhe's\b", "he is"), (r"\bshe's\b", "she is"),
    (r"\bthat's\b", "that is"), (r"\bthey're\b", "they are"), (r"\bwe're\b", "we are"),
    (r"\bgonna\b", "shall"), (r"\bwanna\b", "wish to"), (r"\bain't\b", "is not"),
    (r"\breally\b", "verily"), (r"\bvery\b", "most"), (r"\bso\b", "most"), (r"\btruly\b", "verily"),
    (r"\bhonestly\b", "in truth"), (r"\bmy\b", "mine"), (r"\bbefore\b", "ere"),
    (r"\bbetween\b", "betwixt"), (r"\bsoon\b", "anon"), (r"\boften\b", "oft"),
    (r"\bnothing\b", "naught"), (r"\bno\b", "nay"), (r"\byes\b", "aye"), (r"\bhere\b", "hither"),
    (r"\bfriend\b", "companion"), (r"\bfriends\b", "companions"), (r"\bstop\b", "cease"),
    (r"\blook\b", "behold"), (r"\bwow\b", "forsooth"), (r"\bplease\b", "prithee"),
]


def _match_case(replacement: str, original: str) -> str:
    if not original[0].isupper():
        return replacement
    first = next(i for i, c in enumerate(replacement) if c.isalpha())     # skip the ' of 'tis
    return replacement[:first] + replacement[first].upper() + replacement[first + 1:]


def copy_baseline(sentence: str) -> str:
    return sentence


def rule_baseline(sentence: str) -> str:
    for pattern, replacement in REPLACEMENTS:
        sentence = re.sub(pattern, lambda m, r=replacement: _match_case(r, m.group(0)), sentence,
                          flags=re.IGNORECASE)
    return sentence


BASELINES = {"copy": copy_baseline, "rules": rule_baseline}

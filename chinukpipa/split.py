"""Train/test split of Chinook words, shared by the recognizer and the synthetic-data generator.

The split is by *word*: the same word (after removing case, accents and punctuation) is always on the same side.
Two different Roman spellings can still give the same sign tokens (``ya'ka`` and ``Iaka`` are both ``E A K A``),
and the recognizer only ever sees the tokens, so a training row with a test word's tokens is the test word under
another spelling. ``held_out_tokens`` collects the test side's token strings and ``is_lookalike`` tells training
code to drop such rows. The test side itself is never changed by this, so scores stay comparable with earlier
runs; only the training side loses its look-alikes. Synthetic renderings of test words are dropped the same way
(see ``chinukpipa.htr.train``).

    >>> split_of("kamooks")
    'train'
    >>> rows = [{"latin": "a'yas", "tokens_rule": "A E A S", "language": "chn"}]
    >>> sorted(held_out_tokens(rows, seed="v0"))
    ['A E A S']
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Iterable


def word_key(latin: str) -> str:
    s = unicodedata.normalize("NFD", latin.lower())
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z]", "", s)


FOLDS = 5


def fold_of(latin: str) -> int:
    """The one fold (0 ... FOLDS - 1) in which this word is tested."""
    return int(hashlib.sha1(("fold" + word_key(latin)).encode()).hexdigest(), 16) % FOLDS


def split_of(latin: str, test_frac: float = 0.2, seed: str = "v0") -> str:
    """Deterministic split by word: 'test' for about `test_frac` of words, else 'train'.

    Seeds v0, v1, ... each draw their own random test set, so different seeds share test words. Seeds fold0 ...
    fold4 are the five disjoint parts of one 5-fold split: together they test every word exactly once."""
    if seed.startswith("fold"):
        return "test" if fold_of(latin) == int(seed[4:]) else "train"
    h = int(hashlib.sha1((seed + word_key(latin)).encode()).hexdigest(), 16) % 1000
    return "test" if h < test_frac * 1000 else "train"


def row_tokens(row: dict) -> str | None:
    """The label a ground-truth row is trained and scored on: checked tokens if any, else the rule tokens."""
    return row.get("tokens_verified") or row.get("tokens_rule")


def held_out_tokens(rows: Iterable[dict], seed: str = "v0", test_frac: float = 0.2) -> set[str]:
    """Token strings of every Chinook row on the test side of split `seed`."""
    return {
        t
        for r in rows
        if r.get("language") == "chn" and (t := row_tokens(r)) and split_of(r["latin"], test_frac, seed) == "test"
    }


def is_lookalike(row: dict, test_tokens: set[str], seed: str = "v0", test_frac: float = 0.2) -> bool:
    """True for a training-side row whose tokens equal a test row's tokens (a test word under another spelling)."""
    return split_of(row["latin"], test_frac, seed) == "train" and row_tokens(row) in test_tokens

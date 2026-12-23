"""Held-out split hygiene, on the real ground truth (no PyTorch needed).

These pin the test sets: if a change to the split or the data moves a word between sides, the frozen counts
below fail, and every published score made on the old sets stops being comparable. Change them only on purpose,
together with a note in the recognizer's README."""

import json
import os

import pytest

from chinukpipa.split import held_out_tokens, is_lookalike, row_tokens, split_of

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OLD = ["data/gt/vocab_annotations.jsonl", "data/gt/copy_annotations.jsonl"]
ALL = [*OLD, "data/gt/rudiments1924_annotations.jsonl"]
SEEDS = ["v0", "v1", "v2", "v3", "v4"]
# test words of the 1892 and 1898 lists per split (copies left out), as reported in chinukpipa/htr/README.md
FROZEN_OLD_TEST = {"v0": 86, "v1": 92, "v2": 108, "v3": 96, "v4": 92}


def load(files):
    rows = []
    for f in files:
        with open(os.path.join(ROOT, f), encoding="utf-8") as fh:
            rows += [json.loads(line) for line in fh]
    return [r for r in rows if r.get("language") == "chn" and row_tokens(r)]


def _test_rows(rows, seed):
    return [r for r in rows if split_of(r["latin"], seed=seed) == "test" and not r.get("copy_of")]


@pytest.mark.parametrize("seed", SEEDS)
def test_old_test_sets_are_frozen(seed):
    rows = load(OLD)
    assert len(_test_rows(rows, seed)) == FROZEN_OLD_TEST[seed]
    assert sum(FROZEN_OLD_TEST.values()) == 474


@pytest.mark.parametrize("files", [OLD, ALL], ids=["1892+1898", "all"])
@pytest.mark.parametrize("seed", SEEDS)
def test_no_test_label_left_in_training(files, seed):
    rows = load(files)
    held = held_out_tokens(rows, seed=seed)
    train = [r for r in rows if split_of(r["latin"], seed=seed) == "train" and not is_lookalike(r, held, seed=seed)]
    assert not {row_tokens(r) for r in train} & held


def test_lookalikes_exist_and_are_counted():
    """The leak the filter closes is real. RealDataset's docstring quotes 23 and 40, the counts before the label
    corrections of 2026-12-23."""

    def leaked(files):
        rows, n = load(files), 0
        for s in SEEDS:
            train = {row_tokens(r) for r in rows if split_of(r["latin"], seed=s) == "train"}
            n += sum(row_tokens(r) in train for r in _test_rows(rows, s) if r["source"] != "LJ1924")
        return n

    assert leaked(OLD) == 28
    assert leaked(ALL) == 49


def test_lookalike_is_a_respelling():
    a, b = {"latin": "a'yas", "tokens_rule": "A E A S"}, {"latin": "ayass", "tokens_rule": "A E A S"}
    assert split_of(a["latin"]) == "test" and split_of(b["latin"]) == "train"
    assert is_lookalike(b, held_out_tokens([{**a, "language": "chn"}]))


def test_five_folds_test_every_word_once():
    """The seeds v0 ... v4 overlap (their 472 test rows are 306 images of 235 words); fold0 ... fold4 do not."""
    rows = [r for r in load(OLD) if not r.get("copy_of")]
    sides = [[split_of(r["latin"], seed=f"fold{k}") for k in range(5)] for r in rows]
    assert all(s.count("test") == 1 for s in sides)
    sizes = [sum(s[k] == "test" for s in sides) for k in range(5)]
    assert min(sizes) > 60
    assert sum(sizes) == len(rows)

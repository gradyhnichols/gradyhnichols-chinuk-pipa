"""The ground-truth labels, the rules and the tools built on them agree with each other."""

import csv
import glob
import json
import os

import numpy as np
import pytest
from PIL import Image

from chinukpipa.gt.make_crops import clear_border_ink, own_ink_lost
from chinukpipa.htr.contexts import token_sources
from chinukpipa.htr.normalize import normalize, stretch_contrast
from chinukpipa.synth import lexicon_words
from chinukpipa.translit import latin_to_tokens

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = sorted(glob.glob(os.path.join(ROOT, "data", "gt", "*_annotations.jsonl")))


def rows(path):
    with open(path, encoding="utf-8") as f:
        return [r for r in map(json.loads, f) if r["tokens_rule"]]


@pytest.mark.parametrize("path", FILES, ids=os.path.basename)
def test_rule_tokens_follow_the_rules(path):
    for r in rows(path):
        assert r["tokens_rule"] == " ".join(latin_to_tokens(r["latin"])), r["id"]


@pytest.mark.parametrize("path", FILES, ids=os.path.basename)
def test_token_sources_segments_like_the_transliterator(path):
    """contexts.py and hypotheses.py skip a word without a message when the two disagree."""
    for r in rows(path):
        assert [s[0] for s in token_sources(r["latin"])] == latin_to_tokens(r["latin"]), r["latin"]


def test_copies_carry_their_originals_label():
    vocab = {r["id"]: r for r in rows(os.path.join(ROOT, "data", "gt", "vocab_annotations.jsonl"))}
    for r in rows(os.path.join(ROOT, "data", "gt", "copy_annotations.jsonl")):
        o = vocab[r["copy_of"]]
        assert (r["latin"], r["tokens_rule"], r["tokens_verified"]) == (
            o["latin"],
            o["tokens_rule"],
            o["tokens_verified"],
        )


def test_synthetic_words_cover_the_word_list():
    """No headword is left out because one particular split holds it out: the trainer drops test words itself."""
    path = os.path.join(ROOT, "data", "lexicon", "lexicon_merged.tsv")
    with open(path, encoding="utf-8") as f:
        want = {
            r["headword"].strip()
            for r in csv.DictReader(f, delimiter="\t")
            if r["best_conf"] in ("A", "B") and r["headword"].strip().isalpha()
        }
    assert set(lexicon_words(path)) == want


def _word_with_neighbour(paper=150):
    """A dark word on grey paper with a neighbour's stroke running into the top border."""
    g = np.full((60, 120), paper, np.uint8)
    g[30:34, 20:100] = 20
    g[0:14, 40:70] = 20
    return Image.fromarray(g)


def test_cleaning_on_grey_paper_keeps_the_word():
    out = clear_border_ink(_word_with_neighbour())
    assert np.asarray(out)[5, 50] == 150  # painted with paper, not white
    assert normalize(stretch_contrast(out)).width > 60  # was a 16-pixel speck when painted white


def test_tight_box_is_reported():
    g = np.full((60, 120), 150, np.uint8)
    g[25:45, 60:120] = 20  # the word's own sign, cut by the right border
    g[25:29, 10:50] = 20
    assert own_ink_lost(Image.fromarray(g)) > 0.25
    assert own_ink_lost(_word_with_neighbour()) < 0.6

"""The paired comparison of evaluation files (no PyTorch needed)."""

import json
import os

from chinukpipa.htr.paired import compare, mcnemar_exact

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_mcnemar_is_symmetric_and_bounded():
    assert mcnemar_exact(3, 7) == mcnemar_exact(7, 3)
    assert mcnemar_exact(5, 5) == 1.0
    assert 0 < mcnemar_exact(0, 10) < 0.01


def test_a_file_against_itself_has_no_discordant_items():
    rows = json.load(open(os.path.join(ROOT, "results/cv_rules_v2/base_v0.json"), encoding="utf-8"))["rows"]
    res = compare(rows, rows)
    assert res["n"] == len(rows) == 85
    assert all(
        res[m]["only_a"] == res[m]["only_b"] == 0 and res[m]["p"] == 1.0
        for m in ("lexicon_top1", "lexicon_top5", "exact")
    )


def test_two_published_configurations():
    """base vs synth3 on split v0: the published files, compared item by item."""

    def load(n):
        return json.load(open(os.path.join(ROOT, f"results/cv_rules_v2/{n}_v0.json"), encoding="utf-8"))

    a, b = load("base"), load("synth3")
    res = compare(a["rows"], b["rows"])
    assert res["n"] == 85
    assert res["lexicon_top1"]["a"] == round(a["summary"]["lexicon_top1"] * 85)
    assert res["lexicon_top1"]["b"] == round(b["summary"]["lexicon_top1"] * 85)

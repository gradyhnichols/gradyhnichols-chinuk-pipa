# Changelog

All notable changes. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions
follow [Semantic Versioning](https://semver.org/) (0.x: anything may still change).

## [0.4.1] - unreleased

### Fixed
- **Ground-truth audit (2026-12-23, AI-made, not yet checked by a person).** All 1,841 Roman labels were compared
  with the scans again. 43 rows had wrong sign tokens (plus 6 copies): 5 misread Roman words (*Shante*, *Stiwilh*,
  *Moola*, *Patl*, *i'tlooilh*), 30 rows labelled by wrong rules (next line), and 8 rows whose outline differs from
  the Roman spelling beside it, now in `tokens_verified`. Each row's `notes` give the reason.
- **Spelling-to-sign rules:** *j* is SH (the arch without a dot), *tj* is one CH, a word-initial *k'* is KH, *aou*
  and *a'oo* are OW. See `docs/rule_notes.md`.
- **Crop cleaning erased the words' own signs** in 17 crops whose boxes were too tight (e.g. *Kopa* lost P A); the
  boxes are widened, and `make_crops` now reports such rows.
- **Crop cleaning on grey scans** painted pure white, which made the normalizer take the paper for ink: 8 word
  images reached the recognizer as a black speck. It now paints the paper's own grey.
- `synth.py` never drew the words that split `v0` holds out, whatever the split, so 304 headwords were missing from
  the synthetic data of splits `v1` to `v4` and of the final models. The trainer already drops test words itself.
- `contexts.py` and `hypotheses.py` skipped words with *aw* = OW without a message.
- **Look-alike test leak.** Real training rows whose sign tokens equal a held-out test word's tokens (the same
  word under another Roman spelling) are now dropped from training: 23 of 472 test words (5%) on the 1892 and
  1898 lists, 40 (8%) with the 1924 book. Test sets are unchanged, so old and new results compare word by word.
- Every file the code opens is closed; JSON results are written to a temporary file and then moved into place,
  so a run that dies mid-write leaves no truncated result.
- NumPy's random generator is seeded in training, so runs repeat exactly.

### Added
- Split seeds `fold0` ... `fold4`: five disjoint folds that test every word once. The seeds `v0` ... `v4` overlap.
- `tests/test_labels.py`: labels against rules, copies against originals, word-list coverage, crop cleaning.
- Run provenance (git commit and dirty flag, data checksums, Python and package versions, device) in every
  training `metrics.json` and evaluation output.
- `python -m chinukpipa.htr.paired`: exact McNemar test between two evaluation files on the same words.
- Tests that freeze the held-out test sets and check that no test word reaches training.
- GitHub Actions CI: Ruff format and lint, mypy, and pytest on Python 3.10, 3.12 and 3.13.
- pre-commit hooks, `.editorconfig`, Dependabot for Actions, `py.typed`, PEP 735 `dev` dependency group.

### Changed
- Packaging metadata follows PEP 621/639 (SPDX licence, project URLs, classifiers); requires Pillow 9.1 or later.
- Whole codebase formatted with Ruff and modernized (built-in generics, `X | None`, f-strings, `itertools.pairwise`,
  Pillow's `Image.Resampling` and `Image.Transform`). The format-only commit is listed in `.git-blame-ignore-revs`.

## [0.4.0] - 2026-10-10

- Release fixes from an independent review. See the git history for earlier changes.

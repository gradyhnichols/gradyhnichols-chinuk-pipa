# Changelog

All notable changes. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions
follow [Semantic Versioning](https://semver.org/) (0.x: anything may still change).

## [0.4.1] - unreleased

### Fixed
- **Look-alike test leak.** Real training rows whose sign tokens equal a held-out test word's tokens (the same
  word under another Roman spelling) are now dropped from training: 23 of 472 test words (5%) on the 1892 and
  1898 lists, 40 (8%) with the 1924 book. Test sets are unchanged, so old and new results compare word by word.
- **Look-alike test leak, measured.** The base configuration was retrained on the five word splits after the fix: mean
  first choice 68.5% → 65.3% (−3.1 points, pooled McNemar p = 0.11), top five 86.5% → 87.4% (+0.9). See
  `results/fix_2026-11/summary.md`.
- Provenance stores data file paths with forward slashes on every system, so runs made on Windows and Linux compare.
- Every file the code opens is closed; JSON results are written to a temporary file and then moved into place,
  so a run that dies mid-write leaves no truncated result.
- NumPy's random generator is seeded in training, so runs repeat exactly.

### Added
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

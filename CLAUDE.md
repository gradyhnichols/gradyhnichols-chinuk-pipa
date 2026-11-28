# Working in this repository

Rules for any session (human or AI) changing code or data here. The README says what the project is.

## Before you push
- `ruff check .` and `python -m pytest -q` pass (CI runs both on every pull request, with CPU PyTorch).
- Work on a branch and open a pull request; `main` changes only by merge.
- Never commit page images, model weights or run folders (`runs/`, `synth/`); commit coordinates and the script
  that regenerates them.

## Held-out tests
- The split is by word (`chinukpipa/split.py`), and the training side also drops look-alikes: rows whose tokens
  equal a test row's tokens. Synthetic data is filtered the same way. Keep both when adding a data source.
- `tests/test_split.py` pins the test sets. If a change moves words between sides, that test fails on purpose:
  old scores then stop being comparable, and the README has to say so.
- A page or item used to choose between changes is a development set, not a test. Say which kind of "unseen"
  every number is (new word, new spelling, new book, new page).
- Write the question, metric, test set and adoption rule (gain, test, significance check) before running.
  Compare models on the same items (paired; exact McNemar on the items where they differ) and report the
  spread over splits or seeds.

## Results
- Every results file says what made it: `train.py` and `evaluate.py` write `provenance` (commit, dirty flag,
  SHA-256 of every input file, package versions). A number from a dirty tree is not reproducible from the commit.
- Factual claims carry an evidence tag (VERIFIED / COMPUTED / INFERRED / UNVERIFIED) and a source.
- Training runs on local hardware (the maintainer's laptop GPU), not paid cloud compute.

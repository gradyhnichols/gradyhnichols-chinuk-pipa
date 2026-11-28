# Contributing

Thank you. Every checked reading moves this forward.

## Ways to help (no coding needed)
1. **Check readings.** Open an issue titled `reading: <id>` with the row id from `data/gt/vocab_annotations.jsonl`
   and what you read in the image. Say how sure you are.
2. **Report an error** in the notes: quote the line, give the source that says otherwise.
3. **Point us to sources**: digitized Chinuk Pipa books and periodicals we have missed. This project does not
   transcribe or publish letters written by Indigenous people; decisions about those belong to their communities.

## Code
- Python ≥ 3.10. Keep functions small and documented; add a usage example in the module docstring.
- `ruff format --check .`, `ruff check .`, `mypy` and `python -m pytest -q` must pass; CI runs them on every pull request. See CLAUDE.md for the
  held-out test rules.
- Never commit page images from sources that do not allow redistribution; commit coordinates + a regeneration script.
- Be polite to servers: ≥ 1 s between requests and an honest User-Agent naming the project.
- Factual claims should carry an evidence tag (VERIFIED / COMPUTED / INFERRED / UNVERIFIED) and a source.

## Community
Be kind. Credit people. Communities' wishes about their own languages come first.

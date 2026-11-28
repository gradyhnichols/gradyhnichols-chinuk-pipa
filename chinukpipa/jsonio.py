"""Small helpers for the JSON and JSON Lines files the pipeline reads and writes.

Every file is UTF-8 and is closed before the function returns, so a crash mid-run never leaves a half-written
result behind silently, and Windows never sees a file still held open.

>>> import tempfile, os
>>> d = tempfile.mkdtemp()
>>> write_json({"word": "kamooks"}, os.path.join(d, "a.json"))
>>> read_json(os.path.join(d, "a.json"))
{'word': 'kamooks'}
>>> _ = open(os.path.join(d, "b.jsonl"), "w", encoding="utf-8").write('{"id": 1}\\n\\n{"id": 2}\\n')
>>> read_jsonl(os.path.join(d, "b.jsonl"))
[{'id': 1}, {'id': 2}]
"""

from __future__ import annotations

import json
import os
from typing import Any

PathLike = str | os.PathLike[str]


def read_json(path: PathLike) -> Any:
    """Load one JSON document."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path: PathLike) -> list[Any]:
    """Load a JSON Lines file, one object per non-blank line."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(obj: Any, path: PathLike, *, indent: int | None = 1, ensure_ascii: bool = False) -> None:
    """Write one JSON document, replacing the file only once the whole document is written."""
    tmp = f"{os.fspath(path)}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=indent, ensure_ascii=ensure_ascii)
        f.write("\n")
    os.replace(tmp, path)

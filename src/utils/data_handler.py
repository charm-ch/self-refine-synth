from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional


def ensure_parent_dir(path: str | Path) -> None:
    """Ensure the parent directory of a file path exists.

    Creates parent directories recursively if they don't exist.

    Args:
        path: File path whose parent directory should be created.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def read_jsonl(path: str | Path) -> Iterator[Dict[str, Any]]:
    """Read JSONL (JSON Lines) file and yield each line as a dictionary.

    Skips empty lines. Returns empty iterator if file doesn't exist.

    Args:
        path: Path to the JSONL file.

    Yields:
        Dictionary parsed from each non-empty line.
    """
    p = Path(path)
    if not p.exists():
        return iter(())
    def _iter() -> Iterator[Dict[str, Any]]:
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                yield json.loads(line)
    return _iter()


def write_jsonl(path: str | Path, rows: Iterable[Dict[str, Any]], append: bool = False) -> None:
    """Write dictionaries to a JSONL file.

    Creates parent directories if needed. Each dictionary is written as one line.

    Args:
        path: Output file path.
        rows: Iterable of dictionaries to write.
        append: If True, append to existing file; otherwise overwrite.
    """
    ensure_parent_dir(path)
    mode = "a" if append else "w"
    with Path(path).open(mode, encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def append_jsonl(path: str | Path, row: Dict[str, Any]) -> None:
    """Append a single dictionary as one line to a JSONL file.

    Convenience wrapper around write_jsonl for single-row appends.

    Args:
        path: Output file path.
        row: Dictionary to append.
    """
    write_jsonl(path, [row], append=True)


def load_or_seed_jsonl(path: str | Path, seed_rows: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    """Load JSONL file, or create it with seed data if it doesn't exist.

    Args:
        path: Path to the JSONL file.
        seed_rows: Optional list of dictionaries to write if file is missing.

    Returns:
        List of dictionaries from the file, or seed_rows if file was created.
        Returns empty list if file doesn't exist and seed_rows is None.
    """
    rows = list(read_jsonl(path))
    if rows:
        return rows
    if seed_rows is None:
        return []
    write_jsonl(path, seed_rows, append=False)
    return seed_rows


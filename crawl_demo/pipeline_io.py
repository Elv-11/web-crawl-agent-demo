"""Run-local artifacts: readers must not see partially written checkpoints."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile('w', dir=path.parent, encoding='utf-8', delete=False) as tmp:
        name = Path(tmp.name)
        try:
            tmp.write(text)
            tmp.close()
            name.replace(path)
        finally:
            name.unlink(missing_ok=True)


def write_json(path: Path, obj: Any) -> None:
    write_text(path, json.dumps(obj, ensure_ascii=False, indent=1, allow_nan=False) + '\n')


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))

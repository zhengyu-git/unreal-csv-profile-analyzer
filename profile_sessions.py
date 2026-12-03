from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

from profile_data import FieldKey, is_capture_file
from profile_i18n import tr

if TYPE_CHECKING:
    from profile_charts import Capture


SESSION_SUFFIX = ".profile-session.json"
SESSION_FILTER = "性能对比会话 (*.profile-session.json)"
SESSION_FORMAT = "unreal-csv-profile-analyzer"


@dataclass
class Session:
    sources: dict[str, tuple[Path, dict]]
    state: dict

    def source_id(self, name: str) -> str | None:
        index = self.state.get(name)
        if type(index) is int and 0 <= index < len(self.sources):
            return list(self.sources)[index]
        return None


@dataclass
class SessionImport:
    session: Session
    ready: dict[str, Capture] = field(default_factory=dict)
    cancelled: bool = False


def file_reference(path: Path, session_file: Path) -> str:
    return str(path.relative_to(session_file.parent)) if path.is_relative_to(session_file.parent) else str(path)


def read_session(path: Path) -> Session:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict) or payload.get("format") != SESSION_FORMAT or payload.get("version") != 1:
        raise ValueError(tr("文件不是受支持的性能对比会话。"))
    entries = payload.get("files")
    if not isinstance(entries, list) or not entries:
        raise ValueError(tr("会话中没有 CSV 文件。"))
    sources = {}
    for entry in entries:
        reference = entry.get("path") if isinstance(entry, dict) else None
        if not isinstance(reference, str) or not reference.strip() or "\0" in reference:
            raise ValueError(tr("会话中有无效的 CSV 路径。"))
        source = Path(os.path.abspath(path.parent / reference))
        key = os.path.normcase(str(source))
        if not is_capture_file(source) or key in sources:
            raise ValueError(tr("会话中有无效或重复的 CSV 路径。"))
        sources[key] = (source, entry)
    return Session(sources, payload)


def write_session(path: Path, payload: dict) -> None:
    temp = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
            json.dump({"format": SESSION_FORMAT, "version": 1, **payload}, stream,
                      ensure_ascii=False, indent=2, allow_nan=False)
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def saved_field(value) -> FieldKey | None:
    if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and type(value[1]) is int:
        return value[0], value[1]
    return None


def saved_range(value, axis: str) -> tuple[float, float] | None:
    if not isinstance(value, list) or len(value) != 2 or any(type(number) not in (int, float) for number in value):
        return None
    try:
        first, last = map(float, value)
    except OverflowError:
        return None
    if not math.isfinite(first) or not math.isfinite(last) or first > last:
        return None
    if axis == "frame" and (first < 1 or not first.is_integer() or not last.is_integer()):
        return None
    if axis == "time" and first < 0:
        return None
    return first, last

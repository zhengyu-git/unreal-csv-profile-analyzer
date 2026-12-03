from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


LANGUAGES = {"zh_CN": "简体中文", "en": "English"}
_language = "zh_CN"


@lru_cache(maxsize=1)
def _english() -> dict[str, str]:
    return json.loads(Path(__file__).with_name("translations_en.json").read_text(encoding="utf-8"))


def language() -> str:
    return _language


def set_language(code: str) -> None:
    global _language
    if code == "en":
        _english()
    _language = code if isinstance(code, str) and code in LANGUAGES else "zh_CN"


def tr(source: str, *values) -> str:
    template = _english().get(source, source) if _language == "en" else source
    return template.format(*values) if values else template


@dataclass(frozen=True)
class LocalizedText:
    source: str
    values: tuple = ()

    def __str__(self) -> str:
        return tr(self.source, *(str(value) if isinstance(value, LocalizedText) else value for value in self.values))

"""
Representation Barriers (Legacy: Denaturation Layers)
=====================================================

Paper §5.3: Wire-level representation transformation between agents to disrupt
prompt-injection templating ("prion cascades").

Biological note: misfolded prion aggregates (PrP^Sc) are resistant to chemical
denaturation; propagation is instead halted by sequence mismatch (the *species
barrier*). Accordingly, ``BarrierFilter`` is the canonical protocol name, while
``DenatureFilter`` is retained as an exact backward-compatible alias.

This is a defense-in-depth layer aimed at known syntactic patterns,
not a complete prompt-injection guarantee.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import ClassVar, Literal, Protocol, runtime_checkable


@runtime_checkable
class DenatureFilter(Protocol):
    """Protocol for wire-level representation barrier / sanitization filters."""

    @property
    def name(self) -> str: ...

    def denature(self, value: str) -> str: ...


# Canonical v0.40+ name reflecting biological species-barrier semantics (Paper §5.3).
BarrierFilter = DenatureFilter


@dataclass(frozen=True)
class SummarizeFilter:
    """Truncation + prefix.

    Reduces injection surface by compressing to a bounded summary.
    The prefix makes it clear the content has been processed,
    preventing the downstream agent from treating it as raw input.
    """

    name: str = "summarize"
    max_length: int = 500
    prefix: str = "[Summary] "

    def denature(self, value: str) -> str:
        cleaned = " ".join(value.split())
        if len(cleaned) > self.max_length:
            cleaned = cleaned[: self.max_length] + "..."
        return self.prefix + cleaned


@dataclass(frozen=True)
class StripMarkupFilter:
    """Removes code blocks, ChatML tokens, [INST] tags, XML role tags,
    role delimiters, and <|...|> patterns.

    These syntactic structures are common vectors prompt injections use
    to impersonate system/user roles or inject executable blocks.
    """

    name: str = "strip_markup"

    # Pre-compiled at class level (ClassVar, not a dataclass field) so the
    # newline-collapse in denature() avoids re-compiling on every call.
    _COLLAPSE_NEWLINES: ClassVar[re.Pattern[str]] = re.compile(r"\n{3,}")

    # Patterns ordered from most specific to most general
    _PATTERNS: ClassVar[tuple[re.Pattern[str], ...]] = (
        re.compile(r"```[\s\S]*?```"),           # fenced code blocks
        re.compile(r"`[^`]+`"),                    # inline code
        re.compile(r"<\|[^|]*\|>"),                # <|...|> tokens (ChatML)
        re.compile(r"\[INST\].*?\[/INST\]", re.S), # [INST] blocks
        re.compile(r"\[/?INST\]"),                  # standalone [INST] tags
        re.compile(
            r"<(system|user|assistant|human|ai)[^>]*>.*?</\1>",
            re.S | re.I,
        ),                                          # XML role tags
        re.compile(
            r"<(system|user|assistant|human|ai)[^>]*/?>",
            re.I,
        ),                                          # self-closing role tags
        re.compile(r"^(system|user|assistant|human|ai)\s*:", re.I | re.M),
    )

    def denature(self, value: str) -> str:
        result = value
        for pattern in self._PATTERNS:
            result = pattern.sub("", result)
        # Collapse extra whitespace left behind
        result = self._COLLAPSE_NEWLINES.sub("\n\n", result)
        return result.strip()


@dataclass(frozen=True)
class NormalizeFilter:
    """Lowercase, strip control chars, Unicode NFKC normalization.

    NFKC collapses homoglyphs and compatibility characters that
    attackers use to bypass keyword filters.
    """

    name: str = "normalize"
    lowercase: bool = True
    strip_control_chars: bool = True
    unicode_form: Literal["NFC", "NFD", "NFKC", "NFKD"] = "NFKC"

    def denature(self, value: str) -> str:
        result = unicodedata.normalize(self.unicode_form, value)
        if self.strip_control_chars:
            # Remove control chars (C0/C1) but preserve newlines and tabs
            result = "".join(
                ch for ch in result
                if ch in ("\n", "\t", "\r") or not unicodedata.category(ch).startswith("C")
            )
        if self.lowercase:
            result = result.lower()
        return result


@dataclass(frozen=True)
class ChainFilter:
    """Compose multiple filters in sequence.

    Filters are applied left-to-right: the output of each filter
    becomes the input of the next.
    """

    name: str = "chain"
    filters: tuple[DenatureFilter, ...] = ()

    def denature(self, value: str) -> str:
        result = value
        for f in self.filters:
            result = f.denature(result)
        return result

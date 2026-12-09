"""Text that remembers where each of its characters came from in the user's input.

Text preparation edits the input (stripping, character replacements, capitalization, added
punctuation, padding) before the model reads it. Word timestamps need to know which input word
each prepared character belongs to, so preparation runs on `TrackedText`, whose operations mirror
the `str` ones it uses and carry each character's origin along.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TrackedText:
    text: str
    # For each character of `text`, the index in the input of the character it came from, or
    # None when preparation inserted it.
    origins: tuple[int | None, ...]

    def __post_init__(self):
        if len(self.text) != len(self.origins):
            raise ValueError("TrackedText needs one origin per character")

    @classmethod
    def source(cls, text: str) -> TrackedText:
        """The input itself: every character is its own origin."""
        return cls(text, tuple(range(len(text))))

    @classmethod
    def inserted(cls, text: str, origin: int | None = None) -> TrackedText:
        """Text added by preparation, attributed to `origin` when it replaces input text."""
        return cls(text, (origin,) * len(text))

    @classmethod
    def join(cls, parts: list[TrackedText]) -> TrackedText:
        return cls(
            "".join(part.text for part in parts),
            tuple(origin for part in parts for origin in part.origins),
        )

    def __len__(self) -> int:
        return len(self.text)

    def __getitem__(self, index: slice) -> TrackedText:
        return TrackedText(self.text[index], self.origins[index])

    def __add__(self, other: TrackedText) -> TrackedText:
        return TrackedText(self.text + other.text, self.origins + other.origins)

    def strip(self, chars: str | None = None) -> TrackedText:
        return self.lstrip(chars).rstrip(chars)

    def lstrip(self, chars: str | None = None) -> TrackedText:
        return self[len(self.text) - len(self.text.lstrip(chars)) :]

    def rstrip(self, chars: str | None = None) -> TrackedText:
        return self[: len(self.text.rstrip(chars))]

    def replace(self, old: str, new: str) -> TrackedText:
        """`str.replace`; the i-th new character comes from the i-th old one, or the last."""
        if not old:
            raise ValueError("TrackedText.replace needs a non-empty pattern")
        parts: list[TrackedText] = []
        position = 0
        while (found := self.text.find(old, position)) >= 0:
            parts.append(self[position:found])
            old_origins = self.origins[found : found + len(old)]
            parts.append(
                TrackedText(new, tuple(old_origins[min(i, len(old) - 1)] for i in range(len(new))))
            )
            position = found + len(old)
        parts.append(self[position:])
        return TrackedText.join(parts)

    def translate(self, table: Mapping[int, str | int | None]) -> TrackedText:
        """`str.translate`; replacement characters come from the character they replace."""
        if not any(chr(key) in self.text for key in table):
            return self
        parts: list[TrackedText] = []
        position = 0
        for index, character in enumerate(self.text):
            if ord(character) not in table:
                continue
            replacement = table[ord(character)]
            if isinstance(replacement, int):
                replacement = chr(replacement)
            parts.append(self[position:index])
            if replacement is not None:
                parts.append(TrackedText.inserted(replacement, self.origins[index]))
            position = index + 1
        if not parts:
            return self
        parts.append(self[position:])
        return TrackedText.join(parts)

    def collapse_whitespace(self) -> TrackedText:
        """`" ".join(text.split())`: each separator comes from the gap's first character."""
        if self.text == " ".join(self.text.split()):
            return self
        parts: list[TrackedText] = []
        position = gap_start = 0
        while position < len(self.text):
            if self.text[position].isspace():
                position += 1
                continue
            end = position
            while end < len(self.text) and not self.text[end].isspace():
                end += 1
            if parts:
                parts.append(TrackedText.inserted(" ", self.origins[gap_start]))
            parts.append(self[position:end])
            gap_start = end
            position = end
        return TrackedText.join(parts)

    def sub_with_group(self, pattern: re.Pattern[str], group: int) -> TrackedText:
        """`pattern.sub(rf"\\{group}", text)`: each match is replaced by one of its groups."""
        parts = []
        position = 0
        for match in pattern.finditer(self.text):
            parts.append(self[position : match.start()])
            parts.append(self[match.start(group) : match.end(group)])
            position = match.end()
        parts.append(self[position:])
        return TrackedText.join(parts)

    def upper_at(self, index: int) -> TrackedText:
        """Uppercase one character, which may become several ("ß" -> "SS")."""
        upper = TrackedText.inserted(self.text[index].upper(), self.origins[index])
        return self[:index] + upper + self[index + 1 :]

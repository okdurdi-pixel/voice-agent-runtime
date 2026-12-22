"""ASR partial/final transcript merging and TTS sentence chunking.

Streaming ASR emits unstable partials that rewrite their own tail,
then finals that commit. The merger keeps committed text immutable,
replaces only the volatile tail, and de-duplicates the overlap when a
final repeats words already committed (a common provider behaviour).

On the output side, waiting for a full LLM reply before starting TTS
is the single biggest time-to-first-audio killer. The chunker emits
the first speakable clause aggressively, then settles into sentences,
without splitting decimals, abbreviations, or ellipses.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_ABBREV = {"mr", "mrs", "ms", "dr", "st", "vs", "etc", "e.g", "i.e", "approx"}


@dataclass
class TranscriptMerger:
    committed: list[str] = field(default_factory=list)
    partial: str = ""
    revisions: int = 0
    finals: int = 0

    @property
    def text(self) -> str:
        parts = [*self.committed, self.partial] if self.partial else self.committed
        return " ".join(p for p in parts if p).strip()

    def apply_partial(self, text: str) -> str:
        text = text.strip()
        if text != self.partial:
            self.revisions += 1
        self.partial = text
        return self.text

    def apply_final(self, text: str) -> str:
        text = text.strip()
        self.partial = ""
        if not text:
            return self.text
        self.finals += 1
        committed_words = " ".join(self.committed).split()
        words = text.split()
        # Drop the longest prefix of the final that repeats the tail
        # of what is already committed.
        overlap = 0
        for k in range(min(len(committed_words), len(words)), 0, -1):
            if [w.lower().strip(".,!?") for w in committed_words[-k:]] == \
               [w.lower().strip(".,!?") for w in words[:k]]:
                overlap = k
                break
        remainder = " ".join(words[overlap:])
        if remainder:
            self.committed.append(remainder)
        return self.text

    def reset(self) -> None:
        self.committed, self.partial = [], ""


@dataclass
class SentenceChunker:
    """Incremental LLM-token -> TTS-chunk splitter.

    First chunk: emit at the first clause boundary once `first_min`
    chars exist (low time-to-first-audio). Later chunks: full
    sentences, capped at `max_chars` split on clause punctuation.
    """
    first_min_chars: int = 24
    min_chars: int = 40
    max_chars: int = 220
    _buffer: str = ""
    _emitted: int = 0

    def feed(self, token: str) -> list[str]:
        self._buffer += token
        out: list[str] = []
        while True:
            chunk = self._try_emit()
            if chunk is None:
                break
            out.append(chunk)
        return out

    def flush(self) -> list[str]:
        rest, self._buffer = self._buffer.strip(), ""
        return [rest] if rest else []

    def _try_emit(self) -> str | None:
        buf = self._buffer
        threshold = self.first_min_chars if self._emitted == 0 else self.min_chars
        for m in re.finditer(r"[.!?]+[\"')\]]?\s|[,;:]\s|\s[—-]\s", buf):
            end = m.end()
            punct = m.group(0)
            is_sentence = punct.strip()[0] in ".!?"
            if is_sentence and self._is_abbrev_or_decimal(buf, m.start()):
                continue
            if not is_sentence and self._emitted > 0 and end < self.max_chars:
                continue  # later chunks wait for sentences unless too long
            if end - 1 >= threshold or (is_sentence and end >= 12 and self._emitted == 0):
                chunk, self._buffer = buf[:end].strip(), buf[end:]
                if chunk:
                    self._emitted += 1
                    return chunk
            if is_sentence and end >= threshold:
                break
        if len(buf) >= self.max_chars:
            cut = buf.rfind(" ", 0, self.max_chars)
            cut = cut if cut > 0 else self.max_chars
            chunk, self._buffer = buf[:cut].strip(), buf[cut:].lstrip()
            self._emitted += 1
            return chunk or None
        return None

    @staticmethod
    def _is_abbrev_or_decimal(buf: str, dot_idx: int) -> bool:
        before = buf[:dot_idx]
        word = re.search(r"([A-Za-z.]+)$", before)
        if word and word.group(1).lower().rstrip(".") in _ABBREV:
            return True
        # Decimal like 3.14 -- dot between digits (no space follows in
        # practice, but guard anyway) or single-letter initial "J."
        if word and len(word.group(1)) == 1 and word.group(1).isupper():
            return True
        return False


def chunk_text(text: str, **kw) -> list[str]:
    c = SentenceChunker(**kw)
    return c.feed(text) + c.flush()

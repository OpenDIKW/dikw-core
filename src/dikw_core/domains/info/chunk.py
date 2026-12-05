"""Heading-aware markdown chunker.

Strategy (inspired by ``qmd/src/store.ts:257-310`` and
``mineru-doc-explorer/src/store.ts``):

* Split the body into paragraphs separated by blank lines.
* Greedily pack paragraphs into chunks of up to ``max_tokens`` tokens.
* Force a chunk boundary immediately before any heading if the current chunk
  already has substantive content — this keeps headings at chunk starts,
  which matches retrieval intuition.
* Carry the tail of the previous chunk into the next as a paragraph-level
  overlap (~``overlap_ratio`` of ``max_tokens``). Overlap is by paragraph,
  with exact character offsets. Oversized paragraphs split into smaller spans.

Token counting goes through ``info/tokenize.count_tokens`` so CJK
paragraphs (which contain no whitespace) get jieba-segmented before the
budget comparison. ASCII bodies fall through to ``len(text.split())``.
``cjk_tokenizer`` plumbs through ``RetrievalConfig.cjk_tokenizer`` so
wikis configured with ``"none"`` keep whitespace-only token counting.
"""

from __future__ import annotations

import re
from bisect import bisect_left
from collections.abc import Iterator, Sequence
from typing import NamedTuple

from pydantic import BaseModel

from .tokenize import CJK_CHAR_CLASS, CjkTokenizer, count_tokens

_HEADING = re.compile(r"^\s{0,3}#{1,6}\s")
_PARA_SEP = re.compile(r"\n\s*\n")

# Bump whenever ``chunk_markdown`` changes emitted chunk boundaries so eval
# snapshot caches (``eval/runner._corpus_cache_key``) rebuild instead of
# silently reusing pre-fix indexes.
CHUNKER_VERSION = 3

# A whitespace-free string counts as one token. Bound its retrieval payload too.
MAX_CHUNK_CHARS = 16 * 1024
# count_tokens treats CJK runs separately from adjacent ASCII.
_WORD_BOUNDARY = re.compile(
    rf"(?<=\s)(?=\S)|(?<=[{CJK_CHAR_CLASS}])(?=[^{CJK_CHAR_CLASS}\s])"
    rf"|(?<=[^{CJK_CHAR_CLASS}\s])(?=[{CJK_CHAR_CLASS}])"
)


class MarkdownChunk(BaseModel):
    """A paragraph-aligned slice of a document body."""

    seq: int
    start: int  # inclusive char offset
    end: int    # exclusive char offset
    text: str


class _Para(NamedTuple):
    start: int
    end: int
    tokens: int


def _split_point(text: str, start: int, end: int) -> int:
    if end - start > MAX_CHUNK_CHARS:
        # Fill the character window. A word ending exactly at its edge fits.
        target = start + MAX_CHUNK_CHARS
        if text[target - 1].isspace() or text[target].isspace():
            return target
    else:
        # Only the token budget overflowed. Bisect, keeping whole words
        # and their intervening Markdown whitespace whenever possible.
        target = (start + end) // 2
        word = _WORD_BOUNDARY.search(text, target, end)
        if word is not None:
            return word.start()

    cut = target
    for word in _WORD_BOUNDARY.finditer(text, start + 1, target):
        cut = word.start()
    return cut


def _bounded_spans(
    text: str, start: int, end: int, *, max_tokens: int, cjk_tokenizer: CjkTokenizer,
    atomic_spans: Sequence[tuple[int, int]],
) -> Iterator[_Para]:
    """Split oversized paragraphs, preserving source offsets and image references."""
    pending = [(start, end)]
    while pending:
        start, end = pending.pop()
        if end - start <= MAX_CHUNK_CHARS:
            tokens = count_tokens(text[start:end], tokenizer=cjk_tokenizer)
            if tokens <= max_tokens:
                # The paragraph is nonblank. An interior slice can consist
                # entirely of significant Markdown whitespace.
                yield _Para(start, end, tokens)
                continue

        cut = _split_point(text, start, end)
        index = bisect_left(atomic_spans, (cut,)) - 1
        if index >= 0:
            left, right = atomic_spans[index]
            if left < cut < right:
                if left > start:
                    cut = left
                elif right < end:
                    cut = right
                else:
                    raise ValueError(f"atomic span [{left}:{right}] exceeds the chunk budget")
        pending.extend(((cut, end), (start, cut)))


def _paragraph_spans(
    text: str, *, max_tokens: int, cjk_tokenizer: CjkTokenizer,
    atomic_spans: Sequence[tuple[int, int]],
) -> list[_Para]:
    """Return (start, end, tokens) for each paragraph, preserving char offsets."""
    spans: list[_Para] = []
    if not text.strip():
        return spans
    pos = 0
    n = len(text)
    while pos < n:
        while pos < n and text[pos] in "\r\n":
            pos += 1
        if pos >= n:
            break
        start = pos
        m = _PARA_SEP.search(text, pos)
        if m is None:
            end = n
            pos = n
        else:
            end = m.start()
            pos = m.end()
        # strip trailing whitespace within the paragraph span so tokens is accurate,
        # but keep char offsets pointing into the original body
        para_text = text[start:end]
        stripped_end = end - (len(para_text) - len(para_text.rstrip()))
        if stripped_end <= start:
            continue
        spans.extend(_bounded_spans(
            text, start, stripped_end, max_tokens=max_tokens,
            cjk_tokenizer=cjk_tokenizer, atomic_spans=atomic_spans,
        ))
    return spans


def chunk_markdown(
    body: str,
    *,
    max_tokens: int = 900,
    overlap_ratio: float = 0.15,
    atomic_spans: Sequence[tuple[int, int]] = (),
    cjk_tokenizer: CjkTokenizer = "jieba",
) -> list[MarkdownChunk]:
    """Chunk ``body`` within both the token and character budgets.

    ``atomic_spans`` declares ``(start, end)`` character ranges that must NOT be
    split across chunk boundaries — typically the spans of image references
    (``![…](…)`` / ``![[…]]``) returned by ``extract_image_refs``. Each span must lie fully within
    at least one chunk; an unsatisfiable span raises ``ValueError``.
    """
    if not body:
        return []
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    if not 0.0 <= overlap_ratio < 1.0:
        raise ValueError("overlap_ratio must be in [0, 1)")

    # Markdown image titles can themselves contain Obsidian image references.
    # Index the union so looking up a cut also protects the enclosing reference.
    protected: list[tuple[int, int]] = []
    for start, end in sorted(atomic_spans):
        if protected and start < protected[-1][1]:
            protected[-1] = (protected[-1][0], max(end, protected[-1][1]))
        else:
            protected.append((start, end))

    paras = _paragraph_spans(
        body, max_tokens=max_tokens, cjk_tokenizer=cjk_tokenizer,
        atomic_spans=protected,
    )
    if not paras:
        return []

    max_overlap = int(max_tokens * overlap_ratio)
    chunks: list[MarkdownChunk] = []
    current: list[_Para] = []
    current_tokens = 0

    def _fits(p: _Para) -> bool:
        # Adjacent spans are fragments of a split paragraph. Keep their boundary:
        # retokenizing joined CJK fragments can change the token count.
        return (
            current_tokens + p.tokens <= max_tokens
            and p.end - current[0].start <= MAX_CHUNK_CHARS
            and current[-1].end != p.start
        )

    def _is_heading(p: _Para) -> bool:
        return bool(_HEADING.match(body[p.start : p.end]))

    def _flush_and_overlap() -> list[_Para]:
        """Emit current chunk and return the tail paragraphs to carry forward.

        Always carries the final paragraph (unless it's oversize on its own —
        that would risk an infinite re-emission loop). Then adds earlier
        paragraphs while staying under the overlap budget.
        """
        if not current:
            return []
        start = current[0].start
        end = current[-1].end
        chunks.append(
            MarkdownChunk(
                seq=len(chunks),
                start=start,
                end=end,
                text=body[start:end],
            )
        )
        overlap: list[_Para] = []
        total = 0
        last = current[-1]
        if last.tokens < max_tokens:
            overlap.append(last)
            total = last.tokens
        for p in reversed(current[:-1]):
            if total + p.tokens > max_overlap:
                break
            overlap.insert(0, p)
            total += p.tokens
        return overlap

    for p in paras:
        heading = _is_heading(p)
        flushed_for_heading = False

        # 1) Start a new chunk before a heading when the current chunk has real content.
        if heading and current_tokens > max_overlap and current:
            carry = _flush_and_overlap()
            current = list(carry)
            current_tokens = sum(c.tokens for c in current)
            flushed_for_heading = True

        # 2) Close the current chunk if adding this paragraph would blow the budget.
        if current and not _fits(p):
            if flushed_for_heading:
                # ``current`` holds only tail overlap carried from the chunk just
                # emitted at step 1; flushing again would re-emit an already-
                # covered sub-span. Drop the carry so the heading starts cleanly.
                current = []
                current_tokens = 0
            else:
                carry = _flush_and_overlap()
                current = list(carry)
                current_tokens = sum(c.tokens for c in current)
                # Drop overlap if the next span needs the space.
                if current and not _fits(p):
                    current = []
                    current_tokens = 0

        current.append(p)
        current_tokens += p.tokens

    if current:
        start = current[0].start
        end = current[-1].end
        chunks.append(
            MarkdownChunk(
                seq=len(chunks), start=start, end=end, text=body[start:end]
            )
        )

    _verify_atomic_spans(chunks, atomic_spans, body)
    return chunks


def _verify_atomic_spans(
    chunks: list[MarkdownChunk],
    atomic_spans: Sequence[tuple[int, int]],
    body: str,
) -> None:
    """Hard-fail if any atomic span crosses a chunk boundary.

    This is a post-condition check, not a corrective pass — the
    paragraph-aligned chunker should never produce a violation for normal
    single-line image refs, so a violation indicates either a pathological
    input (e.g. a multi-line image reference) or a future chunker variant
    that broke the invariant. Either way, silent corruption is worse than
    a loud abort.
    """
    if not atomic_spans:
        return
    for s_start, s_end in atomic_spans:
        # Chunk starts and ends are monotonic, including under overlap.
        index = bisect_left(chunks, s_end, key=lambda chunk: chunk.end)
        if index == len(chunks) or chunks[index].start > s_start:
            preview = body[s_start:min(s_end, s_start + 80)]
            raise ValueError(
                f"atomic span [{s_start}:{s_end}] = {preview!r} would be "
                "split across chunk boundaries"
            )

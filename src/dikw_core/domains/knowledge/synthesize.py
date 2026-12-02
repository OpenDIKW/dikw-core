"""Synthesize K-layer knowledge pages from D-layer source documents.

The LLM emits one or more ``<page>`` XML blocks per call; the parser
turns each into a ``KnowledgePage``. XML output (rather than JSON) avoids
escaping pain and is easy to unit-test with a ``FakeLLM``. Long sources
fan out into multiple LLM calls upstream (see ``grouping.py``);
``dedup_pages_by_slug`` then merges duplicates so the same entity
surfaced from multiple calls collapses into one page.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

import yaml

from ... import prompts
from ...providers.base import LLMProvider
from ...yaml_safe import safe_load_yaml
from .page import KnowledgePage, build_page, default_page_path, now_iso

# Only attributed openers are page boundaries. Bare tags and inline-code
# examples occur in the model's commentary and must not count as lost pages.
_PAGE_OPEN_TAG = re.compile(r"<page\s+(\w+\s*=[^>]+?)>", flags=re.IGNORECASE)
_PAGE_CLOSE_TAG = re.compile(r"</page>", flags=re.IGNORECASE)
# Track page context with short prefixes: an unfinished example must not
# consume a later real closing tag while looking for its own closing bracket.
_PAGE_CONTEXT_TAG = re.compile(r"<page\s+\w+\s*=|</page>", flags=re.IGNORECASE)
_INLINE_CODE = re.compile(r"(?<!`)(`+)(?!`)[^\n]*?(?<!`)\1(?!`)")
_CODE_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})([^\r\n]*)$")
# finish_reason values that mean the model was cut off mid-generation rather
# than stopping on its own. ``openai_compat`` / ``openai_codex`` normalize to
# ``"length"``; ``anthropic_compat`` passes Anthropic's raw ``stop_reason``
# through, which is ``"max_tokens"``. Both mean the tail was dropped — so a
# clean-but-truncated response (the model obeyed "never open a <page> block
# you cannot finish" and ended without an unclosed tag) is still recoverable
# next run with a bigger budget. MiniMax-M3, the synth workhorse, runs on
# ``anthropic_compat``, so a ``== "length"`` check alone would miss it.
_TRUNCATION_FINISH_REASONS = frozenset({"length", "max_tokens"})
_CLEAN_FINISH_REASONS = frozenset({"stop", "end_turn", "stop_sequence"})
_ATTR = re.compile(r'(\w+)\s*=\s*"([^"]*)"')
_FRONTMATTER = re.compile(r"^---\s*\n(.*?)\n---\s*\n(.*)$", flags=re.DOTALL)
_ATX_TITLE = re.compile(r"^\s{0,3}#\s+(.+?)\s*#*\s*$", flags=re.MULTILINE)


SlugDedupStrategy = Literal["merge_body", "keep_first"]


class SynthesisError(RuntimeError):
    """The LLM response didn't contain a usable ``<page>`` block."""


class SynthesisPartialError(SynthesisError):
    """Some ``<page>`` blocks parsed, others failed.

    Carries the ``pages`` that did parse so the caller can persist what
    succeeded; ``errors`` describes what was lost. ``retry=True`` means
    the missing content can be recovered next run (the response was
    truncated by the token budget — either an unclosed attributed tag without
    a clean provider stop signal or a truncation ``finish_reason`` reported by
    the provider) — callers should bump their parse-error counter so the
    source is NOT marked done.
    ``retry=False`` means the failure was deterministic (e.g. malformed
    block) and rerunning would just hit the same warning.
    """

    def __init__(
        self,
        message: str,
        *,
        pages: list[KnowledgePage],
        errors: list[str],
        retry: bool = False,
    ) -> None:
        super().__init__(message)
        self.pages = pages
        self.errors = errors
        self.retry = retry


@dataclass(frozen=True)
class SynthesisOutcome:
    page: KnowledgePage
    source_path: str


DEFAULT_ALLOWED_CATEGORIES: tuple[str, ...] = ("entity", "concept", "note")
DEFAULT_FALLBACK: str = "未分类"


def _parse_one_page_block(
    attrs_str: str,
    inner: str,
    *,
    source_path: str,
    allowed_categories: tuple[str, ...],
    fallback: str,
) -> KnowledgePage:
    attrs = dict(_ATTR.findall(attrs_str))

    # The LLM picks a category from the declared (closed) taxonomy; anything
    # it can't confidently place — including an unrecognised / hallucinated
    # value — lands in the ``fallback`` bucket. Karpathy's rule: a wrong
    # category is a cheap re-file, an invented folder is irreversible drift.
    # NFC-normalize first so the membership test shares the config's comparison
    # space — ``config._validate_category_path`` stores ``allowed_categories``
    # in NFC, so a decomposed (NFD) spelling the LLM might emit would otherwise
    # miss a validly-declared accented / Hangul category and fall to fallback.
    category = unicodedata.normalize("NFC", attrs.get("category", "")).strip()
    if category not in allowed_categories:
        category = fallback

    fm_match = _FRONTMATTER.match(inner)
    if fm_match is None:
        frontmatter_yaml: dict[str, Any] = {}
        body = inner.strip()
    else:
        try:
            parsed_fm = safe_load_yaml(fm_match.group(1)) or {}
        except yaml.YAMLError as e:
            raise SynthesisError(f"invalid YAML front-matter from LLM: {e}") from e
        if not isinstance(parsed_fm, dict):
            raise SynthesisError("front-matter must be a YAML mapping")
        frontmatter_yaml = parsed_fm
        body = fm_match.group(2).lstrip("\n")

    title_match = _ATX_TITLE.search(body)
    if title_match is None:
        raise SynthesisError("no ATX `# Title` found in page body")
    title = title_match.group(1).strip()

    tags = frontmatter_yaml.pop("tags", [])
    if not isinstance(tags, list):
        tags = []

    # Whitelist: ``tags`` is the ONLY front-matter the LLM legitimately
    # produces. ``title`` comes from the body H1, ``category``/``slug`` from the
    # <page> attributes, and ``id``/``sources``/``created``/``updated`` are
    # engine-managed — the prompt tells the model not to emit them. Drop
    # everything else it emitted (``extras={}`` below) regardless: left in
    # ``extras`` it would override the engine fields in ``write_page`` (and
    # ``handler``/``content`` would corrupt the file). Enforcing the whitelist
    # here — the single parse entry shared by synth fan-out AND the lint
    # grounded/split/merge fixers — covers every LLM-sourced page at one point.
    # ``write_page`` keeps its own reserved-key guard as defense in depth for
    # non-LLM callers.

    # The engine owns path construction: ``knowledge/<category>/<slug>.md``.
    # ``category`` is a config-validated closed-set value (or the validated
    # ``fallback``) so it is filesystem-safe by construction; ``slug`` is run
    # through ``slugify`` (inside ``default_page_path``) which strips it to
    # ASCII kebab-case, so no ``..``/backslash traversal can survive. The LLM
    # is told to emit an ASCII slug for non-ASCII titles (``神经网络`` →
    # ``shen-jing-wang-luo``); we slugify whichever of ``slug`` / title it gave.
    slug = attrs.get("slug", "").strip()
    path = default_page_path(category, slug or title)
    return build_page(
        title=title,
        body=body.rstrip() + "\n",
        category=category,
        tags=[str(t) for t in tags],
        sources=[source_path],
        path=path,
        extras={},
    )


def _is_truncation_finish_reason(reason: str | None) -> bool:
    return reason is not None and reason.strip().lower() in _TRUNCATION_FINISH_REASONS


def _mask_page_code(raw: str) -> str:
    # Mask code only for boundary detection. Slice bodies from the original
    # response so real Markdown code examples survive byte-for-byte.
    boundaries = _INLINE_CODE.sub(lambda m: " " * len(m.group()), raw)
    tags = iter(_PAGE_CONTEXT_TAG.finditer(boundaries))
    tag = next(tags, None)
    in_page = False
    fence: str | None = None
    offset = 0
    masked: list[str] = []
    for line in boundaries.splitlines(keepends=True):
        match = _CODE_FENCE.fullmatch(line.rstrip("\r\n"))
        is_code = fence is not None
        if fence is not None:
            if (
                match is not None
                and match.group(1)[0] == fence[0]
                and len(match.group(1)) >= len(fence)
                and not match.group(2).strip()
            ):
                fence = None
        elif in_page and match is not None:
            fence = match.group(1)
            is_code = True
        # Fences outside a page can wrap the whole XML response. Keep those
        # envelopes parseable; only a page body's fenced examples are code.
        masked.append(re.sub(r"[^\r\n]", " ", line) if is_code else line)
        offset += len(line)
        while tag is not None and tag.end() <= offset:
            if not is_code:
                in_page = not tag.group().lower().startswith("</")
            tag = next(tags, None)
    return "".join(masked)


def _extract_page_blocks(
    raw: str, *, recover_unclosed: bool
) -> tuple[list[tuple[str, str]], int]:
    boundaries = _mask_page_code(raw)
    openers = list(_PAGE_OPEN_TAG.finditer(boundaries))
    blocks: list[tuple[str, str]] = []
    unclosed = 0
    for idx, opener in enumerate(openers):
        end = openers[idx + 1].start() if idx + 1 < len(openers) else len(raw)
        close = _PAGE_CLOSE_TAG.search(boundaries, opener.end(), end)
        if close is not None:
            end = close.start()
        elif not recover_unclosed:
            unclosed += 1
            continue
        blocks.append((opener.group(1), raw[opener.end():end].strip()))
    return blocks, unclosed


def parse_synthesis_response(
    raw: str,
    *,
    source_path: str,
    allowed_categories: tuple[str, ...] | None = None,
    fallback: str = DEFAULT_FALLBACK,
    finish_reason: str | None = None,
) -> list[KnowledgePage]:
    """Extract one or more ``KnowledgePage`` objects from the LLM's output.

    Returns an empty list when the response contains no ``<page>`` block —
    that's a legal "this section is not worth a knowledge page" signal under
    Stage A's fan-out prompt. Raises ``SynthesisError`` only when there
    are blocks but every one of them failed to parse;
    ``SynthesisPartialError`` carries the surviving pages plus the error
    list when *some* blocks failed.

    ``allowed_categories`` mirrors ``SchemaConfig.category_paths()`` and gates
    which ``category=`` values the parser accepts; an unrecognised value is
    filed under ``fallback`` (``SchemaConfig.fallback``). ``None`` falls back
    to the default ``(entity, concept, note)`` so direct callers (tests, quick
    scripts) don't have to thread config through.

    ``finish_reason`` is the provider's stop signal (``LLMResponse.finish_reason``).
    When it indicates a budget cutoff (``"length"`` / ``"max_tokens"`` — see
    :data:`_TRUNCATION_FINISH_REASONS`) the response was truncated even if every
    ``<page>`` block is closed: the model obeyed "never open a block you cannot
    finish" and dropped the tail cleanly, leaving no unclosed-tag signal. Treat
    it like unclosed-tag truncation — zero parsed blocks becomes a hard
    ``SynthesisError`` (not the legal zero-page signal), and surviving blocks
    raise ``SynthesisPartialError(retry=True)`` so the source is not marked done.
    On a clean stop signal (``end_turn``, ``stop``, or ``stop_sequence``),
    missing closing tags are format slips: a page ends at the next attributed
    opener or the end of the response. Bare tags and code examples inside
    page bodies are ignored as boundaries. ``None`` keeps unclosed-tag protection
    for callers that don't thread the stop signal through.
    """
    length_truncated = _is_truncation_finish_reason(finish_reason)
    blocks, truncated = _extract_page_blocks(
        raw,
        recover_unclosed=(finish_reason or "").strip().lower() in _CLEAN_FINISH_REASONS,
    )

    if not blocks:
        if truncated > 0 or length_truncated:
            # Zero complete blocks under a truncation signal is a
            # budget-starved cutoff (e.g. a reasoning model spending the
            # whole budget on hidden thinking), NOT the legal "no page worth
            # writing" response — raise so the source is not marked done.
            raise SynthesisError(
                f"LLM response for {source_path} was truncated "
                f"(finish_reason={finish_reason!r}, {truncated} unclosed "
                f"<page> tag(s)) with no complete blocks — likely cut off by "
                f"the token budget"
            )
        return []

    categories = allowed_categories or DEFAULT_ALLOWED_CATEGORIES
    pages: list[KnowledgePage] = []
    errors: list[str] = []
    for attrs, inner in blocks:
        try:
            pages.append(
                _parse_one_page_block(
                    attrs,
                    inner,
                    source_path=source_path,
                    allowed_categories=categories,
                    fallback=fallback,
                )
            )
        except SynthesisError as e:
            errors.append(str(e))

    if truncated > 0:
        # A response with N complete blocks and M unclosed openers means
        # the LLM emitted M+N pages but ran out of tokens mid-write on
        # the last M. Tag retry=True so the caller marks the source as
        # NOT done (the missing content can be recovered next run with a
        # bigger budget).
        errors.append(
            f"detected {truncated} unclosed <page> tag(s) — likely truncated"
        )
    elif length_truncated:
        # All blocks closed but the provider reports a budget cutoff: the
        # model dropped the tail cleanly. No unclosed tag to count, but the
        # missing pages are just as real — flag retry so the source is not
        # marked done.
        errors.append(
            f"finish_reason={finish_reason!r} — response cut off by the "
            f"token budget; tail pages may be missing"
        )

    if errors and not pages:
        raise SynthesisError(
            f"all {len(blocks)} <page> blocks failed for {source_path}: "
            f"{errors[0]}"
        )
    if errors:
        raise SynthesisPartialError(
            f"{len(errors)} issue(s) parsing <page> blocks for {source_path}",
            pages=pages,
            errors=errors,
            retry=truncated > 0 or length_truncated,
        )
    return pages


def dedup_pages_by_slug(
    pages: Sequence[KnowledgePage],
    *,
    strategy: SlugDedupStrategy = "merge_body",
) -> list[KnowledgePage]:
    """Collapse pages that resolve to the same knowledge-page path.

    Stage A fan-out lets the same entity surface in multiple
    ``ChunkGroup`` LLM calls (e.g. "Elon Musk" mentioned across ten
    chapters). Without dedup each group's page would overwrite the
    last on disk, losing earlier contributions.

    * ``merge_body`` (default): keep the first page's metadata, append
      subsequent bodies separated by ``---``, take the union of
      ``tags`` and ``sources``.
    * ``keep_first``: drop subsequent pages with the same path.
    """
    seen: dict[str, KnowledgePage] = {}
    order: list[str] = []

    for p in pages:
        existing = seen.get(p.path)
        if existing is None:
            seen[p.path] = p
            order.append(p.path)
            continue
        if strategy == "keep_first":
            continue
        merged_body = existing.body.rstrip() + "\n\n---\n\n" + p.body.lstrip()
        merged_tags = list(existing.tags) + [t for t in p.tags if t not in existing.tags]
        merged_sources = list(existing.sources) + [
            s for s in p.sources if s not in existing.sources
        ]
        seen[p.path] = replace(
            existing,
            body=merged_body,
            tags=merged_tags,
            sources=merged_sources,
        )

    return [seen[k] for k in order]


def touch(page: KnowledgePage) -> KnowledgePage:
    """Return a copy of ``page`` with ``updated`` bumped to now."""
    return replace(page, updated=now_iso())


# System prompt for the synth fan-out leg; the non-atomic-page lint splitter
# reuses it verbatim, while the orphan-merge / broken-wikilink fixers carry
# their own (`_MERGE_SYSTEM` / `_GROUNDED_SYSTEM`) — guidance added here does
# NOT reach those two. This is the standing-policy spine: it states the page
# invariants (atomicity, faithfulness, reuse, closed taxonomy, honest linking,
# source language) and defers every per-call input AND the operational detail
# those rules lean on — the quantitative length/density norms, the exact output
# format, the category list, the worked examples — to the user-prompt template
# (`synthesize.md`). Each rule has one home so the cached SP and the per-call UP
# do not drift — bar two restated in both tiers on purpose (source language, a
# second-line defence if the UP is truncated; and category-omission-is-a-last-
# resort, reminded at the point of emission), each pinned in both by a guard
# test. anthropic_compat applies prompt caching (`cache_control`) to the system
# prompt — keep it
# byte-stable and free of per-base/per-call content (no `str.format`
# placeholders). Link density is framed as a CEILING here and in the UP
# (honest linking, never "dense"); a system prompt pushing dense linking would
# fight the rules the template states.
# The text lives in ``prompts/synthesize_system.md`` (loaded below) — edit it
# there, not here; the byte-stability / no-placeholder rules above apply to
# that file.
DEFAULT_SYNTH_SYSTEM = prompts.load("synthesize_system")
# Underscore alias for legacy callers; new code should use the public name.
_DEFAULT_SYNTH_SYSTEM = DEFAULT_SYNTH_SYSTEM


async def synthesize_pages_from_text(
    *,
    user_prompt: str,
    source_path: str,
    llm: LLMProvider,
    model: str,
    max_tokens: int,
    temperature: float = 0.3,
    allowed_categories: tuple[str, ...] | None = None,
    fallback: str = DEFAULT_FALLBACK,
    system: str = DEFAULT_SYNTH_SYSTEM,
) -> list[KnowledgePage]:
    """One LLM call + parse — the shared "text to N pages" primitive.

    Used by:

    * the ingestion pipeline (``_synth_pages_from_source`` in
      :mod:`api`) for per-chunk-group fan-out, and
    * lint fixers (``broken_wikilink`` evidence-backed grounded repair,
      ``non_atomic_page`` splitter, ``orphan_page``
      merge_into_existing_page) that need to drive the same
      ``llm.complete → parse_synthesis_response`` pair from a different
      prompt template.

    The caller builds the ``user_prompt`` string so each call site can
    pick its own template (the synth prompt for fan-out, the
    ``lint_fix_*`` prompts for fixers). Returns the parsed pages —
    possibly empty if the model emitted no ``<page>`` blocks. Raises
    :class:`SynthesisError` / :class:`SynthesisPartialError` exactly
    like :func:`parse_synthesis_response`; callers decide whether to
    treat partial output as success.
    """
    response = await llm.complete(
        system=system,
        user=user_prompt,
        model=model,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    return parse_synthesis_response(
        response.text,
        source_path=source_path,
        allowed_categories=allowed_categories,
        fallback=fallback,
        finish_reason=response.finish_reason,
    )

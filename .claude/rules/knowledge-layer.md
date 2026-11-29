---
paths:
  - "src/dikw_core/domains/knowledge/**"
  - "src/dikw_core/domains/wisdom/**"
  - "src/dikw_core/api_synth.py"
  - "src/dikw_core/api_lint.py"
  - "src/dikw_core/api_wisdom.py"
  - "src/dikw_core/prompts/**"
  - "src/dikw_core/config.py"
  - "src/dikw_core/server/synth_op.py"
  - "src/dikw_core/server/lint_op.py"
  - "src/dikw_core/api_graph.py"
  - "src/dikw_core/server/routes_pages.py"
  - "tests/test_{synth,lint,links,knowledge,persist_knowledge,prompt,wisdom}*.py"
  - "docs/design.md"
---

# K layer and W layer: on-disk format, synth, lint

Read these rules before changing synth, lint, link/provenance handling, prompts, or K/W file formats.

- **On-disk Markdown & frontmatter**: `knowledge/` (engine `synth`) and `wisdom/` (user-authored) are plain Markdown + YAML frontmatter + `[[wikilinks]]`. Synth LLM may emit only `tags`; `_RESERVED_FRONTMATTER_KEYS` (`page.py`) cannot be overridden by `extras`, and `write_page`/`write_wisdom_file` must use `post.metadata.update` (never `frontmatter.Post(**meta)`). Exception: `lint` is deliberately unreserved (`orphan_page.mark_as_leaf` writes it). Guards injection, not hand-edits across re-`synth`.
- **Closed taxonomy** (`docs/adr/0003-configurable-knowledge-taxonomy.md`, `docs/adr/0004-drop-generated-index-and-log.md`): only categories in `schema.categories` (`dikw.yml`, `<page category="…" slug="…">`, no `path=`); unplaceable pages land in `schema.fallback` (`uncategorized` lint). Never invent folders or recover path prefixes. No `type:` frontmatter, pluralized folders, `SchemaConfig.page_types`/`log_style` (trips `BaseUpgradeRequired`), or generated `knowledge/index.md`/`log.md` (folder tree + `knowledge_log` table replace them).
- **Links & provenance** (`docs/adr/0001-provenance-as-separate-edge.md`): store `links` (`[[wikilinks]]`) and `provenance` (`sources:`) in separate tables. `persist_knowledge` must atomically replace both (`replace_links_from`, `replace_provenance_from` — never union). Reverse provenance lookup (`dikw client pages provenance` / `?direction=in`) is gated on `Layer.SOURCE`; `missing_provenance` compares `{normalized_key: raw_path}` dicts; read all string-list frontmatter via `frontmatter_str_list`.
- **Wikilink fuzzy resolve**: exact match → deterministic fuzzy normalize; on collision (≥2 paths per normalized key), **refuse to resolve** so `dikw client lint` exposes ambiguity (`SynthReport.unresolved_wikilinks`).
- **Synth awareness**: each LLM call receives same-source batch pages, base K-layer snapshot/top-K, and unresolved earlier-group priority targets to avoid duplicates (emit zero `<page>` blocks; link by title, never slug). See `docs/architecture.md`.
- **Orphan governance**: route deterministically first (`delete_page` → LLM-only `merge_into_existing_page` with `--enable-llm` → `link_from_existing_page` → `mark_as_leaf` via `lint: {skip: [orphan_page]}`). Ambiguous-title orphans (≥2 K-pages share title) skip merge/link straight to leaf; absent embedder degrades to heuristics. See `docs/lint-orphan-governance.md`.
- **Prompts**: keep versioned Markdown under `src/dikw_core/prompts/` (no inline prompts). Load overridable prompts (`synthesize`, `lint_fix_orphan_merge`, `lint_fix_broken_wikilink_grounded`) via `prompts.resolve(name, override_path=…, base_root=…)` (base-contained; checked at load and `dikw client check`) and register contracts in `prompts/_contract.py`.

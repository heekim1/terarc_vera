"""Mixin extracted from UnifiedDataAgent (keep `from agent import UnifiedDataAgent`)."""
from __future__ import annotations

import ast
import json
import os
import re
import threading
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple
from urllib.parse import quote

from langchain.agents import create_agent
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI
from langchain_core.tools import Tool
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import create_sql_agent, SQLDatabaseToolkit
from langchain_chroma import Chroma
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.callbacks import BaseCallbackHandler
from sqlalchemy import text
from types import SimpleNamespace

from model_registry import ModelStack, normalize_embedding_profile
from usage.token_usage import TokenUsageTracker

class AgentSourcesMixin:
    @staticmethod
    def _dedupe_source_lines(answer: str) -> str:
        """
        Remove inline `Source: ...` lines when a canonical Sources block is present.
        This avoids duplicated citations in combined answers.
        """
        import re
        if not answer:
            return answer
        has_sources_block = re.search(r"📚\s*\**\s*sources?\s*:", answer, flags=re.IGNORECASE) is not None
        if not has_sources_block:
            return answer
        cleaned = re.sub(
            r"(?im)^\s*[-*]?\s*\**\s*source\s*:\s*\**.*(?:\n|$)",
            "",
            answer,
        )
        # Collapse extra blank lines introduced by removals.
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
        return cleaned

    @staticmethod
    def _strip_llm_authored_sources_block(answer: str) -> str:
        """
        Remove model-written 📚 Sources sections before injecting the canonical appendix.

        Loops until no non-canonical Sources blocks remain so duplicate headers
        (e.g. ``📚 **Sources:**`` from the LLM plus the system appendix) are collapsed.
        """
        return UnifiedDataAgent._strip_all_sources_blocks(answer, keep_canonical=False)

    @staticmethod
    def _split_glued_pdf_citation_tails(answer: str) -> str:
        """Separate prose from citations when the model outputs '...word.- file.pdf' without a newline."""
        import re

        if not answer:
            return answer
        fixed = re.sub(
            r"\.-\s*([^\s\n/A\\]+\.(?:pdf|docx?|png|jpe?g|webp))\b",
            r".\n\n\1",
            answer,
            flags=re.IGNORECASE,
        )
        # Standalone filename on its own line after split (linkify pass will turn into download link).
        fixed = re.sub(
            r"(?m)^(\s*)([^\s/\\]+\.(?:pdf|docx?|png|jpe?g|webp))\s*$",
            r"\1**\2**",
            fixed,
            flags=re.IGNORECASE,
        )
        return fixed

    @staticmethod
    def _has_canonical_sources_appendix(answer: str) -> bool:
        """True when answer already has a Sources block with /source-file download links."""
        if not answer or "📚" not in answer:
            return False
        return re.search(
            r"(?im)📚\s*(?:\*\*)?\s*sources?\s*(?:\*\*)?\s*:?"
            r"[\s\S]*?\/source-file\?",
            answer,
        ) is not None

    @staticmethod
    def _sources_block_header_line_pattern() -> str:
        """Match 📚 Sources headers (`**Sources:**`, `**Sources:`, plain `Sources:`)."""
        return r"📚\s*(?:\*\*)?\s*sources?\s*(?:\*\*)?\s*:+\s*(?:\*\*)?\s*"

    @staticmethod
    def _sources_block_header_anchor_pattern() -> str:
        """Header at start of string or after a newline (not only blank-line breaks)."""
        return (
            r"(?im)(^|\n)([ \t]*"
            + UnifiedDataAgent._sources_block_header_line_pattern()
            + r")(?:\n|$)"
        )

    @staticmethod
    def _strip_one_sources_block(answer: str) -> str:
        """Remove a single 📚 Sources section (first match)."""
        import re

        if not answer or "📚" not in answer:
            return answer
        hdr_re = re.compile(UnifiedDataAgent._sources_block_header_anchor_pattern())
        m = hdr_re.search(answer)
        if not m:
            return answer
        prefix = answer[: m.start(2)]
        after_header = answer[m.end(2) :]
        lines = after_header.splitlines(keepends=True)
        consumed = 0
        for line in lines:
            stripped = line.strip()
            if stripped == "":
                consumed += len(line)
                continue
            if stripped.startswith("🖼️"):
                break
            if re.match(r"^[-*•]\s", stripped) or re.match(r"^\d+[.)]\s", stripped):
                consumed += len(line)
                continue
            if re.match(r"^📚", stripped):
                break
            break
        suffix = after_header[consumed:].lstrip("\n")
        merged = prefix.rstrip()
        if merged and suffix.strip():
            merged = f"{merged}\n\n{suffix}"
        elif suffix.strip():
            merged = suffix
        merged = re.sub(r"\n{3,}", "\n\n", merged).strip()
        return merged

    @staticmethod
    def _strip_all_sources_blocks(answer: str, *, keep_canonical: bool = False) -> str:
        """Remove every 📚 Sources block; optionally keep a canonical /source-file appendix."""
        if not answer or "📚" not in answer:
            return answer
        if keep_canonical and UnifiedDataAgent._has_canonical_sources_appendix(answer):
            return answer
        cleaned = answer
        for _ in range(12):
            nxt = UnifiedDataAgent._strip_one_sources_block(cleaned)
            if nxt == cleaned:
                break
            cleaned = nxt
        cleaned = UnifiedDataAgent._strip_trailing_sources_fragments(cleaned)
        return cleaned

    @staticmethod
    def _ensure_single_sources_appendix(answer: str) -> str:
        """Collapse duplicate 📚 Sources sections — prefer the block with download links."""
        import re

        if not answer or answer.count("📚") <= 1:
            return answer
        hdr = re.compile(
            r"(?im)(?:^|\n)\s*"
            + UnifiedDataAgent._sources_block_header_line_pattern()
            + r"\s*\n",
        )
        matches = list(hdr.finditer(answer))
        if len(matches) <= 1:
            return answer
        blocks: List[Tuple[int, int, str]] = []
        for i, m in enumerate(matches):
            start = m.start()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(answer)
            blocks.append((start, end, answer[start:end]))
        canonical = [b for b in blocks if "/source-file?" in b[2]]
        keep = canonical[-1] if canonical else blocks[-1]
        out = answer[: blocks[0][0]].rstrip()
        if out:
            out = f"{out}\n\n{keep[2].strip()}"
        else:
            out = keep[2].strip()
        tail = answer[blocks[-1][1] :].strip()
        if tail and not tail.startswith("🖼️"):
            out = f"{out}\n\n{tail}".strip() if tail else out
        return re.sub(r"\n{3,}", "\n\n", out).strip()

    @staticmethod
    def _polish_agent_answer(answer: str) -> str:
        """Normalize glued citations and broken Sources markdown before returning to the UI."""
        if not answer:
            return answer
        answer = UnifiedDataAgent._split_glued_pdf_citation_tails(answer)
        answer = UnifiedDataAgent._fix_broken_sources_headers(answer)
        if UnifiedDataAgent._has_canonical_sources_appendix(answer):
            return answer
        answer = UnifiedDataAgent._strip_unrelated_sources_block(answer)
        return answer

    @staticmethod
    def _linkify_llm_sources_block(answer: str) -> str:
        """
        Convert model-written Sources bullets (plain filenames) into markdown download links.
        Used when the canonical appendix is not appended.
        """
        import re

        if not answer or "📚" not in answer:
            return answer

        src_hdr = re.compile(
            r"^\s*"
            + UnifiedDataAgent._sources_block_header_line_pattern()
            + r"$",
            re.IGNORECASE,
        )
        num_line = re.compile(
            r"^(\s*)(\d+)[.)]\s+(.+)$",
            re.IGNORECASE,
        )
        file_page = re.compile(
            r"^(.+?\.(?:pdf|docx?|png|jpe?g|webp))(?:\s*\(Page\s+(\d+)\))?\s*$",
            re.IGNORECASE,
        )
        path_label_page = re.compile(
            r"^(/[^\s:]+\.(?:pdf|docx?|png|jpe?g|webp))\s*:\s*(.+?)(?:\s*\(Page\s+(\d+)\))?\s*$",
            re.IGNORECASE,
        )
        label_page = re.compile(
            r"^(.+?)(?:\s*\(Page\s+(\d+)\))?\s*$",
            re.IGNORECASE,
        )

        lines = answer.splitlines()
        out: List[str] = []
        in_sources = False
        for line in lines:
            if src_hdr.match(line):
                in_sources = True
                out.append("📚 **Sources:**")
                continue
            if in_sources:
                stripped = line.strip()
                if stripped == "":
                    out.append(line)
                    continue
                if stripped.startswith("🖼️"):
                    in_sources = False
                    out.append(line)
                    continue
                m = num_line.match(line)
                if m:
                    rest = m.group(3).strip().strip("`*")
                    if "/source-file?" in rest or "](/source-file" in rest:
                        out.append(line)
                        continue
                    plp = path_label_page.match(rest)
                    if plp:
                        fn = os.path.basename(plp.group(1).strip())
                        label = plp.group(2).strip()
                        page_arg = None
                        if plp.group(3):
                            try:
                                page_arg = int(plp.group(3)) - 1
                            except ValueError:
                                page_arg = None
                        from corpus.resources_layout import venue_label_from_layout

                        ven = venue_label_from_layout(source_path=plp.group(1).strip())
                        link = UnifiedDataAgent._source_file_download_link(
                            fn,
                            page_arg,
                            display_label=label,
                            venue=ven,
                        )
                        out.append(f"  {m.group(2)}. {link}")
                        continue
                    fp = file_page.match(rest)
                    if fp:
                        fn = fp.group(1).strip()
                        page_arg: Optional[int] = None
                        if fp.group(2):
                            try:
                                page_arg = int(fp.group(2)) - 1
                            except ValueError:
                                page_arg = None
                        link = UnifiedDataAgent._source_file_download_link(fn, page_arg)
                        out.append(f"  {m.group(2)}. {link}")
                        continue
                    lp = label_page.match(rest)
                    if lp and lp.group(1).strip():
                        label = lp.group(1).strip()
                        page_arg = None
                        if lp.group(2):
                            try:
                                page_arg = int(lp.group(2)) - 1
                            except ValueError:
                                page_arg = None
                        link = UnifiedDataAgent._source_file_download_link(
                            label,
                            page_arg,
                            display_label=label,
                        )
                        out.append(f"  {m.group(2)}. {link}")
                        continue
                in_sources = False
            out.append(line)
        return "\n".join(out)

    @staticmethod
    def _fix_broken_sources_headers(answer: str) -> str:
        """Normalize 📚 **Sources: → 📚 **Sources:** (LLM often drops closing **)."""
        import re

        if not answer or "📚" not in answer:
            return answer
        out = re.sub(
            r"(?mi)^(\s*📚\s+\*\*\s*sources)\s*:\s*$",
            r"\1:**",
            answer,
        )
        out = re.sub(
            r"(?mi)^(\s*📚\s+sources)\s*:\s*$",
            r"\1:**",
            answer,
        )
        out = re.sub(
            r"(?mi)^(\s*📚\s+\*\*\s*sources)\s*:\s+(?=[\d•])",
            r"\1:** ",
            out,
        )
        return out

    @staticmethod
    def _answer_body_before_sources(answer: str) -> str:
        """Prose before the 📚 Sources section (used to validate citations)."""
        import re

        if not answer:
            return ""
        m = re.search(r"(?im)(?:^|\n)\s*📚\s*(?:\*\*)?\s*sources?\s*(?:\*\*)?\s*:?", answer)
        if m:
            return answer[: m.start()].strip()
        return answer.strip()

    @staticmethod
    def _filename_from_source_line(line: str) -> Optional[str]:
        """Extract basename or document_id from a Sources bullet line."""
        import re
        from urllib.parse import unquote

        stripped = (line or "").strip()
        m = re.search(r"/source-file\?name=([^)\s]+)", stripped, flags=re.IGNORECASE)
        if m:
            return unquote(m.group(1))
        m = re.search(r"/source-file\?document_id=([^)\s]+)", stripped, flags=re.IGNORECASE)
        if m:
            return unquote(m.group(1))
        m = re.search(
            r"([^\s/\\]+\.(?:pdf|docx?|png|jpe?g|webp))",
            stripped,
            flags=re.IGNORECASE,
        )
        return m.group(1) if m else None

    @staticmethod
    def _source_mentioned_in_prose(source_key: str, prose: str) -> bool:
        """True when filename, document_id, or a long basename stem appears in answer prose."""
        import re

        if not source_key or not prose:
            return False
        norm_prose = re.sub(r"[^a-z0-9]+", "", prose.lower())
        norm_key = re.sub(r"[^a-z0-9]+", "", source_key.lower())
        if norm_key and norm_key in norm_prose:
            return True
        stem = os.path.splitext(os.path.basename(source_key))[0]
        norm_stem = re.sub(r"[^a-z0-9]+", "", stem.lower())
        if len(norm_stem) >= 10 and norm_stem in norm_prose:
            return True
        return False

    @staticmethod
    def _doc_referenced_in_answer(doc: Any, answer: str) -> bool:
        """True when the answer prose cites this document by title, filename, or page citation."""
        prose = UnifiedDataAgent._answer_body_before_sources(answer)
        if not prose or not doc:
            return False
        meta = getattr(doc, "metadata", {}) or {}
        filename, doc_id = UnifiedDataAgent._corpus_source_filename_and_id(meta)
        venue, title = UnifiedDataAgent._resolve_source_display(meta)

        if filename and UnifiedDataAgent._source_mentioned_in_prose(filename, prose):
            return True
        if doc_id and UnifiedDataAgent._source_mentioned_in_prose(doc_id, prose):
            return True

        tit = (title or "").strip()
        if len(tit) >= 8 and tit.lower() in prose.lower():
            return True
        tit_n = UnifiedDataAgent._norm_cite_key(tit)
        prose_n = UnifiedDataAgent._norm_cite_key(prose)
        if tit_n and len(tit_n) >= 10 and tit_n in prose_n:
            return True

        for cite in UnifiedDataAgent._extract_answer_page_citations(answer):
            if UnifiedDataAgent._citation_label_matches_source(
                str(cite.get("label") or ""),
                title=tit,
                filename=filename or "",
                venue=str(venue or ""),
            ):
                return True
        return False

    @staticmethod
    def _filter_docs_referenced_in_answer(
        docs: list,
        answer: str,
        *,
        comparative: bool = False,
    ) -> list:
        """Drop Sources candidates that the answer never mentions (non-comparative only)."""
        if comparative or not docs:
            return docs
        if not (answer or "").strip():
            return docs
        mentioned = [d for d in docs if UnifiedDataAgent._doc_referenced_in_answer(d, answer)]
        return mentioned

    @staticmethod
    def _strip_unrelated_sources_block(answer: str) -> str:
        """
        Remove 📚 Sources entries (or the whole block) when cited files are not referenced
        in the answer body — prevents unrelated vector-retrieval PDFs from appearing.
        """
        import re

        if not answer or "📚" not in answer:
            return answer
        if UnifiedDataAgent._has_canonical_sources_appendix(answer):
            return answer
        body = UnifiedDataAgent._answer_body_before_sources(answer)
        hdr = re.search(
            r"(?im)(^|\n)\s*"
            + UnifiedDataAgent._sources_block_header_line_pattern()
            + r"\n",
            answer,
        )
        if not hdr:
            return UnifiedDataAgent._strip_trailing_sources_fragments(answer)
        prefix = answer[: hdr.start(2)]
        rest = answer[hdr.end(2) :]
        kept: List[str] = []
        tail_start = 0
        pos = 0
        for line in rest.splitlines(keepends=True):
            stripped = line.strip()
            if stripped.startswith("🖼️"):
                tail_start = pos
                break
            if re.match(r"^[-*•]\s", stripped) or re.match(r"^\d+[.)]\s", stripped):
                # Keep system-appended canonical download links intact.
                if "/source-file?" in stripped:
                    kept.append(line)
                    pos += len(line)
                    continue
                fn = UnifiedDataAgent._filename_from_source_line(stripped)
                if fn and UnifiedDataAgent._source_mentioned_in_prose(fn, body):
                    kept.append(line)
                pos += len(line)
                continue
            tail_start = pos
            break
        tail = rest[tail_start:] if tail_start else ""
        if not kept:
            merged = prefix.rstrip()
            if tail.strip():
                merged = f"{merged}\n\n{tail.lstrip()}" if merged else tail.lstrip()
            return re.sub(r"\n{3,}", "\n\n", merged).strip()
        block = "".join(kept)
        merged = f"{prefix.rstrip()}\n\n📚 **Sources:**\n{block.rstrip()}"
        if tail.strip():
            merged = f"{merged}\n\n{tail.lstrip()}"
        return re.sub(r"\n{3,}", "\n\n", merged).strip()

    @staticmethod
    def _strip_trailing_sources_fragments(answer: str) -> str:
        """Remove any remaining 📚 Sources block (LLM bullets, broken markdown) before canonical appendix."""
        import re

        if not answer or "📚" not in answer:
            return answer
        if UnifiedDataAgent._has_canonical_sources_appendix(answer):
            return answer
        # Drop trailing section from last 📚 Sources header through citation-only lines.
        pattern = re.compile(
            r"(?im)(?:\n\n|\n|^)\s*"
            + UnifiedDataAgent._sources_block_header_line_pattern()
            + r"(?:[^\n]*\n)?"
            r"(?:\s*(?:[-*•]|\d+[.)])\s+[^\n]+\n)*",
            re.IGNORECASE,
        )
        cleaned = pattern.sub("", answer)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
        return cleaned

    @staticmethod
    def _strip_publication_figures_block(answer: str) -> str:
        """Remove trailing Publication Figures / Image URLs blocks from answers."""
        import re

        if not answer or "🖼️" not in answer:
            return answer
        cleaned = re.sub(
            r"(?im)\n*\s*🖼️\s*\**\s*(?:publication\s+figures|image\s+urls?)\s*\**\s*:.*\Z",
            "",
            answer,
        )
        return re.sub(r"\n{3,}", "\n\n", cleaned).strip()

    @staticmethod
    def _strip_orphan_image_artifacts(answer: str) -> str:
        """
        Remove raw image-path/caption artifacts from narrative body.
        """
        import re
        if not answer:
            return answer

        body = UnifiedDataAgent._strip_publication_figures_block(answer)

        path_re = re.compile(
            r"^(?:images?/)?[a-z0-9_./-]*page[_-]?\d{1,4}.*\.(?:png|jpe?g|webp)$",
            re.IGNORECASE,
        )
        loose_path_re = re.compile(r"^(?:images?/).+\.(?:png|jpe?g|webp)$", re.IGNORECASE)
        caption_re = re.compile(r"^(?:Figure|Fig\.|Table)\b|^Table with \d+", re.IGNORECASE)

        out_lines = []
        remove_next_caption = False
        for line in (body or "").splitlines():
            s = line.strip()
            is_path = bool(path_re.match(s) or loose_path_re.match(s))
            if is_path:
                remove_next_caption = True
                continue
            if remove_next_caption and caption_re.match(s):
                remove_next_caption = False
                continue
            remove_next_caption = False
            out_lines.append(line)

        cleaned_body = "\n".join(out_lines)
        cleaned_body = re.sub(r"\n{3,}", "\n\n", cleaned_body).strip()
        return cleaned_body

    @staticmethod
    def _pretty_source_filename(filename: str) -> str:
        """Convert packed source basenames into a readable display label."""
        from corpus.resources_layout import title_from_packed_filename

        base = os.path.basename(filename or "").strip()
        if not base:
            return ""
        m = re.match(r"^(.*?)(\.(?:pdf|docx?|png|jpe?g|webp))$", base, flags=re.IGNORECASE)
        if not m:
            return title_from_packed_filename(base) or base
        stem, ext = m.group(1), m.group(2)
        pretty = title_from_packed_filename(stem)
        return f"{pretty}{ext}" if pretty else base

    _catalog_title_cache: Dict[str, str] = {}

    @staticmethod
    def _catalog_title_for_doc_id(document_id: Optional[str]) -> Optional[str]:
        doc_id = (document_id or "").strip()
        if not doc_id:
            return None
        if doc_id in UnifiedDataAgent._catalog_title_cache:
            cached = UnifiedDataAgent._catalog_title_cache[doc_id]
            return cached or None
        title: Optional[str] = None
        try:
            from catalog.catalog_sqlite import catalog_title_for_document_id

            title = catalog_title_for_document_id(doc_id)
        except Exception:
            title = None
        UnifiedDataAgent._catalog_title_cache[doc_id] = title or ""
        return title

    @staticmethod
    def _title_from_document_id(document_id: Optional[str]) -> str:
        from corpus.resources_layout import title_from_document_id

        return title_from_document_id(str(document_id or "").strip())

    @staticmethod
    def _resolve_source_display(metadata: Dict[str, Any]) -> Tuple[str, str]:
        """Return (venue_prefix, title) for Sources lines — venue e.g. AACR, title human-readable."""
        from corpus.resources_layout import is_corpus_file_path, venue_label_from_layout

        meta = metadata or {}
        venue = ""
        for key in ("conference", "source_label"):
            val = str(meta.get(key) or "").strip()
            if val and not is_corpus_file_path(val):
                venue = val
                break
        if not venue:
            clf_raw = meta.get("classifier")
            if isinstance(clf_raw, str) and clf_raw.strip():
                try:
                    clf = json.loads(clf_raw)
                except (json.JSONDecodeError, TypeError):
                    clf = {}
            elif isinstance(clf_raw, dict):
                clf = clf_raw
            else:
                clf = {}
            if isinstance(clf, dict):
                for key in ("conference", "source"):
                    val = str(clf.get(key) or "").strip()
                    if val and not is_corpus_file_path(val):
                        venue = val
                        break
        if not venue:
            venue = venue_label_from_layout(
                resource_type=meta.get("resource_type"),
                category=meta.get("category"),
                conference=meta.get("conference"),
                source_path=meta.get("source_path") or meta.get("source"),
                venue_type=meta.get("venue_type"),
            )

        title = str(meta.get("title") or "").strip()
        doc_id = str(meta.get("document_id") or meta.get("poster_id") or "").strip()
        if not title or len(title) < 8:
            title = UnifiedDataAgent._catalog_title_for_doc_id(doc_id) or ""
        if not title or len(title) < 8:
            title = UnifiedDataAgent._title_from_document_id(doc_id)
        if not title:
            filename, _ = UnifiedDataAgent._corpus_source_filename_and_id(meta)
            pretty = UnifiedDataAgent._pretty_source_filename(filename)
            title = re.sub(
                r"\.(?:pdf|docx?|png|jpe?g|webp)$",
                "",
                pretty,
                flags=re.IGNORECASE,
            ).strip() or pretty
        return venue, title

    @staticmethod
    def _corpus_source_filename_and_id(metadata: Dict[str, Any]) -> tuple[str, Optional[str]]:
        """Resolve download basename and document_id from vector chunk metadata."""
        meta = metadata or {}
        doc_id = str(meta.get("document_id") or meta.get("poster_id") or "").strip() or None
        sp = str(meta.get("source_path") or "").strip()
        if sp:
            return os.path.basename(sp), doc_id
        raw = str(meta.get("source") or "").strip()
        base = os.path.basename(raw) if raw else ""
        if base and re.search(r"\.(?:pdf|docx?|png|jpe?g|webp)$", base, flags=re.IGNORECASE):
            return base, doc_id
        if doc_id:
            ct = str(meta.get("content_type") or "").lower()
            if "docx" in ct or ct.endswith("_doc"):
                ext = ".docx"
            elif "png" in ct or "jpg" in ct or "webp" in ct:
                ext = ".png"
            else:
                ext = ".pdf"
            return f"{doc_id}{ext}", doc_id
        return base or "Unknown", doc_id

    @staticmethod
    def _source_file_download_link(
        filename: str,
        page: Optional[int] = None,
        *,
        document_id: Optional[str] = None,
        display_label: Optional[str] = None,
        venue: Optional[str] = None,
        page_label: Optional[str] = None,
    ) -> str:
        """Markdown link: optional `AACR: [Title (Page N)](/source-file?...)`.

        ``page`` is 0-based (chunk metadata). ``page_label`` overrides the visible
        suffix (e.g. ``Attachment 1``) when set.
        """
        base = os.path.basename(filename)
        pretty = UnifiedDataAgent._pretty_source_filename(base)
        title = (display_label or "").strip() or pretty or base
        link_label = title
        if page_label:
            link_label = f"{title} ({page_label})"
        elif page is not None:
            try:
                link_label = f"{title} (Page {int(page) + 1})"
            except (TypeError, ValueError):
                link_label = title or pretty or base
        doc_id = str(document_id or "").strip()
        qs: List[str] = []
        if doc_id and re.fullmatch(r"[A-Za-z0-9_.-]+", doc_id):
            qs.append(f"document_id={quote(doc_id, safe='')}")
        else:
            qs.append(f"name={quote(base, safe='')}")
        if page is not None:
            try:
                qs.append(f"page={int(page)}")
            except (TypeError, ValueError):
                pass
        link = f"[{link_label}](/source-file?{'&'.join(qs)})"
        from corpus.resources_layout import is_corpus_file_path

        ven = (venue or "").strip()
        if ven and is_corpus_file_path(ven):
            ven = ""
        if ven and not title.lower().startswith(ven.lower()):
            return f"{ven}: {link}"
        return link

    @staticmethod
    def _norm_cite_key(text: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", (text or "").lower())

    @staticmethod
    def _citation_label_matches_source(label: str, *, title: str, filename: str, venue: str = "") -> bool:
        lab = UnifiedDataAgent._norm_cite_key(label)
        if not lab:
            return False
        tit = UnifiedDataAgent._norm_cite_key(title)
        if tit and len(tit) >= 6 and (tit in lab or lab in tit):
            return True
        # "Personalis Anti-Corruption Policy" vs title "Anti-Corruption Policy"
        if tit and len(tit) >= 8 and tit in lab:
            return True
        ven = UnifiedDataAgent._norm_cite_key(venue)
        if ven and tit and f"{ven}{tit}" in lab:
            return True
        stem = re.sub(r"\.[^.]+$", "", os.path.basename(filename or ""))
        stem_n = UnifiedDataAgent._norm_cite_key(stem)
        if stem_n and len(stem_n) >= 6 and (stem_n in lab or lab in stem_n):
            return True
        return False

    @staticmethod
    def _extract_answer_page_citations(answer: str) -> List[Dict[str, Any]]:
        """
        Parse prose citations such as:
          — Personalis Anti-Corruption Policy, Page 3
          — Foo Policy, Page 4~5
          — Foo Policy, Attachment 1 (FCPA …)
        Returns dicts: {label, pages_1based: [int], attachment: Optional[str]}.
        """
        prose = UnifiedDataAgent._answer_body_before_sources(answer)
        if not prose:
            return []
        pattern = re.compile(
            r"(?P<label>[^\n—\-*•]{3,160}?),\s*"
            r"(?:"
            r"Pages?\s+(?P<p1>\d+)\s*[~\-–—]\s*(?P<p2>\d+)"
            r"|Pages?\s+(?P<p>\d+)"
            r"|Attachment\s+(?P<att>\d+)(?:\s*\([^)]*\))?"
            r")",
            flags=re.IGNORECASE,
        )
        out: List[Dict[str, Any]] = []
        for m in pattern.finditer(prose):
            label = re.sub(r"^[\s\-—–:]+", "", (m.group("label") or "").strip())
            label = re.sub(r"\*+", "", label).strip()
            if not label:
                continue
            pages: List[int] = []
            if m.group("p1") and m.group("p2"):
                a, b = int(m.group("p1")), int(m.group("p2"))
                lo, hi = (a, b) if a <= b else (b, a)
                pages = list(range(lo, hi + 1))
            elif m.group("p"):
                pages = [int(m.group("p"))]
            att = m.group("att")
            out.append(
                {
                    "label": label,
                    "pages_1based": pages,
                    "attachment": f"Attachment {att}" if att else None,
                }
            )
        return out

    @staticmethod
    def _format_sources(source_docs) -> str:
        """Format source documents into a readable citation string (no page in label)."""
        if not source_docs:
            return ""
        
        seen = {}  # deduplicate by source file
        for doc in source_docs:
            filename, doc_id = UnifiedDataAgent._corpus_source_filename_and_id(doc.metadata)
            venue, title = UnifiedDataAgent._resolve_source_display(doc.metadata)
            content_preview = doc.page_content[:150].replace("\n", " ").strip()

            if filename not in seen:
                seen[filename] = {
                    "filename": filename,
                    "document_id": doc_id,
                    "venue": venue,
                    "title": title,
                    "preview": content_preview,
                }

        lines = []
        for i, info in enumerate(seen.values(), 1):
            link = UnifiedDataAgent._source_file_download_link(
                info["filename"],
                None,
                document_id=info.get("document_id"),
                display_label=str(info.get("title") or ""),
                venue=str(info.get("venue") or ""),
            )
            lines.append(f"  {i}. {link}")
            if info.get("preview"):
                lines.append(f"     _{info['preview']}..._")
        
        return "\n".join(lines)

    @staticmethod
    def _format_sources_compact(source_docs, answer: str = "") -> str:
        """Compact Sources appendix: one line per document, no page numbers.

        Page references stay in the answer prose (e.g. \"…, Page 3\"); the appendix
        only lists the document so the UI can open the file.
        """
        if not source_docs:
            return ""

        seen: Dict[str, Dict[str, Any]] = {}
        for doc in source_docs:
            filename, doc_id = UnifiedDataAgent._corpus_source_filename_and_id(doc.metadata)
            if not filename or filename in seen:
                continue
            venue, title = UnifiedDataAgent._resolve_source_display(doc.metadata)
            seen[filename] = {
                "filename": filename,
                "document_id": doc_id,
                "venue": venue,
                "title": title,
            }

        lines = []
        for i, info in enumerate(seen.values(), 1):
            link = UnifiedDataAgent._source_file_download_link(
                info["filename"],
                None,  # omit page from Sources label and link
                document_id=info.get("document_id"),
                display_label=str(info.get("title") or ""),
                venue=str(info.get("venue") or ""),
            )
            lines.append(f"  {i}. {link}")
        return "\n".join(lines)

    @staticmethod
    def _short_caption(text: str, max_chars: int = 220) -> str:
        """Normalize and truncate long figure captions for UI readability."""
        if not text:
            return ""
        import re
        cleaned = re.sub(r"\s+", " ", str(text)).strip()
        if len(cleaned) <= max_chars:
            return cleaned
        return cleaned[: max_chars - 1].rstrip() + "..."

    def _score_publication_doc_for_sources(
        self,
        doc: Any,
        *,
        query: str,
        answer: str = "",
    ) -> int:
        """Higher score = more relevant for the Sources appendix ordering."""
        import re

        src_name = os.path.basename(getattr(doc, "metadata", {}).get("source", "") or "")
        if not src_name:
            return 0
        text = (getattr(doc, "page_content", "") or "").lower()
        prose = UnifiedDataAgent._answer_body_before_sources(answer)
        answer_norm = re.sub(r"[^a-z0-9]+", "", (answer or "").lower())
        src_norm = re.sub(r"[^a-z0-9]+", "", src_name.lower())

        score = 0
        if src_name in (answer or "") or src_norm in answer_norm:
            score += 100
        elif UnifiedDataAgent._source_mentioned_in_prose(src_name, prose):
            score += 80

        # Prefer distinctive query terms (e.g. "airo", "수수료") over filler ("about", "solution").
        query_terms = UnifiedDataAgent._source_rank_query_terms(query)
        for t in query_terms:
            if t and t in text:
                score += 8
            if t and t in src_norm:
                score += 4

        title = str(
            getattr(doc, "metadata", {}).get("title")
            or getattr(doc, "metadata", {}).get("source_label")
            or ""
        ).lower()
        for t in query_terms:
            if t and t in title:
                score += 6

        stop = UnifiedDataAgent._publication_source_rank_stopwords()
        for low in UnifiedDataAgent._iter_lexical_terms(prose):
            if low in stop:
                continue
            if low in text:
                score += 3
            if low in src_norm or low in title:
                score += 2

        return score

    @staticmethod
    def _doc_matches_source_rank_terms(doc: Any, terms: set) -> bool:
        if not terms:
            return True
        meta = getattr(doc, "metadata", {}) or {}
        text = (getattr(doc, "page_content", "") or "").lower()
        src = os.path.basename(str(meta.get("source") or "")).lower()
        title = str(meta.get("title") or meta.get("source_label") or "").lower()
        blob = f"{text}\n{src}\n{title}"
        return any(t.lower() in blob if t.isascii() else t in f"{text}\n{src}\n{title}" for t in terms)

    @staticmethod
    def _unique_docs_in_order(docs: list, *, limit: int) -> list:
        """Preserve retrieval order while de-duplicating by source basename."""
        out: list = []
        seen: set = set()
        for doc in docs:
            src_name = os.path.basename(getattr(doc, "metadata", {}).get("source", "") or "")
            if not src_name or src_name in seen:
                continue
            seen.add(src_name)
            out.append(doc)
            if len(out) >= limit:
                break
        return out

    def _rank_publication_docs_for_sources(
        self,
        query: str,
        answer: str,
        docs: list,
        *,
        max_sources: int = 8,
    ) -> list:
        """Return unique source docs ordered by descending relevance to query/answer.

        Weak keyword-only matches (e.g. HR policies sharing the word \"solution\") are
        dropped when stronger distinctive-term hits exist. For Korean/Chinese queries
        against an English corpus, lexical overlap may be zero — fall back to retrieval order.
        """
        if not docs:
            return []
        distinctive = UnifiedDataAgent._source_rank_query_terms(query)
        any_distinctive_hit = (not distinctive) or any(
            UnifiedDataAgent._doc_matches_source_rank_terms(doc, distinctive) for doc in docs
        )
        by_source: Dict[str, Tuple[int, Any]] = {}
        for doc in docs:
            src_name = os.path.basename(getattr(doc, "metadata", {}).get("source", "") or "")
            if not src_name:
                continue
            score = self._score_publication_doc_for_sources(doc, query=query, answer=answer)
            # Require distinctive-term overlap only when at least one retrieved doc matches
            # (skip the gate for cross-lingual KO/ZH query → EN corpus).
            if (
                distinctive
                and any_distinctive_hit
                and score < 80
                and not UnifiedDataAgent._doc_matches_source_rank_terms(doc, distinctive)
            ):
                continue
            cur = by_source.get(src_name)
            if cur is None or score > cur[0]:
                by_source[src_name] = (score, doc)
        ranked = sorted(by_source.values(), key=lambda item: item[0], reverse=True)
        comparative = self._is_comparative_query(query)

        def _finalize(selected: list) -> list:
            filtered = UnifiedDataAgent._filter_docs_referenced_in_answer(
                selected,
                answer,
                comparative=comparative,
            )
            # If the answer names specific docs, never fall back to unreferenced retrieval hits.
            if filtered:
                return filtered[:max_sources]
            if answer and not comparative and selected:
                return []
            return selected[:max_sources]

        if not ranked:
            return _finalize(UnifiedDataAgent._unique_docs_in_order(docs, limit=min(3, max_sources)))

        top_score = ranked[0][0]
        if top_score <= 0:
            # No lexical signal (common for KO/ZH questions over EN PDFs).
            return _finalize(UnifiedDataAgent._unique_docs_in_order(docs, limit=min(3, max_sources)))

        # Keep only docs close to the best hit (relative + absolute floor).
        floor = max(8 if top_score >= 8 else 1, int(top_score * 0.5))
        selected = [doc for score, doc in ranked if score >= floor][:max_sources]
        return _finalize(selected)

    def _format_publication_sources_appendix(
        self,
        query: str,
        answer: str,
        docs: list,
        *,
        max_sources: int = 8,
    ) -> str:
        ranked = self._rank_publication_docs_for_sources(
            query,
            answer,
            docs,
            max_sources=max_sources,
        )
        ranked = UnifiedDataAgent._filter_docs_referenced_in_answer(
            ranked,
            answer,
            comparative=self._is_comparative_query(query),
        )
        sources = UnifiedDataAgent._format_sources_compact(ranked, answer=answer)
        if not sources:
            return ""
        return f"📚 **Sources:**\n{sources}"

    def _select_cited_docs_from_answer(
        self,
        answer: str,
        included_docs: list,
        *,
        mode: str = "doc",
        query: str = "",
        strict: bool = False,
    ) -> list:
        """Shared citation matcher."""
        import re
        if mode == "publication":
            if not included_docs:
                return []

            ranked = self._rank_publication_docs_for_sources(
                query,
                answer,
                included_docs,
                max_sources=8,
            )
            if not ranked:
                return included_docs[:1]

            explicit = [
                doc
                for doc in ranked
                if self._score_publication_doc_for_sources(doc, query=query, answer=answer) >= 100
            ]
            if explicit:
                return explicit[:8]

            if strict:
                prose = UnifiedDataAgent._answer_body_before_sources(answer)
                matched: List[Any] = []
                seen_src: set[str] = set()
                for doc in ranked:
                    src_name = os.path.basename(doc.metadata.get("source", "") or "")
                    if not src_name or src_name in seen_src:
                        continue
                    if UnifiedDataAgent._source_mentioned_in_prose(src_name, prose):
                        seen_src.add(src_name)
                        matched.append(doc)
                if matched:
                    return matched[:8]
                if self._is_comparative_query(query):
                    return ranked[:8]
                return []

            # Legacy path for inner publication synthesis: one best-matching source.
            return [ranked[0]]
        def _norm_name(s: str) -> str:
            return re.sub(r"[^a-z0-9]+", "", (s or "").lower())

        q_lower = (query or "").lower()
        exhaustive_list_mode = (
            "list all documents associated with" in q_lower
            or "list all documents where" in q_lower
        )
        max_sources = 8 if not exhaustive_list_mode else 40

        # Keep explicit match extraction for robust citation when filenames are mentioned.
        answer_norm = _norm_name(answer)
        answer_rec_ids = {r.upper() for r in re.findall(r"REC-\d{5,}", answer, re.IGNORECASE)}

        # High-signal query terms used for ranking fallback citations.
        stop = {
            "the", "and", "for", "with", "from", "that", "this", "what", "where", "which",
            "software", "document", "documents", "include", "should", "must", "does", "how",
        }
        query_terms = {
            t for t in re.findall(r"[a-z0-9\-]{3,}", q_lower)
            if t not in stop
        }

        title_cues = []
        if "cybersecurity management plan" in q_lower:
            title_cues.append("cybersecuritymanagementplan")
        if "post-market monitoring and response plan" in q_lower:
            title_cues.append("cybersecuritypostmarketmonitoringandresponseplan")
        if "software bill of materials" in q_lower or "(sbom)" in q_lower or "sbom" in q_lower:
            title_cues.append("softwarebillofmaterials")
        if "soup vulnerability assessment report" in q_lower:
            title_cues.append("soupvulnerabilityassessmentreport")

        by_source = {}
        for d in included_docs:
            src_name = os.path.basename(d.metadata.get("source", ""))
            if not src_name:
                continue
            src_norm = _norm_name(src_name)
            text_low = (d.page_content or "").lower()
            rec_m = re.search(r"REC-\d{5,}", src_name, re.IGNORECASE)
            rec_id = rec_m.group(0).upper() if rec_m else None

            explicit = (
                src_name in answer
                or src_norm in answer_norm
                or (rec_id is not None and rec_id in answer_rec_ids)
            )

            score = 0
            if explicit:
                score += 100

            if query_terms:
                score += min(sum(1 for t in query_terms if t in text_low), 20)
                score += min(sum(2 for t in query_terms if t in src_norm), 12)

            # For FDA/guidance-style prompts, prefer guidance documents over unrelated studies.
            if ("fda" in q_lower or "guidance" in q_lower) and (
                "guidance" in src_name.lower() or "fda" in src_name.lower()
            ):
                score += 12

            if any(c in src_norm for c in title_cues):
                score += 20

            cur = by_source.get(src_name)
            if cur is None or score > cur[0]:
                by_source[src_name] = (score, d)

        if not by_source:
            return included_docs[:1]

        ranked = sorted(by_source.values(), key=lambda x: x[0], reverse=True)
        explicit_docs = [doc for score, doc in ranked if score >= 100]
        if explicit_docs:
            return explicit_docs[:max_sources]

        # Avoid citation floods when answer does not explicitly mention files.
        # Keep top ranked sources with a small relevance floor.
        filtered = [doc for score, doc in ranked if score >= 4]
        if filtered:
            return filtered[:max_sources]

        return [ranked[0][1]]

    @staticmethod
    def _extract_candidate_sources_from_corpus_observation(observation: str) -> str:
        """Return formatted source lines from a chroma_corpus_search tool observation."""
        text = str(observation or "")
        m = re.search(
            r"CANDIDATE_SOURCES_START\s*(.*?)\s*CANDIDATE_SOURCES_END",
            text,
            flags=re.DOTALL | re.IGNORECASE,
        )
        if not m:
            return ""
        return m.group(1).strip()

    def _appendix_from_candidate_sources(
        self,
        candidate_sources: str,
        *,
        query: str,
        answer: str,
        comparative: bool,
        prefer_all_candidates: bool = False,
        included_docs: Optional[list] = None,
        max_sources: int = 8,
    ) -> str:
        """Build a Sources appendix from chroma_corpus_search candidate source lines."""
        if included_docs:
            ranked = self._rank_publication_docs_for_sources(
                query,
                answer,
                included_docs,
                max_sources=max_sources,
            )
            ranked = UnifiedDataAgent._filter_docs_referenced_in_answer(
                ranked,
                answer,
                comparative=comparative,
            )
            if ranked:
                return self._format_publication_sources_appendix(
                    query,
                    answer,
                    ranked,
                    max_sources=max_sources,
                )

        block = (candidate_sources or "").strip()
        if not block:
            return ""
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            return ""

        prose = UnifiedDataAgent._answer_body_before_sources(answer)
        distinctive = UnifiedDataAgent._source_rank_query_terms(query)
        scored_lines: List[Tuple[int, str]] = []
        for line in lines:
            fn = UnifiedDataAgent._filename_from_source_line(line)
            score = 0
            if fn and UnifiedDataAgent._source_mentioned_in_prose(fn, prose):
                score += 100
            else:
                # Match display title in the source line against answer prose
                # e.g. "Hr: Anti-Corruption Policy" ↔ answer cites that policy.
                label = re.sub(r"^\s*\d+\.\s*", "", line)
                label = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", label)
                label = re.sub(r"\s*\(Page[^)]*\)\s*", "", label, flags=re.I).strip()
                if label and len(UnifiedDataAgent._norm_cite_key(label)) >= 10:
                    if UnifiedDataAgent._norm_cite_key(label) in UnifiedDataAgent._norm_cite_key(prose):
                        score += 100
                    elif label.lower() in prose.lower():
                        score += 100
                if score < 100 and (fn or line):
                    hay = f"{(fn or '')}\n{line}"
                    hay_l = hay.lower()
                    for t in distinctive:
                        if not t:
                            continue
                        if t.isascii() and t in hay_l:
                            score += 8
                        elif not t.isascii() and t in hay:
                            score += 8
            scored_lines.append((score, line))

        scored_lines.sort(key=lambda item: item[0], reverse=True)
        mentioned = [line for score, line in scored_lines if score >= 80][:max_sources]
        chosen = mentioned[:max_sources]
        if not chosen and comparative:
            term_hits = [line for score, line in scored_lines if 0 < score < 80]
            if term_hits:
                top = next((score for score, _ in scored_lines if 0 < score < 80), 0)
                floor = max(8 if top >= 8 else 1, int(top * 0.5)) if top else 1
                chosen = [
                    line for score, line in scored_lines if 0 < score < 80 and score >= floor
                ][:max_sources]
        if not chosen and (comparative or prefer_all_candidates):
            chosen = [line for _, line in scored_lines][: min(3, max_sources)]
        if not chosen:
            return ""

        return "📚 **Sources:**\n" + "\n".join(chosen)

    def _build_publication_appendix(
        self,
        query: str,
        answer: str,
        *,
        chroma_filter: Optional[dict] = None,
        corpus_observations: Optional[List[str]] = None,
    ) -> str:
        """
        Build canonical publication appendix (sources only; no figure/table images).
        """
        comparative = self._is_comparative_query(query)
        candidate_sources = ""
        for obs in reversed(corpus_observations or []):
            candidate_sources = self._extract_candidate_sources_from_corpus_observation(obs)
            if candidate_sources:
                break
        prefer_tool_candidates = bool(corpus_observations) and comparative

        if not self.vector_store:
            return self._appendix_from_candidate_sources(
                candidate_sources,
                query=query,
                answer=answer,
                comparative=comparative,
                prefer_all_candidates=prefer_tool_candidates,
            )

        try:
            docs = self._retrieve_candidates(
                query,
                mode="publication",
                chroma_filter=self._publication_filter_for_request(chroma_filter),
            )
            docs = self._apply_poster_guard(query, docs)
            if not docs:
                return self._appendix_from_candidate_sources(
                    candidate_sources,
                    query=query,
                    answer=answer,
                    comparative=comparative,
                    prefer_all_candidates=prefer_tool_candidates,
                )

            _, included_docs = self._build_context(query, docs, mode="publication", state={})
            if not included_docs:
                return self._appendix_from_candidate_sources(
                    candidate_sources,
                    query=query,
                    answer=answer,
                    comparative=comparative,
                    prefer_all_candidates=prefer_tool_candidates,
                )

            cited_docs = self._select_cited_docs_from_answer(
                answer,
                included_docs,
                mode="publication",
                query=query,
                strict=True,
            )
            if not cited_docs and comparative:
                cited_docs = self._select_cited_docs_from_answer(
                    answer,
                    included_docs,
                    mode="publication",
                    query=query,
                    strict=False,
                )
            if not cited_docs:
                return self._appendix_from_candidate_sources(
                    candidate_sources,
                    query=query,
                    answer=answer,
                    comparative=comparative,
                    prefer_all_candidates=prefer_tool_candidates,
                    included_docs=included_docs,
                )

            cited_docs = self._rank_publication_docs_for_sources(
                query,
                answer,
                cited_docs,
                max_sources=8,
            )
            sources = UnifiedDataAgent._format_sources_compact(cited_docs, answer=answer)
            if sources:
                return "📚 **Sources:**\n" + sources
            return self._appendix_from_candidate_sources(
                candidate_sources,
                query=query,
                answer=answer,
                comparative=comparative,
                prefer_all_candidates=prefer_tool_candidates,
                included_docs=included_docs,
            )
        except Exception:
            return self._appendix_from_candidate_sources(
                candidate_sources,
                query=query,
                answer=answer,
                comparative=comparative,
                prefer_all_candidates=prefer_tool_candidates,
            )


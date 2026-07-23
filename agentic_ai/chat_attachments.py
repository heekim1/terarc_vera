"""
Extract plain text from user-uploaded chat attachments and build an augmented prompt.
"""

from __future__ import annotations

import io
import os
import re
from typing import List, Tuple

from fastapi import UploadFile
from pypdf import PdfReader

MAX_ATTACHMENT_CHARS_TOTAL = int(os.getenv("MAX_ATTACHMENT_CHARS_TOTAL", "120000"))
MAX_CHAT_ATTACHMENT_FILES = int(os.getenv("MAX_CHAT_ATTACHMENT_FILES", "10"))

_ATTACHMENT_CORPUS_RE = re.compile(
    r"\b(?:compare|versus|vs\.?|catalog|sql|list\s+all|predicine|publication\s+corpus|"
    r"chroma_corpus_search|corpus|benchmark)\b",
    re.IGNORECASE,
)

_TEXT_EXTS = frozenset(
    {
        ".txt",
        ".md",
        ".csv",
        ".tsv",
        ".json",
        ".xml",
        ".log",
        ".yaml",
        ".yml",
        ".html",
        ".htm",
        ".rtf",
    }
)


def _safe_basename(name: str) -> str:
    base = os.path.basename((name or "").strip() or "attachment")
    base = re.sub(r"[^\w.\-]+", "_", base, flags=re.UNICODE)
    return (base[:180] + "…") if len(base) > 180 else base


def _decode_text(data: bytes) -> str:
    return data.decode("utf-8", errors="replace")


def _pdf_text(data: bytes) -> str:
    reader = PdfReader(io.BytesIO(data))
    parts: List[str] = []
    for page in reader.pages:
        parts.append(page.extract_text() or "")
    return "\n".join(parts).strip()


def _docx_text(data: bytes) -> str:
    from docx import Document

    doc = Document(io.BytesIO(data))
    paras = [p.text for p in doc.paragraphs if p.text and p.text.strip()]
    return "\n".join(paras).strip()


def extract_bytes(filename: str, data: bytes) -> str:
    ext = os.path.splitext(filename)[1].lower()
    if ext in _TEXT_EXTS:
        return _decode_text(data).strip()
    if ext == ".pdf":
        return _pdf_text(data)
    if ext == ".docx":
        return _docx_text(data)
    return ""


def _truncate_block(text: str, max_chars: int) -> Tuple[str, bool]:
    t = text.strip()
    if len(t) <= max_chars:
        return t, False
    return t[: max_chars - 80] + "\n\n[… truncated for length …]", True


async def build_attachment_context(
    files: List[UploadFile],
    *,
    max_upload_bytes: int,
) -> Tuple[str, List[str], List[str]]:
    """
    Read uploads, extract text, return (markdown block for the LLM, safe names, error strings).
    """
    errors: List[str] = []
    names: List[str] = []
    chunks: List[str] = []

    if len(files) > MAX_CHAT_ATTACHMENT_FILES:
        errors.append(f"Too many files (max {MAX_CHAT_ATTACHMENT_FILES}); extra files ignored.")
        files = files[: MAX_CHAT_ATTACHMENT_FILES]

    budget = MAX_ATTACHMENT_CHARS_TOTAL

    for uf in files:
        raw_name = getattr(uf, "filename", None) or "attachment"
        safe = _safe_basename(str(raw_name))
        try:
            data = await uf.read()
        except Exception as exc:
            errors.append(f"{safe}: read failed ({exc})")
            continue
        if len(data) > max_upload_bytes:
            errors.append(f"{safe}: exceeds max size ({max_upload_bytes // (1024 * 1024)} MB)")
            continue
        try:
            body = extract_bytes(safe, data)
        except Exception as exc:
            errors.append(f"{safe}: could not extract text ({exc})")
            continue
        if not body:
            errors.append(
                f"{safe}: no extractable text (supported: {', '.join(sorted(_TEXT_EXTS))}, .pdf, .docx)"
            )
            continue

        chunk_header = f"### {safe}\n"
        avail = budget - len(chunk_header) - 2
        if avail <= 200:
            errors.append("Total attachment text budget exhausted; remaining files skipped.")
            break
        body2, truncated = _truncate_block(body, min(avail, len(body)))
        chunk = chunk_header + body2 + ("\n" if truncated else "")
        chunks.append(chunk)
        names.append(safe)
        budget -= len(chunk)
        if budget <= 200:
            errors.append("Total attachment text budget exhausted; remaining files skipped.")
            break

    if not chunks:
        return "", names, errors

    intro = (
        "The user attached the following document(s). Ground your answer in this text when it is relevant; "
        "do not invent facts that are not supported by the attachments, the conversation, or retrieved sources.\n\n"
        "---\n"
    )
    block = intro + "\n\n".join(chunks)
    return block, names, errors


def merge_question_with_attachments(question: str, attachment_block: str, *, errors: List[str]) -> str:
    """Augment the user question with attachment text and optional extraction notes."""
    q = (question or "").strip()
    parts: List[str] = []
    if q:
        parts.append(q)
    else:
        parts.append("Please analyze the attached document(s) and respond helpfully.")

    if attachment_block:
        parts.append(attachment_block)

    if errors:
        parts.append("---\nAttachment notes:\n" + "\n".join(f"- {e}" for e in errors))

    return "\n\n".join(parts)


def is_attachment_corpus_query(question: str) -> bool:
    """True when the user explicitly asks to search or compare against the publication corpus."""
    return bool(_ATTACHMENT_CORPUS_RE.search((question or "").strip()))


def is_attachment_direct_query(question: str, *, has_attachments: bool) -> bool:
    """
    True when the user uploaded file(s) and should get a direct LLM answer from that text
    (no Chroma / chroma_corpus_search). Corpus-compare or catalog-list intents are excluded.
    """
    if not has_attachments:
        return False
    return not is_attachment_corpus_query(question)


def truncate_attachment_block_for_direct_llm(block: str, max_chars: int | None = None) -> str:
    """Cap attachment text for single-shot LLM calls (keeps head + tail)."""
    cap = max_chars if max_chars is not None else MAX_ATTACHMENT_CHARS_TOTAL
    text = (block or "").strip()
    if cap <= 0 or len(text) <= cap:
        return text
    omit = "\n\n[... middle of attachment omitted for length ...]\n\n"
    head = min(len(text), max(1, int(cap * 0.55)))
    tail_budget = max(0, cap - head - len(omit))
    tail = min(tail_budget, max(0, len(text) - head))
    return text[:head].rstrip() + omit + text[-tail:].lstrip() if tail else text[:head].rstrip() + omit


def user_message_for_storage(question: str, attachment_names: List[str]) -> str:
    """Persist a compact user message (question + attachment list, not full pasted text)."""
    q = (question or "").strip()
    if not attachment_names:
        return q
    tag = "[Attached: " + ", ".join(attachment_names) + "]"
    return f"{q}\n\n{tag}" if q else tag

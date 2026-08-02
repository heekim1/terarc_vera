"""
Map natural-language Bible references to in-corpus verse markers.

Korean 개역개정 extracts in this product use compact markers such as
``벧전1:10``, not the full book title ``베드로전서``. Query expansion must
bridge that gap for keyword / semantic retrieval.
"""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

# Full / alternate book names → abbreviation used in extracted_text.md
# Longer names must be matched before shorter prefixes (sorted at lookup time).
_KO_BOOK_TO_ABBR = {
    "창세기": "창",
    "출애굽기": "출",
    "레위기": "레",
    "민수기": "민",
    "신명기": "신",
    "여호수아": "수",
    "사사기": "삿",
    "룻기": "룻",
    "사무엘상": "삼상",
    "사무엘하": "삼하",
    "열왕기상": "왕상",
    "열왕기하": "왕하",
    "역대상": "대상",
    "역대하": "대하",
    "에스라": "스",
    "느헤미야": "느",
    "에스더": "에",
    "욥기": "욥",
    "시편": "시",
    "잠언": "잠",
    "전도서": "전",
    "아가": "아",
    "솔로몬의아가": "아",
    "이사야": "사",
    "예레미야": "렘",
    "예레미아": "렘",
    "예레미야애가": "애",
    "예레미아애가": "애",
    "애가": "애",
    "에스겔": "겔",
    "다니엘": "단",
    "호세아": "호",
    "요엘": "욜",
    "요엘서": "욜",
    "아모스": "암",
    "오바댜": "옵",
    "요나": "욘",
    "미가": "미",
    "나훔": "나",
    "나훔서": "나",
    "하박국": "합",
    "스바냐": "습",
    "학개": "학",
    "스가랴": "슥",
    "말라기": "말",
    "마태복음": "마",
    "마태": "마",
    "마가복음": "막",
    "마가": "막",
    "누가복음": "눅",
    "누가": "눅",
    "요한복음": "요",
    "사도행전": "행",
    "로마서": "롬",
    "고린도전서": "고전",
    "고린도후서": "고후",
    "갈라디아서": "갈",
    "갈라디아": "갈",
    "에베소서": "엡",
    "빌립보서": "빌",
    "골로새서": "골",
    "데살로니가전서": "살전",
    "데살로니가후서": "살후",
    "디모데전서": "딤전",
    "디모데후서": "딤후",
    "디도서": "딛",
    "디도": "딛",
    "빌레몬서": "몬",
    "빌레몬": "몬",
    "히브리서": "히",
    "히브리": "히",
    "야고보서": "약",
    "야고보": "약",
    "베드로전서": "벧전",
    "베드로후서": "벧후",
    "요한일서": "요일",
    "요한이서": "요이",
    "요한삼서": "요삼",
    "요한1서": "요일",
    "요한2서": "요이",
    "요한3서": "요삼",
    "유다서": "유",
    "유다": "유",
    "요한계시록": "계",
    "계시록": "계",
}

_EN_BOOK_TO_ABBR = {
    "genesis": "창",
    "exodus": "출",
    "leviticus": "레",
    "numbers": "민",
    "deuteronomy": "신",
    "joshua": "수",
    "judges": "삿",
    "ruth": "룻",
    "1 samuel": "삼상",
    "2 samuel": "삼하",
    "1 kings": "왕상",
    "2 kings": "왕하",
    "1 chronicles": "대상",
    "2 chronicles": "대하",
    "ezra": "스",
    "nehemiah": "느",
    "esther": "에",
    "job": "욥",
    "psalm": "시",
    "psalms": "시",
    "proverbs": "잠",
    "ecclesiastes": "전",
    "song of solomon": "아",
    "song of songs": "아",
    "isaiah": "사",
    "jeremiah": "렘",
    "lamentations": "애",
    "ezekiel": "겔",
    "daniel": "단",
    "hosea": "호",
    "joel": "욜",
    "amos": "암",
    "obadiah": "옵",
    "jonah": "욘",
    "micah": "미",
    "nahum": "나",
    "habakkuk": "합",
    "zephaniah": "습",
    "haggai": "학",
    "zechariah": "슥",
    "malachi": "말",
    "matthew": "마",
    "mark": "막",
    "luke": "눅",
    "john": "요",
    "acts": "행",
    "romans": "롬",
    "1 corinthians": "고전",
    "2 corinthians": "고후",
    "galatians": "갈",
    "ephesians": "엡",
    "philippians": "빌",
    "colossians": "골",
    "1 thessalonians": "살전",
    "2 thessalonians": "살후",
    "1 timothy": "딤전",
    "2 timothy": "딤후",
    "titus": "딛",
    "philemon": "몬",
    "hebrews": "히",
    "james": "약",
    "1 peter": "벧전",
    "2 peter": "벧후",
    "1 john": "요일",
    "2 john": "요이",
    "3 john": "요삼",
    "jude": "유",
    "revelation": "계",
}

# Abbreviations that already appear as markers in extracted text
_KNOWN_ABBREVS = set(_KO_BOOK_TO_ABBR.values()) | {
    "벧전",
    "벧후",
    "요일",
    "요이",
    "요삼",
    "살전",
    "살후",
    "딤전",
    "딤후",
    "고전",
    "고후",
}


def _detect_abbr(question: str) -> Optional[str]:
    raw = (question or "").strip()
    if not raw:
        return None
    # Prefer longest Korean full-name match
    for name in sorted(_KO_BOOK_TO_ABBR.keys(), key=len, reverse=True):
        if name in raw:
            return _KO_BOOK_TO_ABBR[name]
    ql = raw.lower()
    for name in sorted(_EN_BOOK_TO_ABBR.keys(), key=len, reverse=True):
        if re.search(rf"\b{re.escape(name)}\b", ql):
            return _EN_BOOK_TO_ABBR[name]
    # Bare abbreviation already in the query (e.g. 벧전1:10)
    for abbr in sorted(_KNOWN_ABBREVS, key=len, reverse=True):
        if abbr in raw:
            return abbr
    return None


def _parse_chapter_verse(question: str) -> Tuple[Optional[int], Optional[int], Optional[int]]:
    """Return (chapter, verse_start, verse_end)."""
    raw = question or ""
    chapter: Optional[int] = None
    v_start: Optional[int] = None
    v_end: Optional[int] = None

    m = re.search(r"(\d+)\s*장", raw)
    if m:
        chapter = int(m.group(1))
    m = re.search(
        r"(\d+)\s*절(?:\s*(?:에서|부터|~|～|-|–|—)\s*(\d+)\s*절?)?",
        raw,
    )
    if m:
        v_start = int(m.group(1))
        if m.group(2):
            v_end = int(m.group(2))
    # Western form: 1:10-20 or 1:10–20
    m = re.search(r"\b(\d+)\s*:\s*(\d+)(?:\s*[-–—~～]\s*(\d+))?\b", raw)
    if m:
        chapter = chapter or int(m.group(1))
        v_start = v_start or int(m.group(2))
        if m.group(3):
            v_end = v_end or int(m.group(3))
    return chapter, v_start, v_end


def scripture_keyword_terms(question: str) -> List[str]:
    """
    High-precision `$contains` terms for Chroma keyword search.

    Example: ``베드로전서 1장 10절에서 20절`` → ``['벧전1:10', '벧전1:', '벧전']``
    """
    abbr = _detect_abbr(question)
    if not abbr:
        return []
    chapter, v_start, v_end = _parse_chapter_verse(question)
    terms: List[str] = []
    if chapter is not None and v_start is not None:
        terms.append(f"{abbr}{chapter}:{v_start}")
        if v_end is not None and v_end > v_start:
            # Mid / end markers help when the range spans chunks
            mid = (v_start + v_end) // 2
            terms.append(f"{abbr}{chapter}:{mid}")
            terms.append(f"{abbr}{chapter}:{v_end}")
    if chapter is not None:
        terms.append(f"{abbr}{chapter}:")
    terms.append(abbr)

    out: List[str] = []
    seen = set()
    for t in terms:
        if t and t not in seen:
            seen.add(t)
            out.append(t)
    return out


def scripture_query_expansions(question: str) -> List[str]:
    """Extra natural-language queries for vector retrieval."""
    terms = scripture_keyword_terms(question)
    if not terms:
        return []
    # Prefer the most specific marker as a standalone query
    return [terms[0]] if terms else []

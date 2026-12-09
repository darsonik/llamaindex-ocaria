"""Structure-aware chunker for LlamaCloud parse JSON with normalized bounding boxes."""

import html
import re
from functools import lru_cache
from typing import Any

import tiktoken
from pydantic import BaseModel, Field

from analyst.ingest.financebench import DocumentMeta

_HEADING_PREFIX_RE = re.compile(r"^\s*#{1,6}\s*")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_MARKDOWN_EMPHASIS_RE = re.compile(r"(\*\*|__|\*|_|`)")
_PAGE_NUMBER_NOISE_RE = re.compile(r"^(?:page\s*)?\d+(?:\s*(?:of|/)\s*\d+)?$", re.IGNORECASE)
_TABLE_SEP_CELL_RE = re.compile(r"^:?-{2,}:?$")


@lru_cache(maxsize=1)
def _get_encoding() -> tiktoken.Encoding:
    return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """Count tokens using `cl100k_base`."""
    if not text:
        return 0
    return len(_get_encoding().encode(text))


class ParsedPage(BaseModel):
    """Normalized page record extracted from LlamaCloud parse JSON."""

    page_number: int
    markdown: str = ""
    width: float | None = None
    height: float | None = None


class ChunkDraft(BaseModel):
    """Single structure-aware chunk ready for embedding and DB persistence."""

    page_number: int
    chunk_index: int = 0
    chunk_type: str
    section_path: str
    content: str
    contextual_header: str
    bboxes: list[dict[str, float]] = Field(default_factory=list)
    token_count: int = 0

    @property
    def embedding_text(self) -> str:
        """Return contextual header concatenated with chunk content for embedding/BM25."""
        return f"{self.contextual_header}\n{self.content}"


def _clean_heading_text(raw: str) -> str:
    text = html.unescape(raw).strip()
    text = _HEADING_PREFIX_RE.sub("", text)
    text = _HTML_TAG_RE.sub("", text)
    text = _MARKDOWN_EMPHASIS_RE.sub("", text)
    return " ".join(text.split())


def _format_period(doc_meta: DocumentMeta) -> str:
    if doc_meta.fiscal_year is None:
        return "FY?"
    if doc_meta.fiscal_quarter is not None:
        return f"FY{doc_meta.fiscal_year}Q{doc_meta.fiscal_quarter}"
    return f"FY{doc_meta.fiscal_year}"


def format_contextual_header(
    doc_meta: DocumentMeta,
    page_number: int,
    section_path: str,
) -> str:
    """Build the bracketed context header prepended before embedding."""
    resolved_section = section_path.strip() or "Document"
    period = _format_period(doc_meta)
    return (
        f"[{doc_meta.company_name} | {period} | {doc_meta.doc_type} "
        f"| p.{page_number} | {resolved_section}]"
    )


def normalize_bboxes(
    raw_bbox: Any,
    page_width: float | None,
    page_height: float | None,
) -> list[dict[str, float]]:
    """Scale LlamaCloud pixel/point bboxes into clamped `[0, 1]` page coordinates."""
    if not raw_bbox or not page_width or not page_height or page_width <= 0 or page_height <= 0:
        return []

    items = [raw_bbox] if isinstance(raw_bbox, dict) else list(raw_bbox) if isinstance(raw_bbox, list) else []
    normalized: list[dict[str, float]] = []
    for box in items:
        if not isinstance(box, dict):
            continue
        try:
            x = float(box["x"])
            y = float(box["y"])
            w = float(box["w"])
            h = float(box["h"])
        except (KeyError, TypeError, ValueError):
            continue

        if w <= 0 or h <= 0:
            continue

        nx = max(0.0, min(1.0, x / page_width))
        ny = max(0.0, min(1.0, y / page_height))
        nw = max(0.0, min(1.0 - nx, w / page_width))
        nh = max(0.0, min(1.0 - ny, h / page_height))
        if nw <= 0 or nh <= 0:
            continue

        normalized.append(
            {
                "x": round(nx, 4),
                "y": round(ny, 4),
                "w": round(nw, 4),
                "h": round(nh, 4),
            }
        )
    return normalized


def _dedupe_bboxes(bboxes: list[dict[str, float]]) -> list[dict[str, float]]:
    seen: set[tuple[float, float, float, float]] = set()
    unique: list[dict[str, float]] = []
    for box in bboxes:
        key = (box["x"], box["y"], box["w"], box["h"])
        if key not in seen:
            seen.add(key)
            unique.append(box)
    return unique


def _rows_to_markdown(rows: Any) -> str:
    if not isinstance(rows, list) or not rows:
        return ""
    str_rows = [[str(cell if cell is not None else "").strip() for cell in row] for row in rows if isinstance(row, list)]
    if not str_rows:
        return ""
    width = max(len(r) for r in str_rows)
    padded = [r + [""] * (width - len(r)) for r in str_rows]
    header = "| " + " | ".join(padded[0]) + " |"
    sep = "| " + " | ".join(["---"] * width) + " |"
    body = ["| " + " | ".join(r) + " |" for r in padded[1:]]
    return "\n".join([header, sep, *body])


def _is_separator_line(line: str) -> bool:
    stripped = line.strip().strip("|")
    if not stripped:
        return False
    cells = [c.strip() for c in stripped.split("|")]
    return bool(cells) and all(_TABLE_SEP_CELL_RE.match(c) for c in cells if c)


def split_markdown_table(table_md: str, *, max_tokens: int = 800) -> list[str]:
    """Keep tables whole when within `max_tokens`, else split by rows repeating header lines."""
    cleaned = table_md.strip()
    if not cleaned:
        return []
    if count_tokens(cleaned) <= max_tokens:
        return [cleaned]

    lines = [ln for ln in cleaned.splitlines() if ln.strip()]
    if len(lines) <= 2:
        return [cleaned]

    if len(lines) >= 2 and _is_separator_line(lines[1]):
        header_lines = lines[:2]
        data_lines = lines[2:]
    else:
        header_lines = [lines[0]]
        data_lines = lines[1:]

    if not data_lines:
        return [cleaned]

    header_block = "\n".join(header_lines)
    header_tokens = count_tokens(header_block)
    pieces: list[str] = []
    current_rows: list[str] = []
    current_tokens = header_tokens

    for row in data_lines:
        row_tokens = count_tokens(row) + 1
        if current_rows and current_tokens + row_tokens > max_tokens:
            pieces.append("\n".join([*header_lines, *current_rows]))
            current_rows = [row]
            current_tokens = header_tokens + row_tokens
        else:
            current_rows.append(row)
            current_tokens += row_tokens

    if current_rows:
        pieces.append("\n".join([*header_lines, *current_rows]))

    return pieces


def _split_oversized_text(text: str, *, max_tokens: int, overlap_tokens: int) -> list[str]:
    enc = _get_encoding()
    token_ids = enc.encode(text)
    if len(token_ids) <= max_tokens:
        return [text.strip()]

    step = max(1, max_tokens - min(overlap_tokens, max_tokens // 2))
    segments: list[str] = []
    for start in range(0, len(token_ids), step):
        window = token_ids[start : start + max_tokens]
        decoded = enc.decode(window).strip()
        if decoded:
            segments.append(decoded)
        if start + max_tokens >= len(token_ids):
            break
    return segments


def _resolve_section_path(stack: list[tuple[int, str]]) -> str:
    if not stack:
        return "Document"
    return " > ".join(title for _, title in stack)


def chunk_parse_result(
    raw_parse: dict[str, Any],
    doc_meta: DocumentMeta,
    *,
    target_tokens: int = 500,
    overlap_tokens: int = 60,
    max_table_tokens: int = 800,
) -> tuple[list[ParsedPage], list[ChunkDraft]]:
    """Convert raw LlamaCloud parse JSON into normalized `ParsedPage` and `ChunkDraft` lists."""
    md_pages_raw = (raw_parse.get("markdown") or {}).get("pages") or []
    markdown_by_page: dict[int, str] = {}
    for mp in md_pages_raw:
        pnum = mp.get("page_number")
        if pnum is not None:
            markdown_by_page[int(pnum)] = (mp.get("markdown") or "").strip()

    item_pages = (raw_parse.get("items") or {}).get("pages") or []
    pages_out: list[ParsedPage] = []
    chunks_out: list[ChunkDraft] = []
    heading_stack: list[tuple[int, str]] = []

    seen_page_numbers: set[int] = set()

    for page_obj in sorted(item_pages, key=lambda p: int(p.get("page_number", 0))):
        page_number = int(page_obj.get("page_number") or 0)
        if page_number < 1:
            continue
        seen_page_numbers.add(page_number)

        page_width = page_obj.get("page_width")
        page_height = page_obj.get("page_height")
        width_f = float(page_width) if page_width is not None else None
        height_f = float(page_height) if page_height is not None else None

        page_items = page_obj.get("items") or []
        page_md = markdown_by_page.get(page_number, "")
        if not page_md:
            page_md = "\n\n".join(
                (it.get("md") or "").strip() for it in page_items if (it.get("md") or "").strip()
            )
        pages_out.append(
            ParsedPage(
                page_number=page_number,
                markdown=page_md,
                width=width_f,
                height=height_f,
            )
        )

        # Each buffered entry holds (text, tokens, normalized_bboxes, section_path)
        buffer_entries: list[tuple[str, int, list[dict[str, float]], str]] = []
        buffer_tokens = 0
        page_emitted = 0

        def flush_buffer(keep_overlap: bool, *, p_num: int = page_number) -> None:
            nonlocal buffer_entries, buffer_tokens, page_emitted
            if not buffer_entries:
                return

            content = "\n\n".join(entry[0] for entry in buffer_entries).strip()
            if content:
                sec_path = buffer_entries[-1][3]
                merged_boxes = _dedupe_bboxes(
                    [box for entry in buffer_entries for box in entry[2]]
                )
                header = format_contextual_header(doc_meta, p_num, sec_path)
                chunks_out.append(
                    ChunkDraft(
                        page_number=p_num,
                        chunk_type="text",
                        section_path=sec_path,
                        content=content,
                        contextual_header=header,
                        bboxes=merged_boxes,
                        token_count=count_tokens(content),
                    )
                )
                page_emitted += 1

            if keep_overlap and overlap_tokens > 0:
                carried: list[tuple[str, int, list[dict[str, float]], str]] = []
                carried_tokens = 0
                for entry in reversed(buffer_entries):
                    if carried and carried_tokens + entry[1] > overlap_tokens:
                        break
                    carried.append(entry)
                    carried_tokens += entry[1]
                    if carried_tokens >= overlap_tokens:
                        break
                carried.reverse()
                buffer_entries = carried
                buffer_tokens = carried_tokens
            else:
                buffer_entries = []
                buffer_tokens = 0

        for item in page_items:
            item_type = (item.get("type") or "text").lower()
            raw_md = (item.get("md") or item.get("value") or "").strip()

            if item_type == "image" and not raw_md:
                continue

            if item_type in ("footer", "header"):
                plain = _clean_heading_text(raw_md)
                if not plain or _PAGE_NUMBER_NOISE_RE.match(plain):
                    continue

            if item_type == "heading":
                flush_buffer(keep_overlap=False)
                clean_title = _clean_heading_text(raw_md)
                if clean_title:
                    level = int(item.get("level") or 1)
                    while heading_stack and heading_stack[-1][0] >= level:
                        heading_stack.pop()
                    heading_stack.append((level, clean_title))
                continue

            section_path = _resolve_section_path(heading_stack)
            boxes = normalize_bboxes(item.get("bbox"), width_f, height_f)

            if item_type == "table":
                flush_buffer(keep_overlap=False)
                table_md = raw_md or _rows_to_markdown(item.get("rows"))
                for piece in split_markdown_table(table_md, max_tokens=max_table_tokens):
                    header = format_contextual_header(doc_meta, page_number, section_path)
                    chunks_out.append(
                        ChunkDraft(
                            page_number=page_number,
                            chunk_type="table",
                            section_path=section_path,
                            content=piece,
                            contextual_header=header,
                            bboxes=boxes,
                            token_count=count_tokens(piece),
                        )
                    )
                    page_emitted += 1
                continue

            if not raw_md:
                continue

            item_tokens = count_tokens(raw_md)
            if item_tokens > target_tokens:
                flush_buffer(keep_overlap=False)
                for seg in _split_oversized_text(
                    raw_md,
                    max_tokens=target_tokens,
                    overlap_tokens=overlap_tokens,
                ):
                    header = format_contextual_header(doc_meta, page_number, section_path)
                    chunks_out.append(
                        ChunkDraft(
                            page_number=page_number,
                            chunk_type="text",
                            section_path=section_path,
                            content=seg,
                            contextual_header=header,
                            bboxes=boxes,
                            token_count=count_tokens(seg),
                        )
                    )
                    page_emitted += 1
                continue

            if buffer_entries and buffer_tokens + item_tokens > target_tokens:
                flush_buffer(keep_overlap=True)

            buffer_entries.append((raw_md, item_tokens, boxes, section_path))
            buffer_tokens += item_tokens

        flush_buffer(keep_overlap=False)

        if page_emitted == 0 and page_md:
            section_path = _resolve_section_path(heading_stack)
            for seg in _split_oversized_text(
                page_md,
                max_tokens=target_tokens,
                overlap_tokens=overlap_tokens,
            ):
                header = format_contextual_header(doc_meta, page_number, section_path)
                chunks_out.append(
                    ChunkDraft(
                        page_number=page_number,
                        chunk_type="text",
                        section_path=section_path,
                        content=seg,
                        contextual_header=header,
                        bboxes=[],
                        token_count=count_tokens(seg),
                    )
                )

    # Handle any markdown pages missing from items.pages
    for page_number in sorted(set(markdown_by_page) - seen_page_numbers):
        if page_number < 1:
            continue
        page_md = markdown_by_page[page_number]
        pages_out.append(ParsedPage(page_number=page_number, markdown=page_md))
        if page_md:
            section_path = _resolve_section_path(heading_stack)
            for seg in _split_oversized_text(
                page_md,
                max_tokens=target_tokens,
                overlap_tokens=overlap_tokens,
            ):
                header = format_contextual_header(doc_meta, page_number, section_path)
                chunks_out.append(
                    ChunkDraft(
                        page_number=page_number,
                        chunk_type="text",
                        section_path=section_path,
                        content=seg,
                        contextual_header=header,
                        bboxes=[],
                        token_count=count_tokens(seg),
                    )
                )

    pages_out.sort(key=lambda p: p.page_number)
    for idx, chunk in enumerate(chunks_out):
        chunk.chunk_index = idx

    return pages_out, chunks_out

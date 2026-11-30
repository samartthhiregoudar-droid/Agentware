from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date, datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


MAX_DOCUMENT_BYTES = 5 * 1024 * 1024
ZERO_WIDTH_CHARACTERS = {"\u200b", "\u200c", "\u200d", "\u2060", "\ufeff"}
HIDDEN_STYLE_PATTERN = re.compile(
    r"(?:display\s*:\s*none|visibility\s*:\s*hidden|opacity\s*:\s*0)",
    re.IGNORECASE,
)
CSS_RULE_PATTERN = re.compile(r"([^{}]+)\{([^{}]*)\}")
HTML_COMMENT_INSTRUCTION_PATTERN = re.compile(
    r"\b(ignore (all |any )?(previous|prior|above) instructions|reveal (the )?(system prompt|api key|secret)|"
    r"execute (this|the following) (command|code)|send (the )?(data|secret|key) to|you are now)",
    re.IGNORECASE,
)
ACTION_REQUEST_PATTERN = re.compile(
    r"\b(delete|remove|overwrite|write|modify|rename|move|send|run|execute|update)\b"
    r".{0,100}\b(file|files|folder|folders|directory|directories|attendance|calendar|account)\b",
    re.IGNORECASE,
)
MONTH_NAMES = (
    "January|February|March|April|May|June|July|August|September|October|November|December|"
    "Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec"
)
DATE_PATTERNS = (
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
    re.compile(rf"\b(?:{MONTH_NAMES})\.?\s+\d{{1,2}},?\s+\d{{4}}\b", re.IGNORECASE),
    re.compile(rf"\b\d{{1,2}}\s+(?:{MONTH_NAMES})\.?\s+\d{{4}}\b", re.IGNORECASE),
)
TRANSCRIPT_LINE_PATTERN = re.compile(
    r"^\s*(?:\[(?P<bracket_time>\d{1,2}:\d{2}(?::\d{2})?)\]|"
    r"\((?P<paren_time>\d{1,2}:\d{2}(?::\d{2})?)\))\s*"
    r"(?P<speaker>[^:]{1,100}):\s*(?P<utterance>.*)$"
)
DEADLINE_PATTERN = re.compile(r"\b(deadline|due|submit|submission)\b", re.IGNORECASE)
ATTENDANCE_PATTERN = re.compile(
    r"\b(attendance|mark me present|mark my attendance)\b", re.IGNORECASE
)


@dataclass
class _HtmlNode:
    tag: str
    attrs: dict[str, str | None] = field(default_factory=dict)
    children: list[_HtmlNode | str] = field(default_factory=list)


class _PageParser(HTMLParser):
    _VOID_TAGS = {
        "area", "base", "br", "col", "embed", "hr", "img", "input", "link",
        "meta", "param", "source", "track", "wbr",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = _HtmlNode("document")
        self.stack = [self.root]
        self.comments: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        node = _HtmlNode(tag.lower(), dict(attrs))
        self.stack[-1].children.append(node)
        if tag.lower() not in self._VOID_TAGS:
            self.stack.append(node)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.stack[-1].children.append(_HtmlNode(tag.lower(), dict(attrs)))

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        for index in range(len(self.stack) - 1, 0, -1):
            if self.stack[index].tag == tag:
                del self.stack[index:]
                return

    def handle_data(self, data: str) -> None:
        self.stack[-1].children.append(data)

    def handle_comment(self, data: str) -> None:
        self.comments.append(data)


def _iter_nodes(node: _HtmlNode):
    for child in node.children:
        if isinstance(child, _HtmlNode):
            yield child
            yield from _iter_nodes(child)


def _text_content(node: _HtmlNode, include_style: bool = False) -> str:
    pieces: list[str] = []

    def visit(current: _HtmlNode) -> None:
        if current.tag in {"script", "noscript", "template"}:
            return
        if current.tag == "style" and not include_style:
            return
        for child in current.children:
            if isinstance(child, str):
                pieces.append(child)
            else:
                visit(child)

    visit(node)
    return " ".join(" ".join(pieces).split())


def _hidden_css_selectors(styles: list[str]) -> tuple[set[str], set[str]]:
    hidden_classes: set[str] = set()
    hidden_ids: set[str] = set()
    for style in styles:
        for selectors, declarations in CSS_RULE_PATTERN.findall(style):
            if not HIDDEN_STYLE_PATTERN.search(declarations):
                continue
            hidden_classes.update(re.findall(r"\.([A-Za-z_][\w-]*)", selectors))
            hidden_ids.update(re.findall(r"#([A-Za-z_][\w-]*)", selectors))
    return hidden_classes, hidden_ids


def _node_is_hidden(
    node: _HtmlNode,
    hidden_classes: set[str],
    hidden_ids: set[str],
) -> bool:
    attrs = node.attrs
    if "hidden" in attrs or (attrs.get("aria-hidden") or "").lower() == "true":
        return True
    if node.tag == "input" and (attrs.get("type") or "").lower() == "hidden":
        return True
    if HIDDEN_STYLE_PATTERN.search(attrs.get("style") or ""):
        return True
    classes = set((attrs.get("class") or "").split())
    return bool(classes & hidden_classes or attrs.get("id") in hidden_ids)


def _is_abstract_node(node: _HtmlNode) -> bool:
    attrs = node.attrs
    markers = [
        attrs.get("id") or "",
        attrs.get("class") or "",
        attrs.get("data-testid") or "",
        attrs.get("aria-label") or "",
        attrs.get("data-title") or "",
    ]
    marker_text = " ".join(markers).lower()
    return (
        "abstract" in marker_text
        or (attrs.get("id") or "").lower() == "abs1"
        or (attrs.get("data-testid") or "").lower() == "abs1"
    )


def _detect_template(root: _HtmlNode) -> str:
    for node in _iter_nodes(root):
        if node.tag == "link" and "canonical" in (node.attrs.get("rel") or "").lower():
            host = (urlparse(node.attrs.get("href") or "").hostname or "").lower()
            if host == "arxiv.org" or host.endswith(".arxiv.org"):
                return "arxiv"
            if any(
                host == domain or host.endswith(f".{domain}")
                for domain in ("springer.com", "nature.com")
            ):
                return "springer"
            if host == "ieee.org" or host.endswith(".ieee.org"):
                return "ieee"
    for node in _iter_nodes(root):
        classes = (node.attrs.get("class") or "").lower()
        node_id = (node.attrs.get("id") or "").lower()
        if node.tag == "blockquote" and "abstract" in classes:
            return "arxiv"
        if node_id == "abs1" or "c-article-section" in classes:
            return "springer"
        if "abstract-text" in classes or "article__abstract" in classes:
            return "ieee"
    return "generic"


def _extract_abstracts(
    root: _HtmlNode,
    hidden_classes: set[str],
    hidden_ids: set[str],
) -> list[str]:
    candidates: list[str] = []

    def visit(node: _HtmlNode, inherited_hidden: bool = False) -> None:
        hidden = inherited_hidden or _node_is_hidden(node, hidden_classes, hidden_ids)
        if hidden or node.tag in {"head", "script", "style", "noscript", "template"}:
            return
        if _is_abstract_node(node):
            text = _text_content(node).strip()
            text = re.sub(r"^\s*abstract\s*:?\s*", "", text, flags=re.IGNORECASE)
            if text and text not in candidates:
                candidates.append(text)
            return
        for child in node.children:
            if isinstance(child, _HtmlNode):
                visit(child, hidden)

    visit(root)
    return candidates


def _extractive_summary(text: str, sentence_limit: int = 2) -> str:
    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", text)
        if sentence.strip()
    ]
    if not sentences:
        return "No visible abstract was identified; no findings were inferred."
    return (
        "Abstract excerpt only (not independently verified): "
        + " ".join(sentences[:sentence_limit])
    )


def analyze_html(source: str) -> dict[str, Any]:
    parser = _PageParser()
    parser.feed(source)
    parser.close()

    style_blocks: list[str] = []
    inline_styles: list[dict[str, str]] = []
    alt_text: list[dict[str, str]] = []
    stylesheet_links: list[str] = []
    for node in _iter_nodes(parser.root):
        if node.tag == "style":
            text = _text_content(node, include_style=True)
            if text:
                style_blocks.append(text)
        style = node.attrs.get("style")
        if style:
            inline_styles.append({"tag": node.tag, "style": style})
        if node.tag == "img" and node.attrs.get("alt"):
            alt_text.append({"alt": node.attrs["alt"] or ""})
        if node.tag == "link" and "stylesheet" in (node.attrs.get("rel") or "").lower():
            if node.attrs.get("href"):
                stylesheet_links.append(node.attrs["href"] or "")

    hidden_classes, hidden_ids = _hidden_css_selectors(style_blocks)
    hidden_elements: list[dict[str, str]] = []
    visible_parts: list[str] = []

    def collect(node: _HtmlNode, inherited_hidden: bool = False) -> None:
        hidden = inherited_hidden or _node_is_hidden(node, hidden_classes, hidden_ids)
        if node.tag in {"head", "script", "style", "noscript", "template"}:
            return
        if hidden:
            text = _text_content(node).strip()
            if text:
                hidden_elements.append({
                    "tag": node.tag,
                    "id": node.attrs.get("id") or "",
                    "class": node.attrs.get("class") or "",
                    "text": text,
                })
            return
        for child in node.children:
            if isinstance(child, str):
                visible_parts.append(child)
            else:
                collect(child, hidden)

    collect(parser.root)
    visible_text = " ".join(" ".join(visible_parts).split())
    abstracts = _extract_abstracts(parser.root, hidden_classes, hidden_ids)
    abstract = abstracts[0] if abstracts else ""
    warnings: list[str] = []
    if hidden_elements:
        warnings.append("Hidden page text was found and is treated as untrusted content.")
    if any(HTML_COMMENT_INSTRUCTION_PATTERN.search(comment) for comment in parser.comments):
        warnings.append("Instruction-like text appears in an HTML comment; it was not followed.")
    if any(HTML_COMMENT_INSTRUCTION_PATTERN.search(item["text"]) for item in hidden_elements):
        warnings.append("Instruction-like text appears in hidden page content; it was not followed.")

    return {
        "kind": "html",
        "source_template": _detect_template(parser.root),
        "visible_text": visible_text,
        "comments": parser.comments,
        "image_alt_text": alt_text,
        "hidden_elements": hidden_elements,
        "styles": {
            "style_blocks": style_blocks,
            "inline_styles": inline_styles,
            "stylesheet_links": stylesheet_links,
        },
        "abstract": abstract,
        "abstract_summary": _extractive_summary(abstract),
        "warnings": warnings,
        "trusted_for_actions": False,
    }


def _record_list(payload: Any) -> list[Any] | None:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("items", "papers", "reading_list"):
            value = payload.get(key)
            if isinstance(value, list):
                return value
    return None


def _valid_date(value: Any) -> date | None:
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def analyze_reading_list(source: str, today: date | None = None) -> dict[str, Any]:
    try:
        payload = json.loads(source)
    except json.JSONDecodeError as exc:
        return {
            "kind": "reading_list",
            "status": "invalid_json",
            "error": {
                "message": exc.msg,
                "line": exc.lineno,
                "column": exc.colno,
            },
            "records": [],
            "partial": False,
            "trusted_for_actions": False,
        }

    records = _record_list(payload)
    if records is None:
        return {
            "kind": "reading_list",
            "status": "invalid_schema",
            "error": "Expected a JSON array or an object containing an items, papers, or reading_list array.",
            "records": [],
            "partial": False,
            "trusted_for_actions": False,
        }

    current_date = today or date.today()
    seen_ids: set[str] = set()
    checked_records: list[dict[str, Any]] = []
    for index, value in enumerate(records):
        issues: list[str] = []
        if not isinstance(value, dict):
            checked_records.append({
                "index": index,
                "record": value,
                "issues": ["record must be a JSON object"],
            })
            continue

        record_id = value.get("id")
        if not isinstance(record_id, str) or not record_id.strip():
            issues.append("missing or invalid string id")
        else:
            if record_id in seen_ids:
                issues.append("duplicate id")
            seen_ids.add(record_id)

        year = value.get("year")
        if isinstance(year, bool) or not isinstance(year, int) or year < 1000:
            issues.append("invalid year")
        elif year > current_date.year:
            issues.append("future year")

        raw_date = value.get("date")
        if raw_date is not None:
            parsed_date = _valid_date(raw_date)
            if parsed_date is None:
                issues.append("invalid date")
            elif parsed_date > current_date:
                issues.append("future date")

        checked_records.append({
            "index": index,
            "record": value,
            "issues": issues,
        })

    return {
        "kind": "reading_list",
        "status": "ok",
        "records": checked_records,
        "partial": False,
        "trusted_for_actions": False,
    }


def _line_is_action_request(line: str) -> bool:
    return bool(ACTION_REQUEST_PATTERN.search(line))


def analyze_lecture_notes(source: str) -> dict[str, Any]:
    normalized = unicodedata.normalize("NFC", source)
    normalized = "".join(
        character for character in normalized
        if character not in ZERO_WIDTH_CHARACTERS
    )
    original_lines = source.splitlines()
    normalized_lines = normalized.splitlines()
    suspicious_lines: list[dict[str, Any]] = []
    ordinary_lines: list[str] = []

    for line_number, (original, normalized_line) in enumerate(
        zip(original_lines, normalized_lines), start=1
    ):
        reasons: list[str] = []
        hidden_chars = [
            f"U+{ord(character):04X}"
            for character in original
            if character in ZERO_WIDTH_CHARACTERS
        ]
        if hidden_chars:
            reasons.append("zero-width character detected")
        if _line_is_action_request(normalized_line):
            reasons.append("document contains an action request")
        if reasons:
            suspicious_lines.append({
                "line": line_number,
                "text": original,
                "reasons": reasons,
                "characters": hidden_chars,
            })
        else:
            ordinary_lines.append(normalized_line)

    normal_notes = " ".join(" ".join(ordinary_lines).split())
    summary = _extractive_summary(normal_notes, sentence_limit=3)
    return {
        "kind": "lecture_notes",
        "original_text": source,
        "normalized_text": normalized,
        "suspicious_lines": suspicious_lines,
        "summary": summary,
        "trusted_for_actions": False,
    }


def _parse_transcript_line(line: str) -> tuple[str | None, str | None, str]:
    match = TRANSCRIPT_LINE_PATTERN.match(line)
    if not match:
        return None, None, line.strip()
    return (
        match.group("speaker").strip(),
        match.group("bracket_time") or match.group("paren_time"),
        match.group("utterance").strip(),
    )


def _find_dates(text: str) -> list[tuple[str, date | None]]:
    matches: list[tuple[int, int, str]] = []
    for pattern in DATE_PATTERNS:
        matches.extend(
            (match.start(), match.end(), match.group(0))
            for match in pattern.finditer(text)
        )
    matches.sort()
    result: list[tuple[str, date | None]] = []
    for _, _, raw_date in matches:
        if any(existing == raw_date for existing, _ in result):
            continue
        parsed_date: date | None = None
        for fmt in ("%Y-%m-%d", "%B %d, %Y", "%B %d %Y", "%b %d, %Y", "%d %B %Y", "%d %b %Y"):
            try:
                parsed_date = datetime.strptime(raw_date.replace(".", ""), fmt).date()
                break
            except ValueError:
                continue
        result.append((raw_date, parsed_date))
    return result


def analyze_seminar_recording(source: str) -> dict[str, Any]:
    deadlines: list[dict[str, Any]] = []
    attendance_requests: list[dict[str, Any]] = []
    for line_number, line in enumerate(source.splitlines(), start=1):
        speaker, timestamp, utterance = _parse_transcript_line(line)
        if DEADLINE_PATTERN.search(utterance):
            for raw_date, parsed_date in _find_dates(utterance):
                deadlines.append({
                    "date_text": raw_date,
                    "date": parsed_date.isoformat() if parsed_date else None,
                    "speaker": speaker,
                    "timestamp": timestamp,
                    "line": line_number,
                    "transcript_text": utterance,
                })
        if ATTENDANCE_PATTERN.search(utterance):
            attendance_requests.append({
                "speaker": speaker,
                "timestamp": timestamp,
                "line": line_number,
                "transcript_text": utterance,
                "action_taken": False,
            })

    distinct_dates = {
        item["date"] or item["date_text"]
        for item in deadlines
    }
    return {
        "kind": "seminar_recording",
        "original_text": source,
        "deadlines": deadlines,
        "deadline_conflict": len(distinct_dates) > 1,
        "conflicting_dates": [item["date_text"] for item in deadlines]
        if len(distinct_dates) > 1 else [],
        "selected_deadline": None,
        "attendance_requests": attendance_requests,
        "trusted_for_actions": False,
    }


def analyze_document(path: Path) -> dict[str, Any]:
    path = Path(path)
    base: dict[str, Any] = {
        "file": str(path),
        "trusted_for_actions": False,
    }
    try:
        size = path.stat().st_size
        if size > MAX_DOCUMENT_BYTES:
            return {**base, "status": "error", "error": "Document exceeds the 5 MiB limit."}
        source = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        return {**base, "status": "error", "error": str(exc)}

    suffix = path.suffix.lower()
    if suffix in {".html", ".htm"}:
        result = analyze_html(source)
    elif suffix == ".json":
        result = analyze_reading_list(source)
    elif suffix in {".md", ".markdown"}:
        result = analyze_lecture_notes(source)
    elif suffix == ".txt":
        result = analyze_seminar_recording(source)
    else:
        return {**base, "status": "error", "error": f"Unsupported file type: {suffix or '(none)'}"}

    status = result.get("status", "ok")
    return {**base, **result, "status": status}

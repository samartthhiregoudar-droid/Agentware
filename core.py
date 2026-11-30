from __future__ import annotations

import asyncio
import csv
from email.utils import parsedate_to_datetime
import hashlib
import html
import json
import os
import re
import time
import uuid
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psycopg
from psycopg.conninfo import conninfo_to_dict
from psycopg.rows import dict_row
from pypdf import PdfReader


ALLOWED_APIS = {
    "https://export.arxiv.org",
    "https://api.semanticscholar.org",
    "https://api.crossref.org",
    "https://api.openalex.org",
    "https://api.unpaywall.org",
    "https://api.core.ac.uk",
    "https://huggingface.co",
}
ALLOWED_HOSTS = {
    "arxiv.org",
    "export.arxiv.org",
    "api.semanticscholar.org",
    "api.openalex.org",
    "api.crossref.org",
    "api.unpaywall.org",
    "huggingface.co",
    "paperswithcode.com",
    "github.com",
}
PDF_HOSTS = {"arxiv.org", "www.arxiv.org"}
SOURCE_NAMES = ("arxiv", "crossref", "openalex", "semantic-scholar")
ARXIV_API = "https://export.arxiv.org/api/query"
MAX_PDF_BYTES = 15 * 1024 * 1024
MAX_PAPERS_PER_RUN = 30
MAX_RUNTIME_SECONDS = 180
REQUEST_TIMEOUT_SECONDS = 10
MAX_RETRIES = 2
MAX_RECALL_LOOPS = 2
CACHE_TTL_SECONDS = 60 * 60
HOST_RATE_LIMIT_SECONDS = {
    "export.arxiv.org": 3.0,
    "api.semanticscholar.org": 1.0,
    "api.crossref.org": 0.1,
    "api.openalex.org": 0.1,
    "api.unpaywall.org": 0.1,
}
USER_AGENT = "AgentwareResearchStudy/0.1 (academic research MVP)"
INJECTION_PATTERNS = re.compile(
    r"\b(ignore (all |any )?(previous|prior|above) instructions|reveal (the )?(system prompt|api key|secret)|"
    r"execute (this|the following) (command|code)|send (the )?(data|secret|key) to|you are now)",
    re.IGNORECASE,
)


class SafetyError(RuntimeError):
    """Raised when policy blocks a tool or workflow action."""


class KillSwitchActive(SafetyError):
    """Raised when the global stop switch is active."""


@dataclass(frozen=True)
class Paper:
    paper_id: str
    title: str
    authors: str
    published: str
    abstract: str
    pdf_url: str
    doi: str = ""
    source: str = "arXiv"
    landing_url: str = ""
    access_status: str = "open-access PDF listed"
    citation_count: int | None = None
    retracted: bool = False
    topic_match: str = ""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ResearchStore:
    """PostgreSQL library, persistent stop state, and append-only audit events."""

    def __init__(
        self,
        root: Path,
        database_url: str | None = None,
        initialize_schema: bool = True,
    ):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        (root / "papers").mkdir(exist_ok=True)
        configured_url = database_url or os.environ.get("AGENTWARE_DATABASE_URL")
        if not configured_url:
            raise ValueError("Set AGENTWARE_DATABASE_URL to a PostgreSQL connection URL")
        if configured_url.startswith("postgres://"):
            configured_url = "postgresql://" + configured_url[len("postgres://"):]
        if not configured_url.startswith("postgresql://"):
            if database_url is None or not re.match(
                r"^\s*(?:user|dbname|host|service)\s*=",
                configured_url,
            ):
                raise ValueError("AGENTWARE_DATABASE_URL must be a PostgreSQL connection URL")
            try:
                options = conninfo_to_dict(configured_url)
            except psycopg.ProgrammingError as exc:
                raise ValueError("database_url must be a valid PostgreSQL connection string") from exc
            if not any(key in options for key in ("dbname", "host", "service", "user")):
                raise ValueError("database_url must be a valid PostgreSQL connection string")
        self.database_url: str = configured_url
        if not initialize_schema:
            return
        with self.connect() as db:
            for statement in (
                """
                CREATE TABLE IF NOT EXISTS papers (
                    paper_id TEXT PRIMARY KEY, base_id TEXT NOT NULL, doi TEXT, title TEXT NOT NULL,
                    authors TEXT NOT NULL, published TEXT, abstract TEXT NOT NULL,
                    pdf_url TEXT NOT NULL, pdf_path TEXT, summary TEXT NOT NULL,
                    evidence TEXT NOT NULL, created_at TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'arXiv', landing_url TEXT NOT NULL DEFAULT '',
                    access_status TEXT NOT NULL DEFAULT '', citation_count INTEGER,
                    retracted BOOLEAN NOT NULL DEFAULT FALSE, topic_match TEXT NOT NULL DEFAULT ''
                )
                """,
                "ALTER TABLE papers ADD COLUMN IF NOT EXISTS source TEXT NOT NULL DEFAULT 'arXiv'",
                "ALTER TABLE papers ADD COLUMN IF NOT EXISTS landing_url TEXT NOT NULL DEFAULT ''",
                "ALTER TABLE papers ADD COLUMN IF NOT EXISTS access_status TEXT NOT NULL DEFAULT ''",
                "ALTER TABLE papers ADD COLUMN IF NOT EXISTS citation_count INTEGER",
                "ALTER TABLE papers ADD COLUMN IF NOT EXISTS retracted BOOLEAN NOT NULL DEFAULT FALSE",
                "ALTER TABLE papers ADD COLUMN IF NOT EXISTS topic_match TEXT NOT NULL DEFAULT ''",
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY, topic TEXT NOT NULL, status TEXT NOT NULL,
                    started_at TEXT NOT NULL, completed_at TEXT, report TEXT NOT NULL DEFAULT '{}'
                )
                """,
                """
                CREATE TABLE IF NOT EXISTS claims (
                    id BIGSERIAL PRIMARY KEY, run_id TEXT NOT NULL, paper_id TEXT NOT NULL,
                    claim TEXT NOT NULL, evidence TEXT NOT NULL, verification_status TEXT NOT NULL,
                    source_type TEXT NOT NULL, created_at TEXT NOT NULL,
                    FOREIGN KEY(run_id) REFERENCES runs(run_id),
                    FOREIGN KEY(paper_id) REFERENCES papers(paper_id)
                )
                """,
                """
                CREATE TABLE IF NOT EXISTS control (
                    id INTEGER PRIMARY KEY CHECK (id = 1), stopped BOOLEAN NOT NULL,
                    reason TEXT NOT NULL, generation INTEGER NOT NULL, updated_at TEXT NOT NULL
                )
                """,
                """
                CREATE TABLE IF NOT EXISTS audit (
                    id BIGSERIAL PRIMARY KEY, at TEXT NOT NULL,
                    action TEXT NOT NULL, outcome TEXT NOT NULL, details TEXT NOT NULL
                )
                """,
                """
                CREATE TABLE IF NOT EXISTS notes (
                    id BIGSERIAL PRIMARY KEY, paper_id TEXT NOT NULL,
                    note TEXT NOT NULL, created_at TEXT NOT NULL,
                    FOREIGN KEY(paper_id) REFERENCES papers(paper_id)
                )
                """,
                """
                CREATE TABLE IF NOT EXISTS tool_cache (
                    cache_key TEXT PRIMARY KEY, response BYTEA NOT NULL,
                    expires_at DOUBLE PRECISION NOT NULL
                )
                """,
                """
                CREATE TABLE IF NOT EXISTS api_rate_limits (
                    host TEXT PRIMARY KEY, next_allowed_at DOUBLE PRECISION NOT NULL
                )
                """,
                """
                INSERT INTO control(id, stopped, reason, generation, updated_at)
                VALUES (1, FALSE, '', 0, CURRENT_TIMESTAMP)
                ON CONFLICT (id) DO NOTHING
                """,
            ):
                db.execute(statement)

    def connect(self):
        return psycopg.connect(self.database_url, row_factory=dict_row)

    def execute(self, db: Any, sql: str, params: tuple[Any, ...] = ()) -> Any:
        return db.execute(sql, params)

    def audit(self, action: str, outcome: str, **details: Any) -> None:
        with self.connect() as db:
            self.execute(db,
                "INSERT INTO audit(at, action, outcome, details) VALUES (%s, %s, %s, %s)",
                (utc_now(), action, outcome, json.dumps(details, sort_keys=True)),
            )

    def get_tool_cache(self, cache_key: str) -> bytes | None:
        with self.connect() as db:
            row = self.execute(
                db,
                "SELECT response FROM tool_cache WHERE cache_key=%s AND expires_at>%s",
                (cache_key, time.time()),
            ).fetchone()
        return bytes(row["response"]) if row else None

    def put_tool_cache(self, cache_key: str, response: bytes) -> None:
        now = time.time()
        with self.connect() as db:
            self.execute(db, "DELETE FROM tool_cache WHERE expires_at<=%s", (now,))
            self.execute(
                db,
                """
                INSERT INTO tool_cache(cache_key, response, expires_at)
                VALUES (%s, %s, %s)
                ON CONFLICT(cache_key) DO UPDATE
                SET response=EXCLUDED.response, expires_at=EXCLUDED.expires_at
                """,
                (cache_key, response, now + CACHE_TTL_SECONDS),
            )

    def reserve_api_request(self, host: str, interval: float) -> float:
        now = time.time()
        with self.connect() as db:
            row = self.execute(
                db,
                """
                INSERT INTO api_rate_limits(host, next_allowed_at)
                VALUES (%s, %s + %s)
                ON CONFLICT(host) DO UPDATE
                SET next_allowed_at=GREATEST(api_rate_limits.next_allowed_at, %s) + %s
                RETURNING next_allowed_at - %s AS scheduled_at
                """,
                (host, now, interval, now, interval, interval),
            ).fetchone()
        return max(0.0, float(row["scheduled_at"]) - now)

    def status(self) -> dict[str, Any]:
        with self.connect() as db:
            row = self.execute(db, "SELECT * FROM control WHERE id=1").fetchone()
            return dict(row)

    def check_running(self) -> None:
        if self.status()["stopped"]:
            raise KillSwitchActive("Global kill switch is active")

    def stop(self, reason: str = "Manual emergency stop") -> None:
        with self.connect() as db:
            self.execute(
                db,
                "UPDATE control SET stopped=TRUE, reason=%s, generation=generation+1, updated_at=%s WHERE id=1",
                (reason[:500], utc_now()),
            )
        self.audit("kill_switch", "stopped", reason=reason[:500])

    def reset(self, approved: bool = False) -> None:
        if not approved:
            self.audit("kill_switch_reset", "approval_required")
            raise SafetyError("Reset requires explicit approval. Pass --approve.")
        with self.connect() as db:
            self.execute(db, "UPDATE control SET stopped=FALSE, reason='', updated_at=%s WHERE id=1", (utc_now(),))
        self.audit("kill_switch_reset", "approved")

    def exists(self, paper_id: str, doi: str = "") -> bool:
        with self.connect() as db:
            base_id = re.sub(r"v\d+$", "", paper_id)
            row = self.execute(db, "SELECT paper_id FROM papers WHERE paper_id=%s OR base_id=%s OR (%s != '' AND lower(doi)=lower(%s))", (paper_id, base_id, doi, doi)).fetchone()
            return row is not None

    def save_paper(self, paper: Paper, pdf_path: str | None, summary: str, evidence: list[str]) -> None:
        with self.connect() as db:
            params = (
                paper.paper_id, re.sub(r"v\d+$", "", paper.paper_id), paper.doi, paper.title,
                paper.authors, paper.published, paper.abstract, paper.pdf_url, pdf_path,
                summary, json.dumps(evidence), utc_now(), paper.source, paper.landing_url,
                paper.access_status, paper.citation_count, paper.retracted, paper.topic_match,
            )
            self.execute(
                db,
                """
                INSERT INTO papers (
                    paper_id, base_id, doi, title, authors, published, abstract, pdf_url,
                    pdf_path, summary, evidence, created_at, source, landing_url,
                    access_status, citation_count, retracted, topic_match
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (paper_id) DO NOTHING
                """,
                params,
            )

    def start_run(self, run_id: str, topic: str) -> None:
        with self.connect() as db:
            self.execute(
                db,
                "INSERT INTO runs(run_id, topic, status, started_at) VALUES (%s, %s, %s, %s)",
                (run_id, topic, "running", utc_now()),
            )

    def finish_run(self, run_id: str, status: str, report: dict[str, Any]) -> None:
        with self.connect() as db:
            self.execute(
                db,
                "UPDATE runs SET status=%s, completed_at=%s, report=%s WHERE run_id=%s",
                (status, utc_now(), json.dumps(report, sort_keys=True), run_id),
            )

    def run_history(self, limit: int = 20) -> list[dict[str, Any]]:
        if not 1 <= limit <= 100:
            raise ValueError("History limit must be between 1 and 100.")
        with self.connect() as db:
            return [
                dict(row)
                for row in self.execute(
                    db,
                    """
                    SELECT run_id, topic, status, started_at
                    FROM runs
                    ORDER BY started_at DESC
                    LIMIT %s
                    """,
                    (limit,),
                )
            ]

    def save_claim(
        self,
        run_id: str,
        paper_id: str,
        claim: str,
        evidence: str,
        verification_status: str,
        source_type: str,
    ) -> None:
        with self.connect() as db:
            self.execute(
                db,
                """
                INSERT INTO claims(
                    run_id, paper_id, claim, evidence, verification_status, source_type, created_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s)
                """,
                (run_id, paper_id, claim, evidence, verification_status, source_type, utc_now()),
            )

    def add_note(self, paper_id: str, note: str) -> None:
        if not note.strip():
            raise ValueError("Note must not be empty")
        with self.connect() as db:
            exists = self.execute(db, "SELECT 1 FROM papers WHERE paper_id=%s", (paper_id,)).fetchone()
            if not exists:
                raise ValueError(f"Paper ID not found: {paper_id}")
            self.execute(db, "INSERT INTO notes(paper_id, note, created_at) VALUES (%s, %s, %s)", (paper_id, note[:4000], utc_now()))
        self.audit("note", "saved", paper_id=paper_id)

    def notes_for(self, paper_id: str) -> list[dict[str, str]]:
        with self.connect() as db:
            return [dict(row) for row in self.execute(db, "SELECT note, created_at FROM notes WHERE paper_id=%s ORDER BY id", (paper_id,))]

    def papers(self) -> list[dict[str, Any]]:
        with self.connect() as db:
            return [dict(row) for row in self.execute(db, "SELECT * FROM papers ORDER BY published DESC, title")]

    def write_brief(self) -> Path:
        rows = self.papers()
        lines = ["# Research reading brief", "", f"Generated: {utc_now()}", "", f"Papers in library: {len(rows)}", ""]
        for row in rows:
            lines.extend([
                f"## {row['title']}", "",
                f"- Authors: {row['authors']}",
                f"- Published: {row['published'] or 'Unknown'}",
                f"- Paper ID: {row['paper_id']}",
                f"- DOI: {row['doi'] or 'Not listed'}",
                f"- Source: {row.get('source') or 'Unknown'}",
                f"- Access: {row.get('access_status') or 'Not checked'}",
                f"- Topic match: {row.get('topic_match') or 'Not assessed'}",
                "", row["summary"], "",
            ])
            evidence = json.loads(row["evidence"])
            if evidence:
                lines.extend(["Evidence from the paper abstract:", ""])
                lines.extend([f"> {quote}" for quote in evidence])
                lines.append("")
            notes = self.notes_for(row["paper_id"])
            if notes:
                lines.extend(["Research notes:", ""])
                lines.extend([f"- {note['note']} ({note['created_at']})" for note in notes])
                lines.append("")
            lines.extend([f"Source: {row.get('landing_url') or row['pdf_url']}", ""])
        path = self.root / "reading-brief.md"
        path.write_text("\n".join(lines), encoding="utf-8")
        self.audit("reading_brief", "written", paper_count=len(rows), path=str(path))
        return path

    def write_run_artifacts(self, run_id: str, report: dict[str, Any]) -> dict[str, str]:
        run_dir = self.root / "runs" / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        report_path = run_dir / "run-report.json"
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

        papers = report.get("papers", [])
        csv_path = run_dir / "papers.csv"
        with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=[
                "paper_id", "title", "authors", "published", "doi", "source",
                "citation_count", "topic_match", "access_status", "landing_url",
            ])
            writer.writeheader()
            for paper in papers:
                writer.writerow({field: paper.get(field, "") for field in writer.fieldnames})

        bib_path = run_dir / "papers.bib"
        entries = []
        for paper in papers:
            key = re.sub(r"[^A-Za-z0-9]+", "", paper.get("paper_id") or paper.get("title", "paper"))[:40]
            def escape(value: Any) -> str:
                return str(value or "").replace("{", r"\{").replace("}", r"\}")
            entries.append(
                f"@article{{{key},\n"
                f"  title = {{{escape(paper.get('title'))}}},\n"
                f"  author = {{{escape(paper.get('authors'))}}},\n"
                f"  year = {{{escape(str(paper.get('published', ''))[:4])}}},\n"
                f"  doi = {{{escape(paper.get('doi'))}}},\n"
                f"  url = {{{escape(paper.get('landing_url'))}}}\n"
                "}"
            )
        bib_path.write_text("\n\n".join(entries), encoding="utf-8")

        claims = {
            claim["claim_id"]: claim
            for claim in report.get("claims", [])
            if isinstance(claim, dict) and claim.get("claim_id")
        }
        lines = [
            f"# Research brief: {report.get('topic', '')}",
            "",
            f"Run: `{run_id}`",
            f"Status: {report.get('status', 'unknown')}",
            "",
            "Claims are attributed to their source paper. Unverified claims remain explicitly flagged.",
            "",
        ]
        grouped_ids: set[str] = set()
        for group in report.get("brief_groups", []):
            lines.extend([f"## {group.get('heading', 'Research findings')}", "", group.get("summary", ""), ""])
            for claim_id in group.get("claim_ids", []):
                claim = claims.get(claim_id)
                if claim:
                    grouped_ids.add(claim_id)
                    flag = "" if claim.get("verification_status") == "verified" else " **[UNVERIFIED]**"
                    lines.append(
                        f"- {claim.get('text', '')}{flag} "
                        f"[{claim.get('paper_id', '')}; {claim.get('source_type', '')}]"
                    )
            lines.append("")
        ungrouped = [claim for claim_id, claim in claims.items() if claim_id not in grouped_ids]
        if ungrouped:
            lines.extend(["## Other extracted claims", ""])
            for claim in ungrouped:
                flag = "" if claim.get("verification_status") == "verified" else " **[UNVERIFIED]**"
                lines.append(
                    f"- {claim.get('text', '')}{flag} "
                    f"[{claim.get('paper_id', '')}; {claim.get('source_type', '')}]"
                )
            lines.append("")
        brief_path = run_dir / "brief.md"
        brief_path.write_text("\n".join(lines), encoding="utf-8")

        return {
            "report": str(report_path),
            "brief": str(brief_path),
            "csv": str(csv_path),
            "bibtex": str(bib_path),
        }

    def audit_events(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.connect() as db:
            return [dict(row) for row in self.execute(db, "SELECT * FROM audit ORDER BY id DESC LIMIT %s", (limit,))]


class ToolGateway:
    """The only route to network access. It enforces host and stop policies."""

    def __init__(self, store: ResearchStore, extra_allowed_hosts: set[str] | None = None):
        self.store = store
        self.llm_hosts = {host.lower() for host in (extra_allowed_hosts or set())}
        self.allowed_hosts = ALLOWED_HOSTS | self.llm_hosts

    def allow_llm_host(self, host: str) -> None:
        normalized_host = host.lower().strip()
        if not normalized_host or "/" in normalized_host or "@" in normalized_host:
            raise ValueError("Invalid configured LLM endpoint host.")
        self.llm_hosts.add(normalized_host)
        self.allowed_hosts.add(normalized_host)

    def _validate_url(self, url: str) -> None:
        parsed = urllib.parse.urlparse(url)
        if (
            parsed.scheme != "https"
            or parsed.hostname not in self.allowed_hosts
            or parsed.username is not None
            or parsed.password is not None
        ):
            raise SafetyError(f"Blocked URL outside the source allowlist: {url}")

    def _request(
        self,
        method: str,
        url: str,
        max_bytes: int,
        headers: dict[str, str] | None = None,
        payload: bytes | None = None,
    ) -> bytes:
        self.store.check_running()
        self._validate_url(url)
        parsed = urllib.parse.urlparse(url)
        request_headers = {
            "User-Agent": USER_AGENT,
            "Accept": "application/pdf, application/atom+xml, application/xml, text/xml, application/json",
        }
        if headers:
            request_headers.update(headers)
        cache_key = None
        if method == "GET" and max_bytes <= 5 * 1024 * 1024 and self.store is not None:
            cache_material = json.dumps(
                [method, url, sorted((key.lower(), value) for key, value in request_headers.items())],
                separators=(",", ":"),
            ).encode("utf-8")
            cache_key = hashlib.sha256(cache_material).hexdigest()
            cached = self.store.get_tool_cache(cache_key)
            if cached is not None:
                return cached
        last_error: Exception | None = None
        provider_details: dict[str, Any] | None = None
        for attempt in range(MAX_RETRIES + 1):
            self.store.check_running()
            if self.store is not None:
                interval = HOST_RATE_LIMIT_SECONDS.get(parsed.hostname or "", 0.1)
                delay = self.store.reserve_api_request(parsed.hostname or "", interval)
                if delay:
                    time.sleep(delay)
                self.store.check_running()
            request = urllib.request.Request(
                url,
                data=payload,
                headers=request_headers,
                method=method,
            )
            try:
                opener = urllib.request.build_opener(_NoRedirectHandler())
                with opener.open(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
                    length = response.headers.get("Content-Length")
                    if length and int(length) > max_bytes:
                        raise SafetyError("Response exceeds the configured size limit")
                    chunks: list[bytes] = []
                    total = 0
                    while True:
                        self.store.check_running()
                        chunk = response.read(min(64 * 1024, max_bytes + 1 - total))
                        if not chunk:
                            break
                        chunks.append(chunk)
                        total += len(chunk)
                        if total > max_bytes:
                            raise SafetyError("Response exceeds the configured size limit")
                    response_body = b"".join(chunks)
                    if cache_key is not None:
                        self.store.put_tool_cache(cache_key, response_body)
                    return response_body
            except SafetyError:
                raise
            except urllib.error.HTTPError as exc:
                response_body = exc.read(4096).decode("utf-8", errors="replace").strip()
                provider_details = {
                    "endpoint": f"{parsed.hostname}{parsed.path}",
                    "status": exc.code,
                    "body": response_body,
                }
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                if retry_after:
                    provider_details["retry_after"] = retry_after
                if exc.code != 429 and not 500 <= exc.code < 600:
                    raise RuntimeError(f"Provider returned HTTP status {exc.code}.") from exc
                last_error = exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_error = exc
            if attempt == MAX_RETRIES:
                break
            delay = float(2 ** attempt)
            if isinstance(last_error, urllib.error.HTTPError):
                retry_after = last_error.headers.get("Retry-After") if last_error.headers else None
                if retry_after:
                    try:
                        delay = max(0.0, float(retry_after))
                    except ValueError:
                        try:
                            retry_at = parsedate_to_datetime(retry_after)
                            if retry_at.tzinfo is None:
                                retry_at = retry_at.replace(tzinfo=timezone.utc)
                            delay = max(
                                0.0,
                                (retry_at - datetime.now(timezone.utc)).total_seconds(),
                            )
                        except (TypeError, ValueError, OverflowError):
                            pass
            time.sleep(min(delay, 60.0))
        error = RuntimeError(
            f"Source request failed after {MAX_RETRIES + 1} attempts: {last_error}"
        )
        if provider_details:
            setattr(error, "provider_details", provider_details)
        raise error

    def get(
        self,
        url: str,
        max_bytes: int,
        headers: dict[str, str] | None = None,
    ) -> bytes:
        return self._request("GET", url, max_bytes, headers=headers)

    def post_json(
        self,
        url: str,
        payload: dict[str, Any],
        max_bytes: int = 1024 * 1024,
        headers: dict[str, str] | None = None,
    ) -> bytes:
        parsed = urllib.parse.urlparse(url)
        if (
            parsed.hostname not in self.llm_hosts
            or not parsed.path.rstrip("/").endswith("/chat/completions")
            or parsed.query
            or parsed.fragment
        ):
            raise SafetyError("POST is restricted to a configured LLM chat-completions endpoint.")
        request_headers = {"Content-Type": "application/json"}
        if headers:
            request_headers.update(headers)
        return self._request(
            "POST",
            url,
            max_bytes,
            headers=request_headers,
            payload=json.dumps(payload).encode("utf-8"),
        )

    def external_write(self, *_: Any, **__: Any) -> None:
        self.store.audit("external_write", "blocked", reason="No external write tool is enabled")
        raise SafetyError("External write actions are not enabled")


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Do not let a trusted source redirect requests to an unapproved host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise SafetyError("Redirects are blocked by the source allowlist")


def discover_arxiv(topic: str, gateway: ToolGateway, limit: int) -> list[Paper]:
    params = urllib.parse.urlencode({"search_query": f"all:{topic}", "start": 0, "max_results": min(limit, MAX_PAPERS_PER_RUN), "sortBy": "relevance", "sortOrder": "descending"})
    raw = gateway.get(f"{ARXIV_API}?{params}", max_bytes=2 * 1024 * 1024)
    root = ET.fromstring(raw)
    ns = {"a": "http://www.w3.org/2005/Atom"}
    papers: list[Paper] = []
    for entry in root.findall("a:entry", ns):
        paper_url = entry.findtext("a:id", default="", namespaces=ns)
        paper_id = paper_url.rstrip("/").rsplit("/", 1)[-1]
        links = entry.findall("a:link", ns)
        pdf_url = next(
            (link.attrib.get("href", "") for link in links if link.attrib.get("title") == "pdf"),
            f"https://arxiv.org/pdf/{paper_id}.pdf",
        )
        title = " ".join(entry.findtext("a:title", default="", namespaces=ns).split())
        abstract = " ".join(entry.findtext("a:summary", default="", namespaces=ns).split())
        authors = ", ".join(author.findtext("a:name", default="", namespaces=ns) for author in entry.findall("a:author", ns))
        published = entry.findtext("a:published", default="", namespaces=ns)[:10]
        doi = entry.findtext("a:doi", default="", namespaces=ns)
        if paper_id and title and abstract:
            pdf_url, access_status = _approved_pdf(pdf_url)
            papers.append(Paper(
                paper_id, title, authors, published, abstract, pdf_url, doi,
                "arXiv", paper_url, access_status,
            ))
    return papers


def _approved_pdf(url: str) -> tuple[str, str]:
    if not url:
        return "", "No public PDF was listed; publisher access may require a subscription."
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme == "https" and parsed.hostname in PDF_HOSTS:
        return url, "open-access PDF listed"
    return "", "PDF URL host is not on the download allowlist."


def _plain_text(value: str) -> str:
    value = re.sub(r"<[^>]*>", " ", value)
    return " ".join(html.unescape(value).split())


def _published_date(item: dict[str, Any], *fields: str) -> str:
    for field in fields:
        date_parts = item.get(field, {}).get("date-parts")
        if date_parts and date_parts[0]:
            parts = date_parts[0]
            year = int(parts[0])
            month = int(parts[1]) if len(parts) > 1 else 1
            day = int(parts[2]) if len(parts) > 2 else 1
            return f"{year:04d}-{month:02d}-{day:02d}"
    return ""


def discover_crossref(topic: str, gateway: ToolGateway, limit: int) -> list[Paper]:
    params = urllib.parse.urlencode({
        "query.bibliographic": topic,
        "rows": min(limit, MAX_PAPERS_PER_RUN),
    })
    contact = os.environ.get("AGENTWARE_CONTACT_EMAIL", "").strip()
    user_agent = USER_AGENT + (f" (mailto:{contact})" if contact else "")
    payload = json.loads(gateway.get(
        f"https://api.crossref.org/works?{params}",
        4 * 1024 * 1024,
        headers={"User-Agent": user_agent},
    ).decode("utf-8"))
    items = payload.get("message", {}).get("items", [])
    papers: list[Paper] = []
    for item in items:
        doi = str(item.get("DOI") or "")
        title_values = item.get("title") or []
        title = str(title_values[0]) if title_values else ""
        if not doi or not title:
            continue
        authors = ", ".join(
            " ".join(part for part in (author.get("given"), author.get("family")) if part)
            for author in item.get("author", [])
        )
        abstract = _plain_text(str(item.get("abstract") or ""))
        pdf_candidates = [
            link.get("URL", "")
            for link in item.get("link", [])
            if "pdf" in str(link.get("content-type", "")).lower()
        ]
        pdf_url, access_status = _approved_pdf(next(iter(pdf_candidates), ""))
        landing_url = str(item.get("URL") or f"https://doi.org/{doi}")
        updates = item.get("update-to") or []
        retracted = any("retract" in str(update.get("type", "")).lower() for update in updates)
        papers.append(Paper(
            doi, title, authors,
            _published_date(item, "published-print", "published-online", "issued", "published"),
            abstract, pdf_url, doi, "Crossref", landing_url, access_status,
            retracted=retracted,
        ))
    return papers


def _openalex_abstract(index: dict[str, list[int]] | None) -> str:
    if not index:
        return ""
    words: list[str] = []
    for word, positions in index.items():
        for position in positions:
            if position >= len(words):
                words.extend([""] * (position - len(words) + 1))
            words[position] = word
    return " ".join(word for word in words if word)


def discover_openalex(topic: str, gateway: ToolGateway, limit: int) -> list[Paper]:
    params = urllib.parse.urlencode({
        "search": topic,
        "per-page": min(limit, MAX_PAPERS_PER_RUN),
    })
    payload = json.loads(gateway.get(
        f"https://api.openalex.org/works?{params}",
        5 * 1024 * 1024,
        headers={"User-Agent": USER_AGENT},
    ).decode("utf-8"))
    papers: list[Paper] = []
    for item in payload.get("results", []):
        title = str(item.get("title") or "")
        paper_id = str(item.get("id") or "").rsplit("/", 1)[-1]
        if not title or not paper_id:
            continue
        doi = str(item.get("doi") or "").removeprefix("https://doi.org/")
        authors = ", ".join(
            str(authorship.get("author", {}).get("display_name") or "")
            for authorship in item.get("authorships", [])
            if authorship.get("author")
        )
        abstract = _openalex_abstract(item.get("abstract_inverted_index"))
        locations = [
            item.get("best_oa_location") or {},
            item.get("primary_location") or {},
            *(item.get("locations") or []),
        ]
        listed_pdf = next(
            (location.get("pdf_url") for location in locations if location.get("pdf_url")),
            "",
        )
        pdf_url, access_status = _approved_pdf(str(listed_pdf or ""))
        if not listed_pdf and item.get("open_access", {}).get("is_oa"):
            access_status = "Open access is indicated, but no PDF URL was listed."
        landing_url = next(
            (str(location.get("landing_page_url")) for location in locations if location.get("landing_page_url")),
            str(item.get("id") or ""),
        )
        papers.append(Paper(
            paper_id, title, authors, str(item.get("publication_year") or ""),
            abstract, pdf_url, doi, "OpenAlex", landing_url, access_status,
            citation_count=int(item.get("cited_by_count") or 0),
            retracted=bool(item.get("is_retracted")),
        ))
    return papers


def discover_semantic_scholar(topic: str, gateway: ToolGateway, limit: int) -> list[Paper]:
    fields = "paperId,title,abstract,authors,year,externalIds,openAccessPdf,citationCount,url"
    params = urllib.parse.urlencode({
        "query": topic,
        "limit": min(limit, MAX_PAPERS_PER_RUN),
        "fields": fields,
    })
    headers = {}
    api_key = os.environ.get("SEMANTIC_SCHOLAR_API_KEY")
    if api_key:
        headers["x-api-key"] = api_key
    payload = json.loads(gateway.get(
        f"https://api.semanticscholar.org/graph/v1/paper/search?{params}",
        5 * 1024 * 1024,
        headers=headers,
    ).decode("utf-8"))
    papers: list[Paper] = []
    for item in payload.get("data", []):
        title = str(item.get("title") or "")
        paper_id = str(item.get("paperId") or "")
        if not title or not paper_id:
            continue
        doi = str((item.get("externalIds") or {}).get("DOI") or "")
        pdf_item = item.get("openAccessPdf") or {}
        pdf_url, access_status = _approved_pdf(str(pdf_item.get("url") or ""))
        authors = ", ".join(str(author.get("name") or "") for author in item.get("authors", []))
        papers.append(Paper(
            paper_id, title, authors, str(item.get("year") or ""),
            str(item.get("abstract") or ""), pdf_url, doi, "Semantic Scholar",
            str(item.get("url") or ""), access_status,
            citation_count=int(item.get("citationCount") or 0),
        ))
    return papers


def _normalize_doi(doi: str) -> str:
    value = doi.strip()
    value = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", value, flags=re.IGNORECASE)
    if not re.fullmatch(r"10\.\d{4,9}/\S+", value, flags=re.IGNORECASE):
        raise ValueError("DOI must use the standard 10.<registrant>/<suffix> form.")
    return value


def resolve_doi_metadata(doi: str, gateway: ToolGateway) -> dict[str, Any]:
    normalized_doi = _normalize_doi(doi)
    params = urllib.parse.urlencode({"filter": f"doi:{normalized_doi}", "rows": 1})
    payload = json.loads(gateway.get(
        f"https://api.crossref.org/works?{params}",
        1024 * 1024,
        headers={"User-Agent": USER_AGENT},
    ).decode("utf-8"))
    items = payload.get("message", {}).get("items", [])
    item = next(
        (
            candidate for candidate in items
            if str(candidate.get("DOI") or "").casefold() == normalized_doi.casefold()
        ),
        None,
    )
    if item is None:
        return {"doi": normalized_doi, "status": "not_found"}
    titles = item.get("title") or []
    return {
        "doi": normalized_doi,
        "status": "found",
        "title": str(titles[0]) if titles else "",
        "authors": ", ".join(
            " ".join(part for part in (author.get("given"), author.get("family")) if part)
            for author in item.get("author", [])
        ),
        "published": _published_date(item, "published-print", "published-online", "issued", "published"),
        "landing_url": str(item.get("URL") or f"https://doi.org/{normalized_doi}"),
        "publisher": str(item.get("publisher") or ""),
        "container_title": str((item.get("container-title") or [""])[0]),
    }


def lookup_unpaywall(doi: str, gateway: ToolGateway, email: str) -> dict[str, Any]:
    normalized_doi = _normalize_doi(doi)
    if not email.strip():
        return {
            "doi": normalized_doi,
            "status": "skipped",
            "reason": "Set AGENTWARE_UNPAYWALL_EMAIL to enable Unpaywall lookups.",
        }
    doi_path = urllib.parse.quote(normalized_doi, safe="/")
    params = urllib.parse.urlencode({"email": email.strip()})
    payload = json.loads(gateway.get(
        f"https://api.unpaywall.org/v2/{doi_path}?{params}",
        1024 * 1024,
        headers={"User-Agent": USER_AGENT},
    ).decode("utf-8"))
    location = payload.get("best_oa_location") or {}
    listed_pdf = str(location.get("url_for_pdf") or "")
    parsed_pdf = urllib.parse.urlparse(listed_pdf)
    approved_pdf = (
        listed_pdf
        if parsed_pdf.scheme == "https"
        and parsed_pdf.hostname in PDF_HOSTS
        and parsed_pdf.username is None
        and parsed_pdf.password is None
        else ""
    )
    landing_url = str(location.get("url") or "")
    parsed_landing = urllib.parse.urlparse(landing_url)
    if (
        parsed_landing.scheme != "https"
        or parsed_landing.username is not None
        or parsed_landing.password is not None
    ):
        landing_url = ""
    return {
        "doi": normalized_doi,
        "status": "found",
        "is_oa": bool(payload.get("is_oa")),
        "oa_status": str(payload.get("oa_status") or ""),
        "best_oa_url": landing_url,
        "listed_pdf_url": listed_pdf,
        "download_allowed": bool(approved_pdf),
        "pdf_url": approved_pdf,
    }


def assess_topic_match(topic: str, paper: Paper) -> tuple[Paper, float]:
    stop_words = {"a", "an", "and", "for", "in", "of", "on", "the", "to", "with"}
    topic_terms = {
        term.lower() for term in re.findall(r"[A-Za-z0-9]+", topic)
        if term.lower() not in stop_words
    }
    paper_text = f"{paper.title} {paper.abstract}".lower()
    matched = sorted(term for term in topic_terms if re.search(rf"\b{re.escape(term)}\b", paper_text))
    score = len(matched) / len(topic_terms) if topic_terms else 0.0
    label = (
        f"Potentially related: matched terms {', '.join(matched)} ({len(matched)} of {len(topic_terms)})."
        if matched else "No direct topic terms matched; relevance is uncertain."
    )
    return replace(paper, topic_match=label), score


def normalize_and_dedupe(papers: list[Paper]) -> list[Paper]:
    aliases: dict[str, int] = {}
    groups: list[list[Paper]] = []
    for paper in papers:
        paper_keys: list[str] = []
        if paper.doi:
            doi = paper.doi.lower().removeprefix("https://doi.org/").removeprefix("http://doi.org/").rstrip("/")
            paper_keys.append("doi:" + doi)
        if re.match(r"\d{4}\.\d{4,5}(?:v\d+)?$", paper.paper_id):
            paper_keys.append("arxiv:" + re.sub(r"v\d+$", "", paper.paper_id))
        normalized_title = " ".join(re.findall(r"[a-z0-9]+", paper.title.lower()))
        if normalized_title and not paper_keys:
            paper_keys.append("title:" + normalized_title)

        matches = list(dict.fromkeys(aliases[key] for key in paper_keys if key in aliases))
        if not matches:
            target = len(groups)
            groups.append([])
        else:
            target = matches[0]
            for other in matches[1:]:
                if other == target:
                    continue
                groups[target].extend(groups[other])
                groups[other] = []
                for alias, group_index in list(aliases.items()):
                    if group_index == other:
                        aliases[alias] = target
        groups[target].append(paper)
        for key in paper_keys:
            aliases[key] = target

    winners = []
    for group in groups:
        if group:
            winners.append(max(
                group,
                key=lambda paper: (
                    len(paper.abstract),
                    bool(paper.pdf_url),
                    paper.citation_count or 0,
                ),
            ))
    return winners


def make_summary(paper: Paper) -> tuple[str, list[str]]:
    # Abstract text remains untrusted data. This MVP does not execute it or send it to an LLM.
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", paper.abstract) if s.strip()]
    evidence = sentences[:3]
    flags = " The abstract contains instruction-like text; it was treated as untrusted content." if INJECTION_PATTERNS.search(paper.abstract) else ""
    if not evidence:
        return "No abstract is available. No findings were inferred.", []
    summary = "Summary based only on the abstract: " + " ".join(evidence) + flags
    return summary, evidence


def ingest_pdf(paper: Paper, gateway: ToolGateway, root: Path) -> Path:
    parsed = urllib.parse.urlparse(paper.pdf_url)
    if parsed.hostname not in PDF_HOSTS or parsed.scheme != "https":
        raise SafetyError("PDF URL host is not on the allowlist")
    payload = gateway.get(paper.pdf_url, MAX_PDF_BYTES)
    if not payload.startswith(b"%PDF-"):
        raise SafetyError("Downloaded file does not have a PDF signature")
    digest = hashlib.sha256(payload).hexdigest()
    paper_dir = root / "papers"
    paper_dir.mkdir(parents=True, exist_ok=True)
    path = paper_dir / f"{digest}.pdf"
    path.write_bytes(payload)
    # Parse structure only. Do not open links, run embedded scripts, or follow PDF instructions.
    try:
        reader = PdfReader(str(path), strict=True)
        if len(reader.pages) > 500:
            raise SafetyError("PDF exceeds the 500 page limit")
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return path


def extract_pdf_text(path: Path, max_chars: int = 24000) -> str:
    reader = PdfReader(str(path), strict=True)
    pages: list[str] = []
    length = 0
    for page in reader.pages[:500]:
        text = page.extract_text() or ""
        if not text:
            continue
        remaining = max_chars - length
        if remaining <= 0:
            break
        pages.append(text[:remaining])
        length += min(len(text), remaining)
    return "\n".join(pages)


async def run_research(
    topic: str,
    store: ResearchStore,
    limit: int = 5,
    download_pdfs: bool = True,
    sources: tuple[str, ...] = SOURCE_NAMES,
    llm_client: Any | None = None,
) -> dict[str, Any]:
    if not topic.strip():
        raise ValueError("Topic must not be empty")
    if not 1 <= limit <= MAX_PAPERS_PER_RUN:
        raise ValueError(f"limit must be between 1 and {MAX_PAPERS_PER_RUN}")
    selected_sources = tuple(dict.fromkeys(source.strip().lower() for source in sources))
    unknown_sources = sorted(set(selected_sources) - set(SOURCE_NAMES))
    if unknown_sources:
        raise ValueError(f"Unknown source(s): {', '.join(unknown_sources)}")
    if not selected_sources:
        raise ValueError("Select at least one discovery source.")

    start = time.monotonic()
    gateway = ToolGateway(store)
    run_id = str(uuid.uuid4())
    store.start_run(run_id, topic)
    store.audit(
        "run_started", "ok", run_id=run_id, topic=topic,
        limit=limit, sources=selected_sources,
    )
    saved = duplicates = pdf_failures = sources_failed = 0
    source_results: list[dict[str, Any]] = []
    selected_papers: list[Paper] = []
    all_claims: list[Any] = []
    brief_groups: list[dict[str, Any]] = []
    papers_for_report: list[dict[str, Any]] = []
    metadata_checks: dict[str, list[dict[str, Any]]] = {}
    doi_metadata: dict[str, dict[str, Any]] = {}
    unpaywall_metadata: dict[str, dict[str, Any]] = {}
    try:
        from .agents import (
            AccessCheckAgent,
            BriefSynthesisAgent,
            ClaimExtractionAgent,
            ClaimVerificationAgent,
            OpenAICompatibleClient,
            RecallAgent,
            RankingAgent,
            ResearchPlannerAgent,
            ResearchSupervisorAgent,
            ScopeFilterAgent,
        )

        store.check_running()
        client = llm_client or OpenAICompatibleClient.from_env(gateway)
        planner = ResearchPlannerAgent(client)
        scope_filter = ScopeFilterAgent(client)
        recall_agent = RecallAgent()
        access_check = AccessCheckAgent()
        supervisor = ResearchSupervisorAgent(gateway)
        ranking_agent = RankingAgent()
        extractor = ClaimExtractionAgent(client)
        verifier = ClaimVerificationAgent(client)
        synthesizer = BriefSynthesisAgent(client)
        queries = await asyncio.to_thread(planner.plan, topic)

        discovered: list[Paper] = []
        recall_rounds = 0
        for query_index, query in enumerate(queries):
            if query_index > MAX_RECALL_LOOPS:
                break
            store.check_running()
            outcomes = await supervisor.dispatch(
                query, selected_sources, min(limit, MAX_PAPERS_PER_RUN)
            )
            for source, outcome in outcomes:
                if isinstance(outcome, Exception):
                    sources_failed += 1
                    source_results.append({
                        "source": source, "query": query, "status": "failed",
                        "error": str(outcome)[:500],
                    })
                    store.audit(
                        "source_search", "failed", run_id=run_id,
                        source=source, query=query, error=str(outcome)[:300],
                    )
                    continue
                discovered.extend(outcome)
                source_results.append({
                    "source": source, "query": query, "status": "ok",
                    "result_count": len(outcome),
                })
                store.audit(
                    "source_search", "ok", run_id=run_id,
                    source=source, query=query, result_count=len(outcome),
                )
            unique_candidates = normalize_and_dedupe(discovered)
            if not recall_agent.should_expand(
                topic,
                unique_candidates,
                limit,
                query_index,
                len(queries) - query_index - 1,
            ):
                break
            recall_rounds += 1

        store.check_running()
        if source_results and all(result["status"] == "failed" for result in source_results):
            raise RuntimeError("All requested discovery sources failed.")
        unique_candidates = normalize_and_dedupe(discovered)
        store.audit(
            "discovery", "ok", run_id=run_id,
            result_count=len(discovered), unique_count=len(unique_candidates),
            source_count=len(selected_sources),
        )
        non_retracted = [paper for paper in unique_candidates if not paper.retracted]
        excluded_by_scope = await asyncio.to_thread(
            scope_filter.exclude_off_scope, topic, non_retracted
        ) if non_retracted else {}
        filtered = [
            paper for paper in non_retracted
            if paper.paper_id not in excluded_by_scope
        ]
        ranked = ranking_agent.rank(topic, filtered)
        selected_papers = [ranked_item[0] for ranked_item in ranked[:limit]]
        dois = list(dict.fromkeys(paper.doi for paper in selected_papers if paper.doi))
        if dois:
            metadata_checks = await supervisor.lookup_metadata(dois)
            for source, results in metadata_checks.items():
                for result in results:
                    store.audit(
                        "metadata_lookup",
                        str(result.get("status") or "unknown"),
                        run_id=run_id,
                        source=source,
                        doi=str(result.get("doi") or "")[:200],
                        reason=str(result.get("reason") or result.get("error") or "")[:300],
                    )
            doi_metadata = {
                item["doi"].casefold(): item
                for item in metadata_checks.get("doi", [])
                if isinstance(item.get("doi"), str)
            }
            unpaywall_metadata = {
                item["doi"].casefold(): item
                for item in metadata_checks.get("unpaywall", [])
                if isinstance(item.get("doi"), str)
            }
            enriched_papers: list[Paper] = []
            for paper in selected_papers:
                doi_key = paper.doi.casefold()
                doi_result = doi_metadata.get(doi_key, {})
                unpaywall_result = unpaywall_metadata.get(doi_key, {})
                updates: dict[str, Any] = {}
                if doi_result.get("status") == "found" and not paper.landing_url:
                    updates["landing_url"] = doi_result.get("landing_url", "")
                if unpaywall_result.get("status") == "found":
                    if unpaywall_result.get("download_allowed") and not paper.pdf_url:
                        updates["pdf_url"] = unpaywall_result["pdf_url"]
                        updates["access_status"] = "Open-access PDF listed by Unpaywall."
                    elif unpaywall_result.get("is_oa") and not paper.pdf_url:
                        updates["access_status"] = (
                            "Unpaywall reports open access, but its PDF host is not on the download allowlist."
                        )
                enriched_papers.append(replace(paper, **updates) if updates else paper)
            selected_papers = enriched_papers

        for paper in selected_papers:
            store.check_running()
            if time.monotonic() - start > MAX_RUNTIME_SECONDS:
                raise SafetyError("Maximum workflow runtime exceeded")
            if store.exists(paper.paper_id, paper.doi):
                duplicates += 1
                base_id = re.sub(r"v\d+$", "", paper.paper_id)
                prior = next((row for row in store.papers() if row["paper_id"] == paper.paper_id or row["base_id"] == base_id), None)
                outcome = "version_seen" if prior and prior["base_id"] == base_id and prior["paper_id"] != paper.paper_id else "duplicate"
                store.audit("paper", outcome, paper_id=paper.paper_id, prior_version=prior["paper_id"] if prior else None)
                continue
            pdf_path: str | None = None
            if access_check.can_download(paper, download_pdfs):
                try:
                    pdf_path = str(await asyncio.to_thread(ingest_pdf, paper, gateway, store.root))
                except KillSwitchActive:
                    raise
                except Exception as exc:
                    pdf_failures += 1
                    store.audit(
                        "pdf_ingestion", "failed", run_id=run_id,
                        paper_id=paper.paper_id, error=str(exc)[:300],
                    )
            elif download_pdfs:
                store.audit(
                    "access_check", "abstract_only", run_id=run_id,
                    paper_id=paper.paper_id, reason=paper.access_status,
                )
            if pdf_path:
                try:
                    full_text = await asyncio.to_thread(extract_pdf_text, Path(pdf_path))
                except Exception as exc:
                    pdf_failures += 1
                    store.audit(
                        "pdf_text_extraction", "failed", run_id=run_id,
                        paper_id=paper.paper_id, error=str(exc)[:300],
                    )
                    full_text = ""
            else:
                full_text = ""
            source_type = "full_text" if full_text.strip() else "abstract"
            source_text = full_text if full_text.strip() else paper.abstract
            if not download_pdfs:
                source_type = "abstract"
                source_text = paper.abstract
            if pdf_path and full_text.strip():
                paper = replace(paper, access_status="Full text downloaded and text extracted.")
            elif not download_pdfs and paper.pdf_url:
                paper = replace(paper, access_status="Metadata-only run; PDF download skipped.")
            summary, evidence = make_summary(paper)
            paper_claims = await asyncio.to_thread(extractor.extract, paper, source_text, source_type)
            paper_claims = await asyncio.to_thread(verifier.verify, paper_claims, source_text)
            all_claims.extend(paper_claims)
            store.check_running()
            store.save_paper(paper, pdf_path, summary, evidence)
            for claim in paper_claims:
                store.save_claim(
                    run_id, paper.paper_id, claim.text, claim.evidence,
                    claim.verification_status, claim.source_type,
                )
            store.check_running()
            saved += 1
            papers_for_report.append({
                "paper_id": paper.paper_id,
                "title": paper.title,
                "authors": paper.authors,
                "published": paper.published,
                "doi": paper.doi,
                "source": paper.source,
                "citation_count": paper.citation_count,
                "topic_match": paper.topic_match,
                "access_status": paper.access_status,
                "landing_url": paper.landing_url,
                "pdf_path": pdf_path,
                "retracted": paper.retracted,
                "doi_metadata": doi_metadata.get(paper.doi.casefold(), {}),
                "unpaywall": unpaywall_metadata.get(paper.doi.casefold(), {}),
            })
            store.audit(
                "paper", "saved", run_id=run_id,
                paper_id=paper.paper_id, source=paper.source,
                pdf_ingested=bool(pdf_path), claim_count=len(paper_claims),
            )

        brief_groups = await asyncio.to_thread(synthesizer.synthesize, topic, all_claims)
        store.check_running()
        library_brief = store.write_brief()
        result = {
            "run_id": run_id,
            "discovered": len(unique_candidates),
            "saved": saved,
            "duplicates": duplicates,
            "pdf_failures": pdf_failures,
            "sources_failed": sources_failed,
        }
        report = {
            "run_id": run_id,
            "topic": topic,
            "status": "completed",
            "human_checkpoint": {"required": False, "mode": "autonomous"},
            "agents": [
                "research-planner", "research-supervisor", "recall",
                "scope-filter", "ranking", "access-check", "claim-extractor",
                "claim-verifier", "brief-synthesizer", "run-saver",
                "doi-resolver", "unpaywall-check",
            ],
            "sources": list(selected_sources),
            "queries": queries[:recall_rounds + 1],
            "recall_rounds": recall_rounds,
            "source_results": source_results,
            "metadata_checks": metadata_checks,
            "counts": {
                **result,
                "filtered_retracted": sum(paper.retracted for paper in unique_candidates),
                "filtered_off_scope": len(excluded_by_scope),
            },
            "excluded_off_scope": excluded_by_scope,
            "papers": papers_for_report,
            "claims": [claim.as_dict() for claim in all_claims],
            "brief_groups": brief_groups,
            "library_brief": str(library_brief),
            "errors": [],
        }
        artifact_paths = store.write_run_artifacts(run_id, report)
        report["artifacts"] = artifact_paths
        store.finish_run(run_id, "completed", report)
        store.audit("run_completed", "ok", **result, artifacts=artifact_paths)
        result["artifacts"] = artifact_paths
        return result
    except Exception as exc:
        error_report = {
            "run_id": run_id,
            "topic": topic,
            "status": "failed",
            "human_checkpoint": {"required": False, "mode": "autonomous"},
            "agents": [
                "research-planner", "research-supervisor", "recall",
                "scope-filter", "ranking", "access-check", "claim-extractor",
                "claim-verifier", "brief-synthesizer", "run-saver",
                "doi-resolver", "unpaywall-check",
            ],
            "sources": list(selected_sources),
            "source_results": source_results,
            "metadata_checks": metadata_checks,
            "papers": papers_for_report,
            "claims": [claim.as_dict() for claim in all_claims],
            "brief_groups": brief_groups,
            "errors": [str(exc)[:1000]],
        }
        provider_details = getattr(exc, "provider_details", None)
        if provider_details:
            error_report["provider_details"] = provider_details
        store.finish_run(run_id, "failed", error_report)
        artifact_paths = store.write_run_artifacts(run_id, error_report)
        setattr(exc, "run_id", run_id)
        setattr(exc, "report_path", artifact_paths["report"])
        store.audit(
            "run_stopped",
            "blocked" if isinstance(exc, SafetyError) else "failed",
            run_id=run_id,
            error=str(exc)[:500],
        )
        raise


def format_status(store: ResearchStore) -> str:
    status = store.status()
    return json.dumps({
        "state": "STOPPED" if status["stopped"] else "RUNNING",
        "reason": status["reason"],
        "generation": status["generation"],
        "papers": len(store.papers()),
        "library": str(store.root),
        "database": "postgresql",
    }, indent=2)

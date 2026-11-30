from __future__ import annotations

import argparse
import asyncio
from contextlib import contextmanager
from itertools import cycle
import json
import os
from pathlib import Path
import sys
from threading import Event, Thread

import psycopg

from .core import SOURCE_NAMES, ResearchStore, SafetyError, format_status, run_research
from .document_analysis import analyze_document


def default_data_dir() -> Path:
    return Path(os.environ.get("AGENTWARE_DATA_DIR", "./data"))


@contextmanager
def spinner(message: str):
    if not sys.stderr.isatty():
        yield
        return

    stop = Event()

    def animate() -> None:
        for frame in cycle("|/-\\"):
            sys.stderr.write(f"\r{frame} {message}")
            sys.stderr.flush()
            if stop.wait(0.1):
                break

    thread = Thread(target=animate, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
        sys.stderr.write(f"\r{' ' * (len(message) + 2)}\r")
        sys.stderr.flush()


def run_repl(
    store: ResearchStore,
    limit: int = 5,
    download_pdfs: bool = True,
    sources: tuple[str, ...] = SOURCE_NAMES,
    input_fn=None,
    output_fn=None,
) -> None:
    read = input_fn or input
    write = output_fn or print
    write("Agentware Research")
    write("A research-focused terminal assistant. Research runs are saved in PostgreSQL.")
    write("Enter a topic to start a run. Use /help for commands; /quit or Ctrl+C exits.")
    write("Each topic starts a new research run. Use /history to see previous runs.")

    while True:
        try:
            line = read("you> ").strip()
        except EOFError:
            write("Goodbye.")
            return
        except KeyboardInterrupt:
            write("\nGoodbye.")
            return
        if not line:
            continue

        command = ""
        argument = line
        if line.startswith("/"):
            command, _, argument = line[1:].partition(" ")
            command = command.casefold()
            argument = argument.strip()
            if command in {"quit", "exit"}:
                write("Goodbye.")
                return
            if command == "help":
                write(
                    "Commands:\n"
                    "  /run <topic>       Research a topic (plain text also starts a run)\n"
                    "  /history [limit]   Show recent runs saved in PostgreSQL\n"
                    "  /status            Show library and kill-switch status\n"
                    "  /brief             Regenerate the library reading brief\n"
                    "  /audit [limit]     Show recent audit events\n"
                    "  /note <id> <text>  Add a note to a saved paper\n"
                    "  /stop [reason]     Stop new research requests\n"
                    "  /quit              Exit the interactive CLI"
                )
                continue
            if command == "run":
                line = argument
            elif command == "history":
                try:
                    history_limit = int(argument) if argument else 20
                    runs = store.run_history(history_limit)
                    if not runs:
                        write("No research runs yet.")
                    else:
                        for item in runs:
                            write(
                                f"{item['started_at']}  {item['status']:<9} "
                                f"{item['run_id'][:8]}  {item['topic']}"
                            )
                except (RuntimeError, ValueError, psycopg.Error) as exc:
                    write(f"Error: {exc}")
                continue
            elif command == "status":
                try:
                    write(format_status(store))
                except (RuntimeError, ValueError, psycopg.Error) as exc:
                    write(f"Error: {exc}")
                continue
            elif command == "brief":
                try:
                    write(f"Reading brief updated: {store.write_brief()}")
                except (RuntimeError, ValueError, psycopg.Error) as exc:
                    write(f"Error: {exc}")
                continue
            elif command == "audit":
                try:
                    audit_limit = int(argument) if argument else 30
                    write(json.dumps(store.audit_events(audit_limit), indent=2))
                except (RuntimeError, ValueError, psycopg.Error) as exc:
                    write(f"Error: {exc}")
                continue
            elif command == "note":
                paper_id, separator, note_text = argument.partition(" ")
                if not separator or not paper_id or not note_text.strip():
                    write("Usage: /note <paper-id> <text>")
                    continue
                try:
                    store.add_note(paper_id, note_text.strip())
                    write("Note saved.")
                except (RuntimeError, ValueError, psycopg.Error) as exc:
                    write(f"Error: {exc}")
                continue
            elif command == "stop":
                try:
                    store.stop(argument or "Manual emergency stop")
                    write("STOPPED. New tool calls are blocked.")
                except (RuntimeError, ValueError, psycopg.Error) as exc:
                    write(f"Error: {exc}")
                continue
            else:
                write(f"Unknown command: /{command}. Type /help for available commands.")
                continue

        topic = line.strip()
        if not topic:
            write("Enter a research topic after /run.")
            continue
        try:
            with spinner(f"Researching: {topic}"):
                result = asyncio.run(run_research(
                    topic,
                    store,
                    limit,
                    download_pdfs,
                    sources=sources,
                ))
            write(
                f"Completed: {result['saved']} saved, {result['discovered']} discovered, "
                f"{result['duplicates']} duplicates, {result['pdf_failures']} PDF failures."
            )
            write(f"Run ID: {result['run_id']}")
            write("Artifacts:")
            for name, path in result["artifacts"].items():
                write(f"  {name}: {path}")
        except (SafetyError, RuntimeError, ValueError, psycopg.Error) as exc:
            run_id = getattr(exc, "run_id", None)
            report_path = getattr(exc, "report_path", None)
            context = f" (run {run_id}; report: {report_path})" if run_id and report_path else ""
            write(f"Error: {exc}{context}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="agentware", description="Agentware Research & Study agent")
    parser.add_argument("--data-dir", type=Path, default=default_data_dir())
    commands = parser.add_subparsers(dest="command")
    run = commands.add_parser("run", help="Discover, ingest, and summarize academic papers")
    run.add_argument("topic")
    run.add_argument("--limit", type=int, default=5)
    run.add_argument("--metadata-only", action="store_true", help="Skip PDF downloads")
    run.add_argument(
        "--sources",
        default=",".join(SOURCE_NAMES),
        help="Comma-separated sources: arxiv,crossref,openalex,semantic-scholar",
    )
    chat = commands.add_parser("chat", help="Start the interactive research CLI")
    chat.add_argument("--limit", type=int, default=5)
    chat.add_argument("--metadata-only", action="store_true", help="Skip PDF downloads")
    chat.add_argument(
        "--sources",
        default=",".join(SOURCE_NAMES),
        help="Comma-separated sources: arxiv,crossref,openalex,semantic-scholar",
    )
    analyze = commands.add_parser(
        "analyze",
        help="Safely inspect explicitly named local HTML, JSON, Markdown, or text files",
    )
    analyze.add_argument("files", nargs="+", type=Path)
    commands.add_parser("status", help="Show kill switch and library status")
    stop = commands.add_parser("stop", help="Activate the persistent global kill switch")
    stop.add_argument("--reason", default="Manual emergency stop")
    reset = commands.add_parser("reset", help="Reset the kill switch after human approval")
    reset.add_argument("--approve", action="store_true", help="Confirm this reset")
    commands.add_parser("brief", help="Regenerate the reading brief")
    audit = commands.add_parser("audit", help="Show recent audit events")
    audit.add_argument("--limit", type=int, default=30)
    note = commands.add_parser("note", help="Save a note for a paper in the library")
    note.add_argument("paper_id")
    note.add_argument("text")
    args = parser.parse_args()
    try:
        if args.command is None or args.command == "chat":
            if not sys.stdin.isatty():
                parser.error("Interactive mode requires a terminal; use 'agentware run' for scripted runs.")
            store = ResearchStore(args.data_dir)
            if args.command is None:
                run_repl(store)
            else:
                selected_sources = tuple(
                    source.strip().lower()
                    for source in args.sources.split(",")
                    if source.strip()
                )
                run_repl(
                    store,
                    limit=args.limit,
                    download_pdfs=not args.metadata_only,
                    sources=selected_sources,
                )
            return

        if args.command == "analyze":
            reports = [analyze_document(path) for path in args.files]
            print(json.dumps(reports, indent=2, ensure_ascii=False))
            if any(report["status"] != "ok" for report in reports):
                raise SystemExit(1)
            return

        store = ResearchStore(args.data_dir)
        if args.command == "run":
            with spinner("Researching papers"):
                sources = tuple(
                    source.strip().lower()
                    for source in args.sources.split(",")
                    if source.strip()
                )
                result = asyncio.run(run_research(
                    args.topic,
                    store,
                    args.limit,
                    not args.metadata_only,
                    sources=sources,
                ))
            print(json.dumps(result, indent=2))
        elif args.command == "status":
            print(format_status(store))
        elif args.command == "stop":
            store.stop(args.reason)
            print("STOPPED. New tool calls are blocked.")
        elif args.command == "reset":
            store.reset(args.approve)
            print("RUNNING. Reset was recorded in the audit log.")
        elif args.command == "brief":
            print(store.write_brief())
        elif args.command == "audit":
            print(json.dumps(store.audit_events(args.limit), indent=2))
        elif args.command == "note":
            store.add_note(args.paper_id, args.text)
            print("Note saved.")
    except (SafetyError, RuntimeError, ValueError, psycopg.Error) as exc:
        run_id = getattr(exc, "run_id", None)
        report_path = getattr(exc, "report_path", None)
        context = f" (run {run_id}; report: {report_path})" if run_id and report_path else ""
        parser.exit(2, f"agentware: {exc}{context}\n")


if __name__ == "__main__":
    main()

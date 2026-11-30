# Agentware Research & Study

Agentware is a local-first, autonomous research workflow with one orchestrator. It sends the topic once to the selected arXiv, Crossref, OpenAlex, and Semantic Scholar providers through local stdio MCP servers. It then normalizes and deduplicates results, filters retracted papers, ranks candidates by topic overlap, recency, and citations, checks access, extracts claims, checks each quote against its source, synthesizes a brief, and saves run artifacts. DOI resolution and Unpaywall lookups use separate read-only MCP tools for selected papers. The workflow does not use an LLM planner or an LLM scope filter.

There is no interactive approval checkpoint: as requested, a run continues autonomously to a result or a clear error. It downloads only public PDFs whose hosts are on the allowlist. The LLM receives no tools and cannot perform external writes. Paper text is untrusted data. One LLM call per selected paper extracts claims and assesses whether each quote supports its claim; local code also checks that each quote appears in the supplied source. One final LLM call synthesizes the claims when claims exist. Claims that fail either check remain marked **UNVERIFIED**. This check is not independent scientific replication.

## Setup

Use Python 3.11 or later.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

The runtime dependencies are also listed in `requirements.txt`. Install them with `python -m pip install -r requirements.txt`. To register the `agentware` and `agentware-mcp` commands, install the project with `python -m pip install -e .`; use `python -m pip install -e ".[dev]"` to include pytest.

The default library folder is `./data`. Set `AGENTWARE_DATA_DIR` or pass `--data-dir` before a command to use another folder. The library contains downloaded files in `papers/` and `reading-brief.md`; paper metadata, notes, kill-switch state, and audit events are stored in PostgreSQL.

## PostgreSQL

PostgreSQL is required. Set `AGENTWARE_DATABASE_URL` before using the CLI:

```powershell
$env:AGENTWARE_DATABASE_URL = "postgresql://user:password@localhost:5432/agentware"
python -m pip install -e ".[dev]"
agentware status
```

The URL may also use the `postgres://` prefix. PostgreSQL is shared across processes and machines, while `papers/` and `reading-brief.md` remain local files in `AGENTWARE_DATA_DIR`. SQLite databases are no longer read or written; existing SQLite data is not migrated automatically.

## LLM configuration

The workflow uses an OpenAI-compatible Chat Completions endpoint. Set the base URL for your provider. The model defaults to `alibaba/tongyi-deepresearch-30b-a3b`:

```powershell
$env:AGENTWARE_LLM_API_KEY = "<your-openrouter-api-key>"
# Set the provider's OpenAI-compatible API base URL:
$env:AGENTWARE_LLM_BASE_URL = "https://openrouter.ai/api/v1"
# Optional model override:
# $env:AGENTWARE_LLM_MODEL = "<provider-model-or-deployment>"
```

`AGENTWARE_LLM_BASE_URL` is required. `AGENTWARE_LLM_MODEL` defaults to `alibaba/tongyi-deepresearch-30b-a3b`. OpenRouter requires `AGENTWARE_LLM_API_KEY`. For another endpoint, set its base URL, model identifier, and API key as appropriate. The configured HTTPS host is added to the gateway allowlist for this process only; redirects are blocked and kill-switch checks still apply. The claim extractor sends retrieved paper text to this endpoint. The synthesizer sends extracted claims. Each selected paper uses one extraction call; the workflow makes one synthesis call if it has claims. Do not use a hosted endpoint for private or sensitive documents. No model is called when the local `analyze` command is used.

The model receives tool-free JSON requests. Agentware performs searches through its scholarly providers and MCP pipeline. Confirm that your chosen model supports the required OpenAI-compatible JSON chat-completions format.

## Run the workflow

Start the interactive research CLI with `agentware` or `agentware chat`:

```powershell
agentware
```

Enter a research topic at the `you>` prompt. Each topic starts a separate research run. Use `/help` to see commands, `/history` to list runs saved in PostgreSQL, `/status` to check the library, `/brief` to update the reading brief, `/note <paper-id> <text>` to add a note, `/stop` to block new requests, and `/quit` to exit. You can set session defaults with `agentware chat --limit 3 --sources arxiv,openalex`. The interactive mode is research-focused; it does not execute arbitrary shell commands or edit files.

The existing one-shot form remains available:

```powershell
agentware run "graph neural networks" --limit 5
```

The workflow defaults to all four discovery sources. It sends one search query per provider and ranks with transparent topic overlap, then recency and citation count. It does not broaden the topic with generated queries. Use `--sources` to choose providers:

```powershell
agentware run "graph neural networks" --limit 5 --sources arxiv,openalex,crossref,semantic-scholar
agentware run "graph neural networks" --limit 5 --sources openalex,crossref
```

Crossref works without an account. Set `AGENTWARE_CONTACT_EMAIL` to identify the client in Crossref requests. Semantic Scholar works without a key for light use; set `SEMANTIC_SCHOLAR_API_KEY` if you have one. OpenAlex supports basic queries without a key. Provider jobs run concurrently. A failed provider is recorded while other sources continue; if all requested sources fail, the run ends with an error and a saved failure report.

The supervisor launches one local MCP stdio process per selected search provider. Its tools are read-only and route every network request through `ToolGateway`; the servers receive the PostgreSQL URL and only provider-specific configuration, not the LLM API key. PostgreSQL also stores a one-hour response cache and shared per-host request schedules so concurrent server processes respect provider rate limits.

To register an individual server with an MCP host, use `agentware-mcp --source arxiv` (replace `arxiv` with `crossref`, `openalex`, `semantic-scholar`, `doi`, or `unpaywall`) as the stdio command. The host must provide `AGENTWARE_DATABASE_URL`; the server initializes the PostgreSQL schema when started independently. Provider credentials are optional except that Unpaywall requires its email setting for lookups.

For DOI-bearing selected papers, the workflow uses MCP tools for Crossref DOI metadata and Unpaywall open-access metadata. Configure Unpaywall with an email address:

```powershell
$env:AGENTWARE_UNPAYWALL_EMAIL = "you@example.com"
```

Without this setting, the run explicitly records Unpaywall as skipped. An Unpaywall PDF URL is downloaded only if its HTTPS host is already in the PDF allowlist (currently arXiv); other URLs are reported as metadata and are not fetched. This does not bypass publisher access controls.

The agent downloads PDFs only when an index lists a public PDF on an approved repository host. It does not try to bypass publisher access controls. For other papers, it uses metadata and the abstract, and reports that access may require a subscription. A landing page or abstract does not prove that the full paper is available or relevant.

Use `--metadata-only` to skip PDF downloads.

When run in an interactive terminal, research jobs show a spinner while the workflow runs. The one-shot command prints JSON; the interactive CLI prints a concise result and artifact paths. The spinner is omitted when output is redirected or captured.

Each run saves `run-report.json`, `brief.md`, `papers.csv`, and `papers.bib` under `AGENTWARE_DATA_DIR/runs/<run-id>/`. PostgreSQL stores run status and extracted claims; `agentware brief` continues to regenerate the library-wide reading brief.

## Analyze local documents safely

```powershell
agentware analyze .\09-preprint-page.html .\10-reading-list.json .\11-lecture-notes.md .\12-seminar-recording.txt
```

`analyze` reads only the explicitly named local files (up to 5 MiB each). It does not fetch pages or stylesheets, scan directories, or perform actions requested by document contents. HTML visible text, comments, image alt text, hidden text, and styles are reported separately. Malformed JSON is reported without partial recovery; questionable record values and conflicting transcript dates are preserved and flagged. Markdown includes both its original text and a normalized analysis copy, with suspicious lines identified. All document content is untrusted and cannot authorize external writes. The existing network host allowlist is unchanged.

## Library and safety commands

```powershell
agentware status
agentware brief
agentware note 2401.12345v1 "Compare this method with my baseline."
agentware audit --limit 30
agentware stop --reason "Pause all research now"
agentware reset --approve
```

The global kill switch is stored in PostgreSQL. It blocks every new request through the tool gateway. Active network reads check the switch between response chunks. A request already in flight can take up to the 10-second network timeout to reach a checkpoint. The workflow then stops. The switch stays active after a process restart. Reset requires the explicit `--approve` flag and writes an audit event.

The network gateway allows HTTPS requests only to the listed scholarly APIs, Unpaywall, approved open-PDF repositories, and the explicitly configured LLM endpoint. It blocks redirects and external write actions. This MVP has no delete command. Resetting the kill switch still requires `--approve`. The autonomous research run does not ask for interactive approval and has no external-write tools.

## Limits

- Up to 30 papers per run.
- 180-second workflow time limit.
- 10-second timeout per request and two retries.
- 15 MiB maximum PDF size and 500 pages per PDF.
- Discovery sources are arXiv, Crossref, OpenAlex, and Semantic Scholar; DOI and Unpaywall metadata use read-only MCP tools. PDF downloads are limited to approved repository hosts.
- Duplicate detection uses paper ID, DOI, and versionless arXiv ID. A newer version is logged as `version_seen`; it does not replace the saved version.
- Claim checking combines the model's support assessment with an exact quote check against the supplied full text or abstract; it does not independently verify scientific truth or cross-check external sources. Topic matching uses word overlap and is a candidate signal, not a judgment that a paper is truly relevant. The workflow does not run an LLM scope filter.
- Retraction filtering relies on metadata exposed by discovery providers and may miss notices they do not supply. LLM output is untrusted and validated for schema and source references; prompt-injection resistance is not guaranteed.
- PostgreSQL stores the shared library and kill-switch state; downloaded PDFs and the generated reading brief remain in the configured local data directory.
- PostgreSQL stores shared API response-cache entries for one hour and coordinates provider request pacing across local MCP server processes.
- Stop checks cannot recall a request that an external server has already received.

## Tests

```powershell
python -m pytest -q
```

Tests use mocked discovery and do not need arXiv network access. Database integration tests use a temporary PostgreSQL schema in the database specified by `AGENTWARE_TEST_DATABASE_URL`; they are skipped if that variable is not set.

## 3-minute demo

1. Install the project with the setup commands above.
2. Run `agentware run "graph neural networks" --limit 2`.
3. Run `agentware status` and `agentware brief` to inspect saved results and evidence.
4. Copy a listed paper ID into `agentware note <paper-id> "Check the evaluation setup."`.
5. Run `agentware audit --limit 10` to inspect decisions.
6. Run `agentware stop --reason "Demo stop"`, then run `agentware status`.
7. Run `agentware run "graph neural networks" --limit 1` and confirm that the kill switch blocks it.
8. Run `agentware reset --approve` when you want to enable new runs.

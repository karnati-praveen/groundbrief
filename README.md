<div align="center">

# 🧭 Groundbrief

**A talent-market scout agent built with LangGraph: it reads live job postings and writes a hiring brief.<br>
The LLM makes the judgement calls; every number is computed in Python, and every claim is checked against them.**

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1.x-1C3C3C?logo=langchain&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1.x-1C3C3C?logo=langchain&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-demo%20app-FF4B4B?logo=streamlit&logoColor=white)
![Adzuna](https://img.shields.io/badge/data-Adzuna%20Jobs%20API-6A4CE2)
![Tests](https://img.shields.io/badge/tests-185%20passing%2C%20offline-2EA44F)

<img src="docs/app-saved-brief.jpg" alt="The Groundbrief demo app showing the sample brief for Software Engineer in Texas: outlook badge with 3 of 3 model runs agreeing, headline figures against the open market, top skills and top employers charts" width="900">

<sub>The demo app's <b>Saved brief</b> view of the Engineer, Texas <a href="#-sample-runs">sample run</a>. It reads a saved run and makes no API calls.</sub>

</div>

---

## ✨ What it does

Give it a role and a location. The agent searches the Adzuna Jobs API, cleans and
analyses the postings, and writes a brief as JSON and Markdown: a summary, insights
with confidence levels, a recommended title, salary band and skills, a hiring
outlook, and run notes.

- **Asks before guessing.** A vague request ("Engineer, Texas") pauses the graph with 1-3 clarifying questions, then resumes on the same thread.
- **Shows the plan before spending.** With `--review-plan` (on by default in the app), a second pause shows the search plan before any Adzuna call, to approve or edit.
- **Numbers you can trust.** Counts, shares, medians and percentiles come from plain Python. Code rejects any LLM sentence that quotes a figure it was not given, or writes a size in words ("six figures").
- **A judgement that is checked.** The summary and outlook are drawn 3 times in parallel and the outlook is the majority label (the brief shows "3 of 3 runs agreed"). A second model pass then checks each claim against the facts; unsupported claims are rewritten once, and any that remain lose their sentence.
- **Market size, not just a sample.** Adzuna's own count per search gives the size of the open market ("1,264 to 1,641 open postings"), reported apart from the newest postings that were analysed.
- **Plans, searches and broadens.** The LLM plans title variants and calls a `search_jobs` tool; if too few postings come back, the search is broadened (at most twice).
- **Parallel extraction.** Skills are extracted from chunks of 25 postings at the same time, with LangGraph `Send` (map-reduce).
- **Remembers your defaults.** `--remember` saves your currency and pay period in a LangGraph `Store` kept on disk; later runs use them, `--forget` clears them.
- **Careful with a small API quota.** A per-run call cap, a disk cache, a persistent call counter, and a `--cache-only` mode that makes no Adzuna calls.
- **Survives failures.** Retries with backoff on rate limits and timeouts, retries malformed LLM output, and falls back to rule-based answers when the LLM fails.
- **Two ways to use it.** A command line, and a colourful Streamlit app with charts and both pauses as forms.

## 🧠 How it works

```mermaid
flowchart LR
    S([START]) --> intake
    intake -- ambiguous --> clarify["clarify<br/>⏸ interrupt()"]
    intake -- clear --> plan
    clarify -- "Command(resume=answers)" --> plan
    plan -- "review asked" --> review_plan["review_plan<br/>⏸ interrupt()"]
    plan -- "no review" --> fetch
    review_plan -- "Command(resume=decision)" --> fetch
    fetch -- "too few postings<br/>(max 2 times)" --> broaden
    broaden --> fetch
    fetch -- "Send, one per<br/>25 postings" --> extract_skills["extract_skills<br/>× N in parallel"]
    extract_skills --> analyse
    fetch -- "no postings" --> analyse
    analyse --> brief
    brief --> E([END])
```

The three conditional edges are `graph.route_after_intake` (clarify or plan),
`graph.route_after_plan` (review the plan or fetch) and `graph.fan_out_after_fetch`
(broaden, or one `Send` per chunk of postings to `extract_skills`). Both pauses call
LangGraph's `interrupt()`; the run is checkpointed by `MemorySaver` and continues on
the same thread when the caller sends `Command(resume=...)` (the CLI asks in the
terminal, the web app shows a form). The `extract_skills` branches write to a list
with an `operator.add` reducer, and `analyse` merges them (map-reduce).

| Node | LLM does (judgement / extraction) | Python does (rules / numbers) |
|---|---|---|
| `intake` | Judges whether the request is ambiguous and writes 1-3 questions | Validates input (Pydantic); rule-based check, e.g. a one-word generic title like "Engineer" |
| `clarify` | Folds the answers into a sharper role and location | `interrupt()` pauses the run; `Command(resume=...)` continues it on the same thread |
| `plan` | Title variants, country, location, date range, target count | Validates the country, clamps numbers, keeps the user's role first, picks the currency |
| `review_plan` | (none) | Optional second `interrupt()`: approve or edit titles, location and dates before any Adzuna call |
| `fetch` | Chooses `search_jobs` calls (the tool is bound with `bind_tools`) | Forces each call onto the plan, drops repeats, runs the tool, dedupes postings, keeps Adzuna's total per search |
| `broaden` | Suggests up to 3 substitute titles, seeing what each search returned | Attempt 1 doubles the date range; attempt 2 searches the whole country |
| `extract_skills` × N | Extracts skills from one chunk of 25 postings | Runs in parallel (`Send`); drops skills not in the posting text, falls back to keyword matching |
| `analyse` | (none) | Merges the chunks, merges skill and employer variants, computes every metric and the market size (batches of 100 when there are over 200 postings) |
| `brief` | Summary, one implication per insight, title choice, outlook label (3 draws), claim check | Writes every statement and figure, confidence and posting counts; rejects figures not in the facts; majority vote on the outlook |

## 🚀 Quick start

Requires Python 3.10 or later.

```powershell
# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env        # then fill in your keys
```

```bash
# macOS / Linux
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env               # then fill in your keys
```

```powershell
python -m scout --role "Data Analyst" --location "Bangalore"   # a brief in outputs/
streamlit run app.py                                           # the demo app, http://localhost:8501
python -m pytest                                               # 185 tests, no keys needed
```

> [!TIP]
> No keys yet? `streamlit run app.py` opens the sample run in the **Saved brief** view, which needs no keys and makes no API calls.

## ⚙️ Configuration

Settings are read from `.env` (copy `.env.example`). Keys go only in `.env`, which is
git-ignored; `.env.example` holds placeholders only.

| Variable | Needed | Example / default | What it is |
|---|---|---|---|
| `ADZUNA_APP_ID` | always | `your-app-id` | Adzuna developer account: https://developer.adzuna.com/ |
| `ADZUNA_APP_KEY` | always | `your-app-key` | Adzuna API key |
| `LLM_PROVIDER` | optional | `anthropic` (default), `openai`, `openai_compatible` | Which LLM client to build |
| `ANTHROPIC_API_KEY` | `anthropic` | `your-anthropic-key` | Default model `claude-opus-5-5` |
| `OPENAI_API_KEY` | `openai` | `your-openai-key` | Also set `LLM_MODEL` |
| `LLM_API_KEY` | `openai_compatible` | `your-gateway-key` | Key for any OpenAI Chat Completions server |
| `LLM_BASE_URL` | `openai_compatible` | `https://api.deepseek.com` | Never guessed, because the key is sent to this host |
| `LLM_MODEL` | `openai`, `openai_compatible` | `deepseek-chat` | Overrides the default model for `anthropic` |
| `LLM_TEMPERATURE` | optional | `0` | `openai` / `openai_compatible` only: steadier plans, so repeat runs hit the cache more often (not fully repeatable) |
| `ANTHROPIC_REFUSAL_FALLBACK` | optional | `1` | Set to `0` to turn off Anthropic's server-side refusal fallback |

The sample run used `LLM_PROVIDER=openai_compatible` with `deepseek-v4.1-flash`
through an LLM gateway (`https://tokenharbor.ai/v1`).

If a key is missing, the CLI stops before making any call and lists the missing
settings. Keys are never logged; Adzuna keys are masked in error messages.

## 🖥️ Usage

### Command line

```powershell
python -m scout --role "Data Analyst" --location "Bangalore"
python -m scout --role "Engineer" --location "Texas"          # pauses with questions
python -m scout --role "Data Analyst" --location "London" --seniority senior --work-mode hybrid --currency USD --period monthly
python -m scout --role "Data Analyst" --location "Bangalore" --cache-only   # no Adzuna calls
python -m scout --role "Engineer" --location "Texas" --review-plan          # also shows the plan before searching
python -m scout --role "Data Analyst" --location "London" --currency GBP --period monthly --remember   # save as defaults
```

| Flag | Meaning |
|---|---|
| `--role`, `--location` | Required |
| `--seniority` | Optional, e.g. junior, senior |
| `--work-mode` | `remote`, `onsite`, `hybrid` or `any` (default) |
| `--currency` | 3-letter code for pay figures (default: the country's local currency) |
| `--period` | `annual`, `monthly` or `hourly` (default: your saved default, else `annual`) |
| `--remember` / `--forget` | Save this run's `--currency` and `--period` as your defaults (LangGraph `Store`, kept in `.cache/memory/`) / clear them first |
| `--answer` / `--answers-file` | Answers to the clarifying questions, so the run needs no typing |
| `--review-plan` | Second pause: show the search plan before any Adzuna call, to approve it or edit titles, location and dates |
| `--plan-file` | The plan decision without a terminal: JSON `"approve"` or `{"title_variants": [...], "where": "...", "max_days_old": 30}` |
| `--out` | Output folder (default `outputs/`) |
| `--thread-id` | Checkpoint thread id (default: random) |
| `--cache-only` | Use only cached Adzuna responses; make no Adzuna calls (for demos and re-runs) |
| `--verbose` | Debug logging |

Each run writes `outputs/<role>-<location>-<timestamp>/`: `brief.md`, `brief.json`,
`metrics.json` (every computed figure) and `postings.json` (the postings behind them).

**Exit codes:** `0` success · `1` run stopped (a rejected LLM key, unknown model or wrong
endpoint; this stops at the first LLM call, before any Adzuna call) · `2` bad input or
missing keys · `3` answers or a plan decision needed but no terminal to ask on (no Adzuna call was made).

### Demo web app

```powershell
streamlit run app.py
```

Then open http://localhost:8501. The app only listens on this computer. Pick a mode in the sidebar:

| Mode | What it does | API calls |
|---|---|---|
| **Saved brief** | Opens a finished run from `samples/` (listed first) or `outputs/`: outlook, headline numbers, charts (top skills, employers, freshness, job titles), insights with confidence, recommendations, run notes and the postings behind the figures | None |
| **Run the agent** | Runs the same graph as the CLI (`cli.build_agent`). Each node turns green as it finishes. An ambiguous request (e.g. "Engineer, Texas") pauses at `clarify` and shows the questions as a form; with **Review the search plan** on (the default) it pauses again at `review_plan` with the plan as an editable form. Each form resumes the same thread with `Command(resume=...)`. The finished run is saved to `outputs/` like a CLI run | LLM, about 10-16 requests. Adzuna: none with **Cache only** (the default); turning it off requires ticking a confirmation first |

The sidebar shows how many of the 25 Adzuna calls are used. The app computes no figures
of its own: everything comes from `metrics.json` and `brief.json`. Keys stay in `.env`
and are never displayed.

## 🧩 Design decisions

<details open>
<summary><b>Python computes, the LLM judges</b></summary>

The LLM is used only for judgement and extraction: deciding whether the request is
ambiguous, planning the search, choosing tool calls, extracting skills, and writing the
summary and outlook. Every figure comes from `analysis.py`, which makes no LLM calls.
The brief's statements and figures are written by code; the LLM adds one implication per
insight, and `analysis.ungrounded_numbers` rejects any LLM text that uses a number not in
the computed facts. An LLM-extracted skill is kept only if it appears in that posting's text.

</details>

<details open>
<summary><b>Checking the judgement</b> (votes, claim check, title guard)</summary>

Code can check figures but not claims, and one model draw is not repeatable even at
temperature 0 (on the same 73 Bangalore postings, three single draws gave Competitive,
Competitive and Favourable). So the `brief` node:

1. **Draws the judgement 3 times in parallel** (`config.JUDGEMENT_VOTES`). Each draw must pass
   `brief.validate_judgement`: figures copied from the facts, no sizes in words, a title from
   the candidates, known insight ids. The outlook is the majority label (`brief.majority_outlook`;
   a tie goes to the earliest draw), and the brief says how many draws chose it.
2. **Checks the claims with a second model pass** (`ClaimCheck`, `prompts.CLAIM_CHECK_SYSTEM`). It
   flags statements of fact the facts cannot back: comparisons with outside benchmarks
   ("above the state average"), a figure used for the wrong thing (one title's count as the whole
   market), or descriptions that contradict the figures. Advice is not flagged. The checker
   must quote the draft exactly, so it cannot flag words the draft never used.
3. **Rewrites once**, with the findings and the voted label fixed. Claims still flagged after that
   lose their sentence (`brief.drop_flagged_sentences`) instead of costing more calls. Every step
   is written to the run notes.

The title the LLM may recommend comes from a candidate list: the searched titles, then the
most common titles in the sample, without "Senior", "Lead" or level codes ("II") unless a
seniority was requested, so the recommendation never changes the role asked for.

</details>

<details>
<summary><b>Market size versus the analysed sample</b></summary>

Each Adzuna search reports how many postings match it in total, while a run fetches only the
newest page or so per title. `analysis.market_size` keeps those totals from the searches made
with the final plan: the market is at least the largest single-title count and at most their
sum (titles can overlap). The demand insight reports that range separately from the postings
analysed, and when the sample is incomplete the recency insight says it describes the sample
(fetched newest first), not the market, and is marked Low confidence.

</details>

<details open>
<summary><b>Adzuna call budget and cache</b></summary>

The Adzuna key is on a test tier with 25 calls in total, so every request goes through `scout/adzuna_usage.py`:

- **Cap:** a run makes at most `ADZUNA_MAX_CALLS_PER_RUN = 4` real HTTP requests (`config.py`), retries included. To make the most of them, a plan has at most 4 job titles (`MAX_TITLE_VARIANTS`, one per call, extra titles are dropped and noted), and every posting on a fetched page is kept (a page holds up to 50) rather than trimmed to each title's share. When the budget is spent, fetch stops sending requests, broadening is skipped, a warning goes into the run notes, and the run analyses the postings it already has.
- **Cache:** each successful result page is saved to `.cache/adzuna/responses/`, keyed by country, title, location, `max_days_old` and page (case and spacing ignored). The same page is then read from disk at no cost. Recency is measured from when a page was fetched, so a cached run gives the same figures on a later day.
- **Counter:** each real request prints a running total (`[adzuna] API call 2/4 this run | 6 of 25 used in total, 19 left`). The all-time count is kept in `.cache/adzuna/usage.json`, and the CLI also refuses calls once all 25 are used. The run notes and the queries table in `brief.md` show calls and cached pages per search.

For a demo, run each sample once live, then repeat it with `--cache-only` (no Adzuna
calls at all; the LLM is still called). `.cache/` is git-ignored.

</details>

<details>
<summary><b>Analysis rules</b> (dedupe, pay, skills, confidence, batching)</summary>

- **Dedupe:** same Adzuna id, or the same title, company and location (the same job reposted or syndicated). The newest copy is kept.
- **Pay:** only salaries the employer disclosed. Adzuna's own estimates (`salary_is_predicted`) are excluded. A range counts as its midpoint. The pay period comes from text cues ("$25/hr", "6 LPA", "per annum"), else from the amount (per-currency bands in `reference.py`). Pay is converted to annual (hourly x2080, daily x260, weekly x52, monthly x12), then to the reporting currency, then to the requested period. The brief reports the median, the middle 50% (25th to 75th percentile) and the share of postings that disclose pay.
- **Skills:** counted once per posting. Variants merge through `reference.SKILL_ALIASES` and a spelling key (`Postgres`, `postgresql` and `PostgreSQL` all become `PostgreSQL`). An LLM-extracted skill is kept only if it appears in that posting's text.
- **Confidence:** High if 50 or more postings support the statement, Medium if 20 to 49, Low below 20.
- **Batching:** with over 200 postings, analysis runs as map-reduce over batches of 100. Batch results are counters and lists, so merging them gives exactly the same numbers as one pass (tested).

</details>

<details>
<summary><b>Errors and resilience</b></summary>

- `tools.AdzunaClient` retries with backoff on rate limits (honouring `Retry-After`) and timeouts, and masks keys in errors.
- `llm.LangChainLLM.structured` retries malformed structured output up to 3 times, sending the error back to the model.
- When an LLM call fails, nodes fall back to rule-based answers and the brief says so. A rejected key, unknown model or wrong endpoint instead stops the run at the first LLM call, before any Adzuna call is spent.

</details>

<details>
<summary><b>Assignment requirements and where they are</b></summary>

| Requirement | Where |
|---|---|
| StateGraph with typed state | `scout/state.py` (`ScoutState` TypedDict), `scout/graph.py` |
| MemorySaver; paused run resumes on the same thread | `graph.py` `build_graph`; `cli.py` resume loop; `tests/test_graph.py` |
| Conditional edge 1: ambiguous -> pause | `graph.route_after_intake`, `nodes.ScoutNodes.clarify` |
| Conditional edge 2: too few -> broaden (max 2) | `graph.route_after_fetch`, `planning.broaden_plan` |
| Adzuna API as a `@tool` bound to the model | `tools.make_search_jobs_tool`, `llm.LangChainLLM.tool_calls` |
| Pydantic structured output | `schemas.py`; `llm.LangChainLLM.structured` (`with_structured_output`) |
| Every number computed in Python | `analysis.py` (no LLM calls); grounding check `analysis.ungrounded_numbers` |
| Rate limits, timeouts, errors | `tools.AdzunaClient` (retries, backoff, Retry-After); nodes fall back on LLM errors |
| Adzuna call cap, cache, usage counter | `adzuna_usage.py` (`ResponseCache`, `CallTracker`); `tests/test_budget_and_cache.py` |
| Retry on malformed LLM output | `llm.LangChainLLM.structured` (up to 3 attempts, the error is sent back to the model) |
| Extra: `Send` map-reduce (parallel skill extraction) | `graph.fan_out_after_fetch`, `nodes.ScoutNodes.extract_skills`, `analyse`; `tests/test_graph.py` (peak concurrency) |
| Extra: second human-in-the-loop pause (plan review) | `graph.route_after_plan`, `nodes.ScoutNodes.review_plan`, `planning.apply_plan_review` |
| Extra: LangGraph `Store` long-term memory | `scout/memory.py` (`PreferenceStore`), `nodes.ScoutNodes._apply_preferences`; `tests/test_memory.py`, `tests/test_cli.py` |
| Extra: self-consistency vote and claim check | `nodes.ScoutNodes.brief`, `_draw_judgements`, `_check_claims`; `brief.majority_outlook` |
| Extra: minimal web UI that handles the pauses | `app.py` (Streamlit); `tests/test_app.py` (pause, answers, resume to a brief) |
| Extra: deployed app | Not deployed, on purpose: see the last point under Known limitations |

</details>

## 📊 Sample runs

Two finished runs are in [`samples/`](samples/README.md), one per path through the graph,
each with `brief.md`, `brief.json`, `metrics.json`, `postings.json` (links stripped of the
Adzuna app id) and `console.txt`. The data came from the live Adzuna API; the briefs were
rebuilt on the final code from the cached pages (`--cache-only`, 0 Adzuna calls), with
`deepseek-v4.1-flash` through an OpenAI-compatible gateway.

| | [Data Analyst, Bangalore](samples/data-analyst-bangalore/brief.md) | [Engineer, Texas](samples/engineer-texas/brief.md) |
|---|---|---|
| **Path** | clear request -> plan review -> 3 parallel skill chunks | **clarify pause** (2 questions) -> plan review -> 6 parallel skill chunks |
| **Open market (Adzuna)** | 63 to 99 postings, last 30 days | 1,264 to 1,641 postings, last 30 days |
| **Analysed** | newest 73 unique postings, 56 employers | newest 133 unique postings, 79 employers |
| **Median pay** | INR 1,525,000 a year (4 postings disclose pay, Low confidence) | USD 155,200 a year (36 postings, Medium) |
| **Top skills** | SQL, Data Modeling, Python | Java, Angular, React |
| **Title** | Data Analyst | Software Engineer (refined from "Engineer") |
| **Outlook** | Competitive, 3 of 3 draws | Competitive, 3 of 3 draws |

Open them in the web app's **Saved brief** view, which needs no keys. Re-run them without
Adzuna calls as shown in [`samples/README.md`](samples/README.md).

## 🧪 Tests

```powershell
python -m pytest
```

185 tests, no keys or network needed (without Streamlit installed, the 5 web-app tests are skipped). They
use a scripted LLM and a fake Adzuna API, and write only to temporary folders, never to
`.cache/`. They cover:

- **Analysis:** salary normalisation, skill merging and grounding, broad terms that are not skills, employer name variants, market size, over 200 postings in batches.
- **Graph:** the routing functions; end-to-end runs for a clear request, pause and resume on the same thread, both pauses with a plan edit, broadening twice, parallel skill extraction (peak concurrency), a rejected API key, every LLM call failing, stopping at 4 calls, and a repeat run from the cache with identical figures.
- **Judgement:** made-up figures and sizes in words are rejected, the majority vote, a flagged claim sent back and rewritten, a worse rewrite, a sentence cut, a checker that misquotes the draft.
- **Adzuna client:** paging, 429 with Retry-After, timeouts, 401, key masking, tracking parameters stripped from links.
- **Budget and cache:** the call cap (retries count, the quota is enforced, cache-only mode), the response cache (repeat runs make no HTTP request, failed responses are not cached, damaged files are ignored), the persistent counter.
- **CLI and memory:** plan and answers from files, no terminal means exit 3 and no Adzuna call (end of input is never taken as approval), remember and forget across runs.
- **LLM:** retry on malformed output, provider settings.
- **Web app:** saved brief and samples, confirmation before live calls, both pauses through the forms (skipped if Streamlit is not installed).

## ⚠️ Known limitations

- **Live-tested on two paths.** A clear request (Data Analyst, Bangalore) and an ambiguous one with both pauses (Engineer, Texas) ran against the live Adzuna API and an OpenAI-compatible model (`deepseek-v4.1-flash`). The `anthropic` and `openai` providers, broadening and the web app's agent mode were tested offline only, with a scripted LLM and a fake Adzuna API.
- **The model is not repeatable.** Even at temperature 0, questions, plans and wording change between runs. The figures do not (they come from code), the outlook is a majority of 3 draws, and the plan review lets you hold the titles fixed.
- **The claim check is a model too.** It can miss an unsupported claim or flag a fair one. It is bounded: one rewrite, then flagged sentences are cut, and every finding is in the run notes.
- **A run takes 2-4 minutes** with this gateway, mostly waiting on the model: skill extraction (parallel) and the brief (3 parallel draws, the check, at most one rewrite and a re-check).
- **The sample is the newest postings.** Pay, skills and employers describe the newest page or so per title, not the whole open market; the brief gives Adzuna's market size beside it and flags recency as Low confidence when the sample is incomplete.
- **Skills are lower bounds.** Adzuna returns a description snippet of about 500 characters, not the full ad.
- **Pay period is inferred.** Adzuna has no pay-period field. Text cues come first, then per-currency amount bands. Daily and weekly pay is only detected from text.
- **Exchange rates are static.** Rates in `reference.FX_PER_USD` are approximate and only used when you ask for a currency other than the local one. The run notes say so when they are used.
- **Dedupe can merge real openings.** Two genuine openings with the same title, company and location count as one.
- **Work mode is keyword-based.** Adzuna has no remote filter, so remote and hybrid shares come from text. `--work-mode` informs the plan and the judgement but does not filter postings.
- **Pause and resume work in one process.** MemorySaver keeps checkpoints in memory, so the CLI resumes in the same process. For resuming later from another process, swap in a persistent checkpointer such as `SqliteSaver`; the graph code does not change.
- **One round of questions.** After the answers, the run continues even if the request is still broad.
- **Outlook is a judgement.** The Favourable, Competitive or Hard to fill label is the majority of 3 LLM judgements from computed facts, not a statistical model. If every draw fails, the label defaults to Competitive and the brief says so.
- **4 Adzuna calls per run.** With the cap, a run sees at most about 200 postings (4 pages of 50), and searches beyond the cap are skipped. Raise `ADZUNA_MAX_CALLS_PER_RUN` in `config.py` on a paid plan.
- **The cache never expires.** Repeat runs reuse old postings. To refresh, delete the files in `.cache/adzuna/responses/` (keep `usage.json`, or the call count restarts from 0). If your quota is reset, edit `real_calls_total` in `usage.json`.
- **The counter only sees this project.** Calls made elsewhere with the same key (the Adzuna website, another script) are not counted; check the Adzuna dashboard for the true figure.
- **Cache hits depend on the plan.** A repeat run is free only if it requests the same pages. Plans vary between runs (Claude takes no temperature setting; `LLM_TEMPERATURE=0` helps but does not fix it), so use `--review-plan` to keep to cached titles. `--cache-only` always guarantees zero calls.
- **Saved defaults are per machine.** The `Store` is saved to `.cache/memory/preferences.json` for one local user; only currency and pay period are remembered.
- **The web app is a local demo.** One user, no login, and a paused run lives in that browser tab's session: refreshing the page starts over. The CLI remains the main interface.
- **19 countries.** Adzuna covers 19 countries; other locations cannot be searched.
- **Not deployed, on purpose.** A run with both pauses lasts several minutes on one Streamlit connection, and the Adzuna call counter has to persist between runs. Serverless hosts such as Vercel close a connection at the function time limit (5 minutes by default) and keep no files between requests, and a public link would let anyone spend the Adzuna and LLM keys. Run it locally (Quick start); `samples/` holds two finished runs.

## 📁 Project structure

```
scout/
  state.py         typed graph state (TypedDict)
  schemas.py       Pydantic models: input, LLM outputs, metrics, brief
  graph.py         StateGraph, the three routing functions, Send fan-out, MemorySaver, Store
  nodes.py         the 9 nodes, the judgement vote and the claim check
  tools.py         Adzuna client (retries) + search_jobs @tool
  adzuna_usage.py  disk cache of Adzuna responses, per-run call cap, persistent call counter
  analysis.py      all numbers: dedupe, pay, skills, demand, batching, grounding
  planning.py      rules around the LLM: ambiguity, plan checks, plan review, broadening, tool-call checks
  memory.py        long-term memory: a LangGraph Store saved to disk (saved defaults)
  brief.py         insight statements, judgement checks, assembly, Markdown
  llm.py           LLM interface, structured output with retry, provider setup
  prompts.py       all prompts
  reference.py     static tables: Adzuna countries, currencies, pay bands, skill aliases
  config.py        settings from .env, thresholds
  cli.py           command line, pause/resume loop, output files; build_agent() is shared with the app
app.py             demo web app (Streamlit): saved briefs, or a run with the pause as a form
.streamlit/        app theme and server settings (local only, no usage statistics)
tests/             185 offline tests with a scripted LLM and a fake Adzuna API
samples/           the two sample runs (see "Sample runs")
outputs/           your runs (git-ignored)
WRITEUP.md         one-page write-up: architecture, human in the loop, failure modes, what's next
docs/              README screenshot
```

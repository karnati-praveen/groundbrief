# Sample runs

Two finished runs, one per path through the graph. Each folder holds what a run
writes to `outputs/`, plus the terminal output:

| File | What it is |
|---|---|
| `brief.md`, `brief.json` | The brief (Markdown and the Pydantic `MarketBrief` as JSON) |
| `metrics.json` | Every figure, computed in Python (`analysis.py`) |
| `postings.json` | The postings behind the figures. Tracking parameters (which carry the Adzuna app id) are stripped from the links by `tools.clean_job_url` |
| `console.txt` | What the CLI printed, including the questions, the typed answers and the plan review |

| Run | Path through the graph | Postings analysed | Outlook |
|---|---|---|---|
| [Data Analyst, Bangalore](data-analyst-bangalore/brief.md) | intake -> plan -> **review_plan (pause)** -> fetch -> extract_skills x3 (parallel) -> analyse -> brief | 73 of 63 to 99 open on Adzuna | Competitive (3 of 3 draws) |
| [Engineer, Texas](engineer-texas/brief.md) | intake -> **clarify (pause)** -> plan -> **review_plan (pause)** -> fetch -> extract_skills x6 (parallel) -> analyse -> brief | 133 of 1,264 to 1,641 open on Adzuna | Competitive (3 of 3 draws) |

## How they were made

- **Data from the live Adzuna API.** The Bangalore pages come from the first live run
  (4 calls), the Texas pages from a live run of "Engineer, Texas" with the clarify pause and
  the plan review (3 calls; it dropped "Software Development Engineer" at the review to save a
  call). Each page fetched is cached in `.cache/adzuna/responses/`.
- **Briefs rebuilt on the final code with no Adzuna calls.** Both runs were then repeated with
  `--cache-only --review-plan`: the call cap is 0, so every page had to come from the cache.
  The LLM (`deepseek-v4.1-flash` through an OpenAI-compatible gateway) was called live.
- **The person at the terminal was a script.** A short script called the real CLI (`cli.run`)
  and typed the answers: fixed answers for the clarifying questions, and at the plan review
  it kept the titles whose pages were cached. That is why both briefs say "Search plan edited
  by the user": the model proposed a title with no cached page (for example "Business
  Intelligence Analyst"), and the edit kept the run at 0 calls.

## Re-run them (no Adzuna calls)

```powershell
python -m scout --role "Data Analyst" --location "Bangalore" --cache-only --review-plan
python -m scout --role "Engineer" --location "Texas" --cache-only --review-plan
```

Answer the questions in the terminal. At the plan review, keep to titles that are cached,
or the search for that title is skipped and the run notes say so:

| Run | Cached titles (location, last 30 days) |
|---|---|
| Data Analyst, Bangalore | `Data Analyst; Data Analytics Analyst; Business Data Analyst; Reporting Analyst` |
| Engineer, Texas | `Software Engineer; Software Developer; Full Stack Developer` |

Without a terminal, give the answers and the plan decision as files:

```powershell
python -m scout --role "Engineer" --location "Texas" --cache-only --review-plan `
  --answers-file samples/engineer_texas_answers.json --plan-file samples/engineer_texas_plan.json
```

The model writes the questions, the plan and the wording afresh each run, so they can differ
from the samples even at temperature 0. With the same titles, the same cached pages give the
same posting, employer and pay figures; skill counts can move by a posting or two, because
skills are extracted by the model.

## What to check

Data Analyst, Bangalore (clear request):
- No questions: `[done] intake` is followed by `[done] plan`.
- Market size versus sample: Adzuna lists 63 to 99 open postings (the largest single-title count to the sum over titles); the brief analyses the newest 73, and the recency insight is marked Low because the sample was fetched newest first.
- Pay is INR per year from only 4 postings that disclose it, so the pay insight is Low confidence.
- Skill shares are over the 29 postings whose snippet names any skill. Skills named in only one posting are left out of the recommended list.
- `Johnson & Johnson` (2 postings) and `J&J Family of Companies` (2) are counted as one employer, with 4.

Engineer, Texas (ambiguous request):
- The run pauses after `intake` with questions (`console.txt`); the answers and the refined role ("Software Engineer") are in the run notes.
- At the plan review the titles are edited before any Adzuna call; the run notes show the proposed plan and the plan as run.
- Six skill-extraction chunks of up to 25 postings run in parallel (LangGraph `Send`).
- The recommended title stays "Software Engineer": with no seniority requested, titles such as "Senior Software Engineer" are not offered to the model.

Both:
- The outlook shows how many of 3 independent judgement draws chose it.
- The run notes say what the claim check (a second model pass) found, and what was rewritten.

## Interview walkthrough

1. `streamlit run app.py`, **Saved brief**: the samples are listed first. Show the outlook, the KPI tiles (postings analysed against the open market) and the charts.
2. Trace one figure: the median pay in `brief.md` -> `metrics.json` (`pay.median`) -> the postings in `postings.json` that have `salary_min`/`salary_max` and `salary_is_predicted: false`.
3. **Run the agent** with cache only on: "Engineer, Texas" pauses at `clarify` (form), then at `review_plan` (form), then runs. Each node turns green as it finishes.
4. `python -m pytest`: the same paths offline with a scripted LLM and a fake Adzuna API.

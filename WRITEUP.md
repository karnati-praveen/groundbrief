# Groundbrief (talent-market scout agent): one-page write-up

## Architecture

A LangGraph `StateGraph` over one typed state (`ScoutState`, a TypedDict; notes, warnings and
skill results use `operator.add` reducers so parallel branches can append):

`intake -> [clarify] -> plan -> [review_plan] -> fetch <-> broaden -> extract_skills x N -> analyse -> brief`

- **Three conditional edges.** `route_after_intake` (ambiguous? pause), `route_after_plan` (review
  the plan?), `fan_out_after_fetch` (too few postings: broaden, at most twice; else one `Send` per
  25 postings, so skill extraction runs in parallel and `analyse` merges the results).
- **Split of work.** The LLM does judgement and extraction: is the request ambiguous, the search
  plan, which `search_jobs` calls to make, skills per posting, broadening ideas, and the summary,
  implications, title and outlook. Python does every number: dedupe, pay normalisation,
  percentiles, shares, confidence levels, market size. The brief's statements are written by code;
  the LLM only adds judgement around them.
- **The tool.** `search_jobs` is a LangChain `@tool` bound with `bind_tools`. The model proposes
  calls; code forces each onto the plan (country, location, dates) and caps them, because the
  Adzuna key has 25 calls in total. A disk cache, a per-run cap of 4 and a persistent counter
  protect that quota; `--cache-only` makes no calls at all.
- **Memory.** `MemorySaver` checkpoints each thread (the pauses resume on it); a LangGraph `Store`
  saved to disk keeps the user's currency and pay period between runs (`--remember`).

## Human in the loop

- **Pause 1, `clarify`.** When the request is ambiguous (the LLM's judgement, plus a rule for one-word
  generic titles such as "Engineer"), `interrupt()` returns 1-3 questions. The caller resumes the
  same thread with `Command(resume=answers)`, and the LLM folds the answers into a sharper request.
- **Pause 2, `review_plan`** (optional). It shows the titles, location and dates before any Adzuna
  call, to approve or edit. Edits are validated (at most 4 titles, dates clamped to 7-60 days), and
  end of input never counts as approval.
- Both pauses sit where a wrong guess is expensive: answering the wrong question, or spending scarce
  calls on the wrong search. The CLI asks in the terminal; the web app shows a form for each.

## Design choices worth defending

- **"Why use an LLM for analysis?"** It does no analysis. Every figure comes from `analysis.py`,
  which makes no LLM calls. LLM text is checked in code: a figure not in the facts, or a size in
  words, is rejected and retried; titles must come from a candidate list; skills must appear in
  the posting text.
- **"Batching over 200 postings never happens live."** True with a 4-call cap (at most about 200
  postings). It is still exact map-reduce over batches of 100, tested offline against one pass. The
  live map-reduce is the parallel skill extraction (`Send`), which runs on every sample.
- **"Tool calling is thin."** On purpose: free tool use would spend the quota. The model chooses the
  calls and their sizes; code only holds them to the approved plan and drops repeats.
- **A checked judgement.** At temperature 0 the same 73 postings still drew Competitive, Competitive,
  then Favourable. So the judgement is drawn 3 times in parallel and the outlook is the majority
  (the brief says how many of the 3 chose it). A second model pass then flags claims the facts cannot back
  ("above the state average"); the draft is rewritten once, and sentences still flagged are cut.

## Failure modes

- **Snippets, not full ads.** Adzuna returns about 500 characters per posting, so skill counts are lower
  bounds. Shares are taken over postings that name any skill.
- **The sample is the newest postings.** Adzuna's own counts give the market size (a range, since titles
  overlap), reported apart from the sample. Recency is marked Low confidence when the sample is incomplete.
- **Pay.** Few postings disclose pay (4 of 73 in Bangalore). Adzuna's estimates are excluded, the pay
  period is inferred from text and amounts, and exchange rates are static.
- **Not repeatable.** Questions, plans and wording vary between runs; the figures and the voted outlook
  are stable. The claim checker is a model too, so it can miss or over-flag. It is bounded and logged.
- **Heuristics.** Dedupe can merge two real openings with the same title, company and location; employer
  aliases are a hand table; work mode is keyword-based; a specific role in a broad region ("Data
  Analyst, Texas") is not asked about the city.
- **Process.** `MemorySaver` lives in one process, so a pause resumes only in the same CLI run or browser tab.

## What's next

- Full job descriptions (another source, or the posting page) for complete skill lists.
- A persistent checkpointer (`SqliteSaver` or Postgres) and the LangGraph server, so a paused run can
  be resumed later and by more than one user.
- Trends: keep each run's metrics in the `Store` and report change since the last run. Adzuna's history
  and histogram endpoints could add market-wide pay, at one call each.
- An evaluation set: hand-labelled postings to measure skill-extraction precision and recall, and a
  fixed set of briefs to catch regressions in the judgement and the claim check.

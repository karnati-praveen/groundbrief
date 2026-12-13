# Groundbrief (talent-market scout agent): one-page write-up

## Architecture

A LangGraph `StateGraph` over one typed state, `ScoutState` (a TypedDict; `operator.add` reducers let
parallel branches append notes, warnings and skill results). `MemorySaver` checkpoints each thread; a
LangGraph `Store` keeps the user's currency and pay period between runs.

intake → [clarify] → plan → [review_plan] → fetch ⇄ broaden → extract_skills ×N → analyse → brief

- **Routing lives in the graph.** `route_after_intake`: ambiguous request, so pause. `route_after_plan`:
  show the plan first? `fan_out_after_fetch`: too few postings, so broaden (at most twice); otherwise
  one `Send` per 25 postings, so skill extraction runs in parallel and `analyse` merges the results.
- **The model judges, Python counts.** The LLM judges ambiguity, plans the search, chooses the
  `search_jobs` calls, reads the postings for skills and writes the summary, title and outlook. Every
  figure comes from `analysis.py`, which makes no LLM calls, so each one traces back to the postings.
  Model text is checked in code: a figure not in the facts is rejected and retried, titles come from a
  candidate list, skills must appear in the posting.
- **Tool calling under a budget.** `search_jobs` is a LangChain `@tool` bound with `bind_tools`. The
  model proposes the calls; code holds them to the approved plan, drops repeats and caps them. The
  Adzuna key allows 25 calls in total, so a disk cache, a cap of 4 per run and a counter protect it.
- **A checked judgement.** At temperature 0 the same 73 postings still drew Competitive twice, then
  Favourable, so the judgement is drawn 3 times and the outlook is the majority. A second model pass
  flags claims the facts cannot back; the draft is rewritten once and sentences still flagged are cut.

## Human in the loop

- **Pause 1, `clarify`.** If the request is ambiguous (the model's judgement, plus a rule for one-word
  titles such as "Engineer"), `interrupt()` returns 1-3 questions. `Command(resume=answers)` on the same
  thread runs the node again, `interrupt()` returns the answers, and the model sharpens the request.
- **Pause 2, `review_plan`** (optional). Shows titles, location and dates before any Adzuna call, to
  approve or edit (at most 4 titles, 7-60 days); end of input never counts as approval.
- Both sit where a wrong guess is expensive: the wrong question, or scarce calls on the wrong search.

## Failure modes

- **Snippets, not full ads.** About 500 characters per posting, so skill counts are lower bounds.
- **The sample is the newest postings.** Market size uses Adzuna's own counts (a range, as titles
  overlap); recency describes only the sample, so it is Low confidence when the sample is incomplete.
- **Thin pay data.** 4 of 73 Bangalore postings disclose pay. Adzuna's estimates are left out, the pay
  period is inferred, and exchange rates are static.
- **Not repeatable.** Questions, plans and wording vary between runs; figures and the voted outlook are
  stable. The claim checker is a model too, so it can miss or over-flag.
- **Batching over 200 postings never runs live** (the 4-call cap fetches at most 200); it is exact
  map-reduce over batches of 100, tested offline against a single pass.
- **Heuristics.** Dedupe can merge two real openings with the same title, employer and location;
  employer aliases are a hand table; work mode is keyword-based. `MemorySaver` lives in one process,
  so a pause resumes only in the same run or browser tab.

## What's next

- Full job descriptions for complete skills; a persistent checkpointer (`SqliteSaver`) so a paused run
  can resume later; trends from each run's metrics kept in the `Store`; and an evaluation set
  (hand-labelled postings, fixed briefs) to measure skill extraction and catch judgement regressions.

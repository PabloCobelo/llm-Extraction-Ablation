# LLM Extraction Ablation — Design Document

**Date:** 2026-07-30
**Status:** Approved by owner
**Goal:** A portfolio project answering one question with evidence: of everything people do to improve LLM document extraction, what actually earns its keep, and what does it cost? Built by a recent AI graduate targeting junior AI Engineer roles. Hard constraints: **zero cost**, **reproducible on a free tier**, prefer *narrow-and-finished* over *broad-and-endless*.

## 1. What it is

A measured study, not a tool. The deliverable is the **finding**; the code exists to make the finding trustworthy and reproducible.

Five extraction configurations are run over the same public receipt dataset. Each configuration adds exactly one technique to the previous one, so the marginal contribution of each technique is isolated. Results are reported as a single ablation table with paired confidence intervals, plus a short taxonomy of the errors that survive the best configuration.

The repository **is** the deliverable: README with tables, charts, and written findings. No web app.

Repo, README, code, and comments in **English** (target market: international).

## 2. Out of scope

Deliberately excluded, and the README should say so:

- **Multiple providers.** Free tiers change without notice; a cross-provider ranking is unreproducible within months. One provider, many strategies.
- **Fine-tuning.** Different question, different cost profile.
- **OCR engines.** The vision model reads the image directly; comparing OCR pipelines is a separate study.
- **Any web app or dashboard.** A study is read, not operated.
- **Image resolution as a rung.** Interesting, but it doubles the run matrix. Noted in the README as future work.

## 3. Dataset

**SROIE** (ICDAR 2019 Robust Reading Challenge, Task 3 — Scanned Receipts OCR and Information Extraction), via Hugging Face, licensed **CC-BY-4.0**. Attribution goes in the README.

- ~987 real scanned receipts, English.
- Four annotated fields: `company`, `date`, `address`, `total`.

**Sampling:** a fixed random sample of **150 receipts**, drawn with a hard-coded seed and written to a committed manifest file. The manifest — not the seed — is the source of truth, so a future change to the sampling code cannot silently change which receipts the published numbers refer to.

**Pilot:** the pipeline is first validated end-to-end on **25 receipts** before committing quota to the full 150.

> **Assumption to verify in Phase 1:** the exact shape of the SROIE annotations (field names, value formatting, encoding of missing fields) has not been inspected first-hand. The first implementation task is to load the data, print real examples, and correct this document if the annotations differ from what is assumed here. Do not build scoring rules on the assumptions below without looking at the data first.

## 4. The ablation ladder

Each rung adds exactly one technique. Every rung runs on the identical 150 receipts.

| # | Config | Adds | What it isolates |
|---|---|---|---|
| 1 | `baseline` | Plain prompt, free-form text answer, parsed heuristically | The floor: what you get with no engineering |
| 2 | `json_prompt` | Asks for JSON in the prompt, parsed with `json.loads` | Does merely *asking* for structure help? |
| 3 | `schema` | Native structured output (`response_schema` with a Pydantic model) | Does *enforcing* structure beat asking for it? |
| 4 | `fewshot` | Three worked examples added to the prompt | Do examples add anything once structure is guaranteed? |
| 5 | `retry` | One retry when the result fails validation | Does a cheap retry buy accuracy, and at what cost? |

Configurations are **declarative data**, not branching code: a config is a record of prompt template, whether a schema is attached, example count, and retry policy. The runner reads a config; it does not know the names of individual rungs. Adding a sixth rung must not require touching the runner.

## 5. Metrics

Per configuration:

- **Field-level accuracy**, reported per field *and* overall. Fields are reported separately because they behave differently — `total` and `date` are short and normalizable, `address` is long and messy. A single averaged number would hide exactly the differences worth reporting.
- **Parse failure rate** — the share of documents that yielded no usable structured record at all. This is the metric the `schema` rung is expected to move, and it is invisible in an accuracy average.
- **Tokens in / out**, from the API response usage metadata.
- **Latency**, wall-clock per call, reported as median and p90 rather than mean.
- **Estimated cost**, computed from published per-token pricing at a stated date. Clearly labelled as estimated: the study runs on a free tier and spends no money.

## 6. Statistics

Every configuration runs on the same documents, so comparisons are **paired**. This is the methodological core of the study and its main differentiator.

- Report a **paired bootstrap 95% confidence interval on the difference between consecutive rungs**, not just each rung's own accuracy. The claim to support is "the schema adds 4.2 points, 95% CI [1.8, 6.5]", not "the schema helps".
- Resample **documents**, not individual field comparisons: the four fields of one receipt are not independent observations, and treating them as such would produce intervals that are too narrow.
- **10,000 bootstrap iterations**, with the seed hard-coded and reported alongside the intervals.
- Where an interval crosses zero, say plainly that the technique did not demonstrate a benefit at this sample size. A negative result is a result.

## 7. Scoring and normalization

**This is where the study lives or dies.** `"TOTAL: $12.00"`, `"12.00"` and `"12"` are the same answer; if matching rules are implicit, every percentage in the report is meaningless. The rules are therefore explicit, unit-tested, and documented in the README.

Starting rules, to be confirmed against real data in Phase 1:

- **`total`** — strip currency symbols and thousands separators, normalize decimal separator, compare as float with a tolerance of 0.01.
- **`date`** — parse from a known set of formats to ISO `YYYY-MM-DD`, then compare exactly. A date that cannot be parsed counts as wrong, not as missing.
- **`company`** — casefold, collapse whitespace, strip punctuation, compare exactly.
- **`address`** — casefold and collapse whitespace, then report **both** exact match and a **Jaccard similarity over whitespace-separated tokens**, counted as correct at a threshold stated in the README. Exact match on a long messy address is expected to be near zero and would make the field look uninformative when it is not. Both numbers are published so a reader can judge the threshold rather than take it on trust.

`scoring` is a pure module: no I/O, no API calls, fully unit-tested against hand-written cases including the awkward ones.

## 8. Architecture

```
src/
├── data.py       # loads SROIE, normalizes ground truth, fixed-seed sampling → manifest
├── configs.py    # the ladder as declarative records
├── runner.py     # executes (config × document); on-disk cache; resumable; backoff
├── scoring.py    # PURE: normalization + field matching
├── stats.py      # PURE: paired bootstrap, confidence intervals
└── report.py     # renders tables and charts into results/ and the README
scripts/
└── run_study.py  # spends quota; never run by CI or tests
tests/            # deterministic, zero API calls
results/          # committed outputs: raw cache summary, tables, charts
```

The LLM client is **injected**, never constructed inside a module, so the whole pipeline is testable without spending quota. This pattern is carried over deliberately from Invoice Insights, where it is what made a full test suite possible on a free tier.

## 9. Quota and caching

The binding constraint is the free tier: 5 configs × 150 receipts = **750 calls**, which does not fit in one day.

The cache is therefore **part of the design, not an optimization**:

- Every result is persisted on disk keyed by `(config_id, document_id)`, storing the raw response, usage metadata, and latency.
- The runner **resumes**: re-running after a quota exhaustion picks up exactly where it stopped and re-requests nothing.
- No call is ever paid for twice on the machine holding the cache. The cache itself is **not committed** — raw responses are bulky and regenerable — so the published artefact is the derived tables and charts in `results/`, not the raw responses. A checkout on a fresh machine can reproduce the study, but must re-spend the quota to do so.
- Transient failures (429 and 5xx) retry with backoff; a document that still fails is recorded as a failure and the run **continues** rather than discarding completed work.

The last two points are lessons carried directly from Invoice Insights, where a run that aborted on one document threw away everything measured before it.

## 10. Error handling

- **A document the API will not serve** is recorded as `unreachable` and excluded from accuracy denominators, with the count reported. It is not silently counted as a failure — that would understate accuracy and overstate the parse failure rate.
- **A malformed model response** *is* a result: it counts as a parse failure. That is the phenomenon being measured, not an error.
- **A partial study** must announce itself. Any report generated from an incomplete run states how many documents and configurations it covers, so a number measured over 40 receipts can never be quoted as if it covered 150.

## 11. Testing

Same discipline as Invoice Insights: every test deterministic, **zero API calls**, CI runs the full suite with no key.

- `scoring` and `stats` are pure and tested directly, including the awkward normalization cases.
- The runner is tested against a fake client, covering cache hits, resumption after interruption, and the failure paths.
- `scripts/run_study.py` spends quota and is never run by CI or pytest.

## 12. Deliverable

The README leads with the finding, not the setup:

1. **The headline** — the ablation table, and one sentence saying what earned its keep.
2. **The chart** — accuracy by rung with confidence intervals.
3. **Cost and latency** — what each point of accuracy cost.
4. **Where it still fails** — the short error taxonomy over the best configuration's residual errors.
5. **Method** — dataset, sampling, normalization rules, statistical treatment.
6. **Limitations** — sample size, single provider, single dataset, estimated (not incurred) costs.

Section 6 is not an apology. Stating the limits of a result is what separates a measurement from a marketing claim, and it is the same instinct that the accompanying thesis work applied to patient-grouped validation.

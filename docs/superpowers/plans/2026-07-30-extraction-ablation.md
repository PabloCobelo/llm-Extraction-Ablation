# Extraction Ablation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure what each technique in an LLM document-extraction pipeline actually contributes, on real scanned receipts, with paired confidence intervals — and publish the finding.

**Architecture:** Five declarative configurations run over the same 150 SROIE receipts through one runner that caches every result on disk and resumes after quota exhaustion. Scoring and statistics are pure modules with no I/O, so the whole analysis is unit-testable without an API key. The repository is the deliverable: `results/` holds committed tables and charts, and the README leads with the finding.

**Tech Stack:** Python 3.12, `google-genai`, Pydantic v2, `datasets` (Hugging Face), pandas, matplotlib, pytest.

**Spec:** `docs/superpowers/specs/2026-07-30-extraction-ablation-design.md`

## Global Constraints

- Python 3.12. Create the venv at `.venv/`; run tools as `.venv/Scripts/python.exe -m pytest` on Windows.
- Model name is `gemini-2.5-flash` throughout.
- Every test is deterministic and makes **zero** API calls. Anything that spends quota lives in `scripts/` and is never run by CI or pytest.
- The LLM client is **injected** into every function that needs it. No module constructs a client internally.
- `scoring.py` and `stats.py` stay pure: no I/O, no API calls, no global state.
- All code, comments, docs, and user-facing copy in **English**.
- Sample size: **150** receipts for the full study, **25** for the pilot.
- Bootstrap: **10,000** iterations, seed **20260730**.
- Never commit `cache/` or `data/raw/`. Do commit everything under `results/`.

---

### Task 1: Scaffolding, and look at the actual data

**Files:**
- Create: `requirements.txt`
- Create: `docs/dataset-notes.md`
- Create: `scripts/inspect_dataset.py`

**Interfaces:**
- Produces: a written record of SROIE's real annotation shape, which every later task depends on.

**Why this is first:** the spec states, explicitly, that SROIE's annotation format was never inspected first-hand. Every normalization rule in Task 3 is a guess until this task replaces it with an observation. Do not skip ahead.

- [ ] **Step 1: Create the virtual environment and dependency list**

Create `requirements.txt`:

```
google-genai>=1.0
pydantic>=2.7
datasets>=3.0
pandas>=2.0
matplotlib>=3.8
pytest>=8.0
```

Then:

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

- [ ] **Step 2: Write the inspection script**

Create `scripts/inspect_dataset.py`:

```python
"""One-off: print what SROIE annotations actually look like.

No API calls, but it downloads the dataset, so it is not run by CI.
Run manually:

    .venv/Scripts/python.exe scripts/inspect_dataset.py
"""

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasets import load_dataset

DATASET_ID = "jsdnrs/ICDAR2019-SROIE"


def main() -> None:
    dataset = load_dataset(DATASET_ID, split="train")
    print(f"Rows: {len(dataset)}")
    print(f"Columns: {dataset.column_names}\n")

    print("=== First three rows, non-image columns ===")
    for index in range(3):
        row = dataset[index]
        printable = {
            key: value for key, value in row.items() if key != "image"
        }
        print(json.dumps(printable, indent=2, ensure_ascii=False)[:1500])
        print("-" * 60)

    print("\n=== Which fields are present, and how often ===")
    counter: Counter = Counter()
    for index in range(min(100, len(dataset))):
        row = dataset[index]
        for key, value in row.items():
            if key == "image":
                continue
            if value not in (None, "", [], {}):
                counter[key] += 1
    for key, count in counter.most_common():
        print(f"  {key}: {count}/100 non-empty")


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Run it and read the output**

Run: `.venv/Scripts/python.exe scripts/inspect_dataset.py`

Expected: row count near 987, the column names, and three real annotation records.

- [ ] **Step 4: Write down what you saw**

Create `docs/dataset-notes.md` recording, with real values copied from the output:

- The exact dataset id and split used.
- The exact column names holding the four target fields.
- One real example value for each of `company`, `date`, `address`, `total` — copied verbatim, including any currency symbols, casing, and line breaks.
- The date formats observed.
- How missing fields are encoded (absent key? empty string? `None`?).
- Anything surprising.

- [ ] **Step 5: Correct the spec if reality disagrees**

Compare `docs/dataset-notes.md` against Section 7 of the spec. If the real
values differ from the assumed normalization rules — a different date
format, totals with a currency prefix, addresses containing newlines —
**edit the spec now** and note what changed. Task 3 builds on whichever
version is correct.

- [ ] **Step 6: Commit**

```bash
git add requirements.txt scripts/inspect_dataset.py docs/
git commit -m "docs: record SROIE's real annotation shape"
```

---

### Task 2: `data.py` — deterministic sampling and a committed manifest

**Files:**
- Create: `src/__init__.py` (empty)
- Create: `src/data.py`
- Create: `tests/__init__.py` (empty)
- Create: `tests/test_data.py`
- Create: `.github/workflows/ci.yml`

**Interfaces:**
- Consumes: the column names recorded in `docs/dataset-notes.md`.
- Produces:
  - `TARGET_FIELDS: tuple[str, ...]` — `("company", "date", "address", "total")`
  - `sample_document_ids(all_ids: list[str], size: int, seed: int) -> list[str]`
  - `write_manifest(path: Path, document_ids: list[str]) -> None`
  - `read_manifest(path: Path) -> list[str]`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_data.py`:

```python
import pytest

from src.data import (
    TARGET_FIELDS,
    read_manifest,
    sample_document_ids,
    write_manifest,
)


def test_target_fields_are_the_four_sroie_fields():
    assert TARGET_FIELDS == ("company", "date", "address", "total")


def test_sampling_is_deterministic_for_a_given_seed():
    ids = [f"doc_{index:03d}" for index in range(100)]

    first = sample_document_ids(ids, size=10, seed=20260730)
    second = sample_document_ids(ids, size=10, seed=20260730)

    assert first == second
    assert len(first) == 10
    assert len(set(first)) == 10  # no duplicates


def test_a_different_seed_gives_a_different_sample():
    ids = [f"doc_{index:03d}" for index in range(100)]

    assert sample_document_ids(ids, 10, seed=1) != sample_document_ids(ids, 10, seed=2)


def test_sampling_does_not_depend_on_input_order():
    """The same documents must be chosen however the source lists them."""
    ids = [f"doc_{index:03d}" for index in range(100)]

    forward = sample_document_ids(ids, 10, seed=20260730)
    backward = sample_document_ids(list(reversed(ids)), 10, seed=20260730)

    assert sorted(forward) == sorted(backward)


def test_asking_for_more_than_exists_raises():
    with pytest.raises(ValueError):
        sample_document_ids(["a", "b"], size=5, seed=1)


def test_manifest_round_trips(tmp_path):
    path = tmp_path / "manifest.json"
    ids = ["doc_003", "doc_001", "doc_002"]

    write_manifest(path, ids)

    assert read_manifest(path) == ids  # order preserved exactly


def test_manifest_is_human_readable(tmp_path):
    """A reviewer must be able to see which documents the study used."""
    path = tmp_path / "manifest.json"
    write_manifest(path, ["doc_001"])

    assert "doc_001" in path.read_text(encoding="utf-8")
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_data.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.data'`

- [ ] **Step 3: Write the implementation**

Create `src/__init__.py` (empty) and `tests/__init__.py` (empty), then `src/data.py`:

```python
"""Dataset access and the sampling that fixes which receipts the study used.

Sampling is sorted before shuffling so the chosen sample depends only on the
document ids and the seed, never on the order the source happened to return
them in. Without that, a dataset library upgrade could silently change which
receipts the published numbers refer to.
"""

import json
from pathlib import Path
from random import Random

TARGET_FIELDS: tuple[str, ...] = ("company", "date", "address", "total")


def sample_document_ids(all_ids: list[str], size: int, seed: int) -> list[str]:
    """Choose `size` document ids reproducibly."""
    if size > len(all_ids):
        raise ValueError(
            f"Asked for {size} documents but only {len(all_ids)} are available."
        )
    ordered = sorted(all_ids)
    Random(seed).shuffle(ordered)
    return ordered[:size]


def write_manifest(path: Path, document_ids: list[str]) -> None:
    """Persist the sample as the study's source of truth.

    The manifest, not the seed, is what later runs read. A change to the
    sampling code must never be able to move the published numbers.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"document_ids": document_ids}, indent=2) + "\n",
        encoding="utf-8",
    )


def read_manifest(path: Path) -> list[str]:
    return list(json.loads(path.read_text(encoding="utf-8"))["document_ids"])
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_data.py -v`
Expected: PASS — 7 tests.

- [ ] **Step 5: Add CI**

Create `.github/workflows/ci.yml`:

```yaml
name: CI

on:
  push:
    branches: [main]
  pull_request:

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
          cache: pip

      - name: Install dependencies
        run: pip install -r requirements.txt

      # No API key: every test is deterministic and makes zero API calls.
      # The scripts that spend quota live in scripts/ and never run here.
      - name: Run tests
        run: pytest -v
```

- [ ] **Step 6: Commit**

```bash
git add src/ tests/ .github/
git commit -m "feat: add deterministic document sampling and CI"
```

---

### Task 3: `scoring.py` — normalization and field matching

**Files:**
- Create: `src/scoring.py`
- Create: `tests/test_scoring.py`

**Interfaces:**
- Consumes: `TARGET_FIELDS` from Task 2; the real formats recorded in `docs/dataset-notes.md`.
- Produces:
  - `normalize_total(raw: str | None) -> float | None`
  - `normalize_date(raw: str | None) -> str | None`
  - `normalize_text(raw: str | None) -> str`
  - `jaccard(left: str, right: str) -> float`
  - `ADDRESS_JACCARD_THRESHOLD: float`
  - `score_field(field: str, expected: str, actual: str | None) -> bool`
  - `score_record(expected: dict, actual: dict | None) -> dict[str, bool]`

**Why this task carries the most tests:** every percentage the study publishes is produced here. If `"TOTAL: $12.00"` and `"12.00"` do not compare equal, the headline numbers are noise.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_scoring.py`:

```python
import pytest

from src.scoring import (
    ADDRESS_JACCARD_THRESHOLD,
    jaccard,
    normalize_date,
    normalize_text,
    normalize_total,
    score_field,
    score_record,
)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("12.00", 12.0),
        ("$12.00", 12.0),
        ("RM 12.00", 12.0),
        ("1,234.56", 1234.56),
        ("TOTAL: 12.00", 12.0),
        ("12", 12.0),
        ("  12.00  ", 12.0),
    ],
)
def test_totals_normalize_past_currency_and_separators(raw, expected):
    assert normalize_total(raw) == pytest.approx(expected)


@pytest.mark.parametrize("raw", [None, "", "n/a", "not a number"])
def test_unparseable_totals_return_none(raw):
    assert normalize_total(raw) is None


def test_totals_within_a_cent_are_the_same_answer():
    assert score_field("total", "12.00", "12.004") is True


def test_totals_differing_by_more_than_a_cent_are_wrong():
    assert score_field("total", "12.00", "12.50") is False


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("2018-06-25", "2018-06-25"),
        ("25/06/2018", "2018-06-25"),
        ("25-06-2018", "2018-06-25"),
        ("25 Jun 2018", "2018-06-25"),
    ],
)
def test_dates_normalize_to_iso(raw, expected):
    assert normalize_date(raw) == expected


@pytest.mark.parametrize("raw", [None, "", "sometime", "99/99/9999"])
def test_unparseable_dates_return_none(raw):
    assert normalize_date(raw) is None


def test_an_unparseable_date_counts_as_wrong_not_as_missing():
    """Silently excusing a date the model mangled would inflate accuracy."""
    assert score_field("date", "2018-06-25", "sometime") is False


def test_text_normalization_ignores_case_punctuation_and_whitespace():
    assert normalize_text("  ACME  Corp.,  Ltd. ") == normalize_text("acme corp ltd")


def test_text_normalization_flattens_newlines():
    assert normalize_text("LINE ONE\nLINE TWO") == normalize_text("line one line two")


def test_normalizing_none_gives_an_empty_string():
    assert normalize_text(None) == ""


def test_jaccard_is_one_for_identical_token_sets():
    assert jaccard("no 1 jalan besar", "no 1 jalan besar") == pytest.approx(1.0)


def test_jaccard_is_zero_for_disjoint_token_sets():
    assert jaccard("alpha beta", "gamma delta") == pytest.approx(0.0)


def test_jaccard_of_two_empty_strings_is_zero_not_an_error():
    assert jaccard("", "") == pytest.approx(0.0)


def test_a_close_enough_address_counts_as_correct():
    expected = "NO 1 JALAN BESAR, 12345 KUALA LUMPUR"
    actual = "No. 1 Jalan Besar, 12345 Kuala Lumpur"
    assert jaccard(normalize_text(expected), normalize_text(actual)) >= ADDRESS_JACCARD_THRESHOLD
    assert score_field("address", expected, actual) is True


def test_a_wholly_different_address_is_wrong():
    assert score_field("address", "NO 1 JALAN BESAR", "99 SOME OTHER ROAD") is False


def test_company_requires_an_exact_normalized_match():
    assert score_field("company", "ACME CORP", "Acme Corp.") is True
    assert score_field("company", "ACME CORP", "Acme Corporation") is False


def test_a_missing_value_is_always_wrong():
    for field in ("company", "date", "address", "total"):
        assert score_field(field, "anything", None) is False


def test_scoring_an_unknown_field_raises():
    with pytest.raises(KeyError):
        score_field("not_a_field", "a", "b")


def test_score_record_reports_every_field():
    expected = {
        "company": "ACME CORP",
        "date": "2018-06-25",
        "address": "NO 1 JALAN BESAR",
        "total": "12.00",
    }
    actual = dict(expected, total="99.99")

    result = score_record(expected, actual)

    assert set(result) == {"company", "date", "address", "total"}
    assert result["company"] is True
    assert result["total"] is False


def test_a_missing_record_marks_every_field_wrong():
    """A parse failure is not a partial score — nothing was extracted."""
    expected = {
        "company": "ACME CORP",
        "date": "2018-06-25",
        "address": "NO 1 JALAN BESAR",
        "total": "12.00",
    }

    assert score_record(expected, None) == {
        "company": False,
        "date": False,
        "address": False,
        "total": False,
    }
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_scoring.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.scoring'`

- [ ] **Step 3: Write the implementation**

Create `src/scoring.py`:

```python
"""Field normalization and matching. Pure: no I/O, no API calls.

Every percentage the study publishes is produced here, so the rules are
explicit and tested rather than implied. Two values that a human would call
the same answer must compare equal; anything looser would flatter the
models, anything stricter would punish them for formatting.
"""

import re
from datetime import datetime

TOTAL_ABS_TOLERANCE = 0.01
ADDRESS_JACCARD_THRESHOLD = 0.80

_DATE_FORMATS = (
    "%Y-%m-%d",
    "%d/%m/%Y",
    "%d-%m-%Y",
    "%d %b %Y",
    "%d %B %Y",
    "%m/%d/%Y",
)

_NUMBER_PATTERN = re.compile(r"-?\d[\d,]*\.?\d*")
_PUNCTUATION_PATTERN = re.compile(r"[^\w\s]")
_WHITESPACE_PATTERN = re.compile(r"\s+")


def normalize_total(raw: str | None) -> float | None:
    """Pull a number out of a total, ignoring currency and separators."""
    if raw is None:
        return None
    match = _NUMBER_PATTERN.search(str(raw))
    if match is None:
        return None
    try:
        return float(match.group().replace(",", ""))
    except ValueError:
        return None


def normalize_date(raw: str | None) -> str | None:
    """Parse a date to ISO YYYY-MM-DD, or None if no known format matches."""
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    for date_format in _DATE_FORMATS:
        try:
            return datetime.strptime(text, date_format).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def normalize_text(raw: str | None) -> str:
    """Casefold, drop punctuation, and collapse all whitespace to spaces."""
    if raw is None:
        return ""
    text = _PUNCTUATION_PATTERN.sub(" ", str(raw))
    return _WHITESPACE_PATTERN.sub(" ", text).strip().casefold()


def jaccard(left: str, right: str) -> float:
    """Token-set overlap. Two empty strings score 0.0, not 1.0.

    Returning 1.0 for two empty strings would score a model that extracted
    nothing as perfectly correct whenever the ground truth was also empty.
    """
    left_tokens = set(left.split())
    right_tokens = set(right.split())
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def _score_total(expected: str, actual: str | None) -> bool:
    expected_value = normalize_total(expected)
    actual_value = normalize_total(actual)
    if expected_value is None or actual_value is None:
        return False
    return abs(expected_value - actual_value) <= TOTAL_ABS_TOLERANCE


def _score_date(expected: str, actual: str | None) -> bool:
    expected_value = normalize_date(expected)
    actual_value = normalize_date(actual)
    return expected_value is not None and expected_value == actual_value


def _score_exact_text(expected: str, actual: str | None) -> bool:
    if actual is None:
        return False
    return normalize_text(expected) == normalize_text(actual)


def _score_address(expected: str, actual: str | None) -> bool:
    if actual is None:
        return False
    overlap = jaccard(normalize_text(expected), normalize_text(actual))
    return overlap >= ADDRESS_JACCARD_THRESHOLD


_SCORERS = {
    "company": _score_exact_text,
    "date": _score_date,
    "address": _score_address,
    "total": _score_total,
}


def score_field(field: str, expected: str, actual: str | None) -> bool:
    """Score one field. Raises KeyError on a field with no rule."""
    return _SCORERS[field](expected, actual)


def score_record(expected: dict, actual: dict | None) -> dict[str, bool]:
    """Score every target field of one document.

    `actual` is None when the model produced nothing parseable. That is a
    total loss, not a partial score: no field was extracted.
    """
    return {
        field: (
            False
            if actual is None
            else score_field(field, expected[field], actual.get(field))
        )
        for field in _SCORERS
    }
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_scoring.py -v`
Expected: PASS. If a date format from `docs/dataset-notes.md` is missing from `_DATE_FORMATS`, add it and add a test for it.

- [ ] **Step 5: Commit**

```bash
git add src/scoring.py tests/test_scoring.py
git commit -m "feat: add field normalization and matching rules"
```

---

### Task 4: `stats.py` — paired bootstrap confidence intervals

**Files:**
- Create: `src/stats.py`
- Create: `tests/test_stats.py`

**Interfaces:**
- Consumes: nothing from earlier tasks; pure numerics.
- Produces:
  - `BOOTSTRAP_ITERATIONS: int` (10000), `BOOTSTRAP_SEED: int` (20260730)
  - `BootstrapResult` — a frozen dataclass with `observed_diff`, `ci_low`, `ci_high`
  - `paired_bootstrap_diff(baseline: list[float], variant: list[float], iterations: int = BOOTSTRAP_ITERATIONS, seed: int = BOOTSTRAP_SEED) -> BootstrapResult`

**The methodological point:** inputs are **per-document** accuracies, and resampling draws documents. The four fields of one receipt are not four independent observations; treating them as such would produce intervals that are too narrow and claims that are too confident.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_stats.py`:

```python
import pytest

from src.stats import BootstrapResult, paired_bootstrap_diff


def test_identical_configurations_show_no_difference():
    scores = [1.0, 0.75, 0.5, 1.0, 0.25] * 10

    result = paired_bootstrap_diff(scores, scores)

    assert result.observed_diff == pytest.approx(0.0)
    assert result.ci_low <= 0.0 <= result.ci_high


def test_a_uniform_improvement_is_detected_with_a_tight_interval():
    baseline = [0.5] * 50
    variant = [0.75] * 50

    result = paired_bootstrap_diff(baseline, variant)

    assert result.observed_diff == pytest.approx(0.25)
    # Every document improves identically, so resampling cannot disagree.
    assert result.ci_low == pytest.approx(0.25)
    assert result.ci_high == pytest.approx(0.25)


def test_a_confident_interval_excludes_zero():
    baseline = [0.0] * 60
    variant = [1.0] * 60

    result = paired_bootstrap_diff(baseline, variant)

    assert result.ci_low > 0.0


def test_a_noisy_wash_produces_an_interval_containing_zero():
    baseline = [1.0, 0.0] * 30
    variant = [0.0, 1.0] * 30

    result = paired_bootstrap_diff(baseline, variant)

    assert result.ci_low <= 0.0 <= result.ci_high


def test_the_same_seed_gives_the_same_interval():
    baseline = [0.2, 0.9, 0.4, 0.7, 1.0] * 10
    variant = [0.5, 0.8, 0.6, 0.9, 0.9] * 10

    first = paired_bootstrap_diff(baseline, variant, seed=7)
    second = paired_bootstrap_diff(baseline, variant, seed=7)

    assert first == second


def test_the_result_is_a_bootstrap_result():
    result = paired_bootstrap_diff([1.0, 0.0], [1.0, 1.0])
    assert isinstance(result, BootstrapResult)


def test_mismatched_lengths_raise():
    """Pairing is the whole point: unequal lists mean the pairing is broken."""
    with pytest.raises(ValueError):
        paired_bootstrap_diff([1.0, 0.0], [1.0])


def test_empty_input_raises():
    with pytest.raises(ValueError):
        paired_bootstrap_diff([], [])
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_stats.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.stats'`

- [ ] **Step 3: Write the implementation**

Create `src/stats.py`:

```python
"""Paired bootstrap over documents. Pure: no I/O, no API calls.

Every configuration runs on the same documents, so the interesting quantity
is the DIFFERENCE between two configurations on the same receipt, not each
configuration's accuracy in isolation. Pairing removes the variance caused
by some receipts simply being harder than others, which is exactly the
variance that would otherwise swamp a few-point effect.

Resampling draws whole documents. The four fields of one receipt are not
independent observations; resampling fields would narrow every interval and
make every claim more confident than the evidence supports.
"""

from dataclasses import dataclass
from random import Random
from statistics import fmean

BOOTSTRAP_ITERATIONS = 10_000
BOOTSTRAP_SEED = 20260730
CONFIDENCE = 0.95


@dataclass(frozen=True)
class BootstrapResult:
    observed_diff: float
    ci_low: float
    ci_high: float


def paired_bootstrap_diff(
    baseline: list[float],
    variant: list[float],
    iterations: int = BOOTSTRAP_ITERATIONS,
    seed: int = BOOTSTRAP_SEED,
) -> BootstrapResult:
    """Confidence interval on `variant - baseline`, resampling documents.

    Both lists hold one accuracy per document, in the same document order.
    """
    if len(baseline) != len(variant):
        raise ValueError(
            f"Paired comparison needs equal lengths, got "
            f"{len(baseline)} and {len(variant)}."
        )
    if not baseline:
        raise ValueError("Cannot bootstrap an empty sample.")

    per_document = [v - b for b, v in zip(baseline, variant)]
    observed = fmean(per_document)

    rng = Random(seed)
    size = len(per_document)
    means = []
    for _ in range(iterations):
        resample = [per_document[rng.randrange(size)] for _ in range(size)]
        means.append(fmean(resample))
    means.sort()

    tail = (1.0 - CONFIDENCE) / 2.0
    low_index = int(tail * iterations)
    high_index = min(int((1.0 - tail) * iterations), iterations - 1)
    return BootstrapResult(
        observed_diff=observed,
        ci_low=means[low_index],
        ci_high=means[high_index],
    )
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_stats.py -v`
Expected: PASS — 8 tests.

- [ ] **Step 5: Commit**

```bash
git add src/stats.py tests/test_stats.py
git commit -m "feat: add paired bootstrap confidence intervals"
```

---

### Task 5: `configs.py` — the ablation ladder

**Files:**
- Create: `src/configs.py`
- Create: `tests/test_configs.py`

**Interfaces:**
- Consumes: `TARGET_FIELDS` from Task 2.
- Produces:
  - `Receipt(BaseModel)` — the Pydantic response schema with `company`, `date`, `address`, `total` as `str`
  - `ExtractionConfig` — frozen dataclass: `id`, `instruction`, `use_schema`, `example_count`, `retry_on_invalid`
  - `LADDER: tuple[ExtractionConfig, ...]` — the five rungs in order
  - `build_prompt(config: ExtractionConfig) -> str`
  - `EXAMPLES: tuple[dict, ...]` — three worked examples

**The key property:** each rung differs from the previous one in exactly one attribute. Task 5's most important test enforces that, because it is what makes the study an ablation rather than five unrelated configurations.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_configs.py`:

```python
from dataclasses import fields as dataclass_fields

from src.configs import EXAMPLES, LADDER, ExtractionConfig, Receipt, build_prompt


def test_the_ladder_has_five_rungs_with_unique_ids():
    assert len(LADDER) == 5
    assert len({config.id for config in LADDER}) == 5


def test_the_ladder_starts_at_the_barest_configuration():
    first = LADDER[0]
    assert first.use_schema is False
    assert first.example_count == 0
    assert first.retry_on_invalid is False


def test_each_rung_changes_exactly_one_thing():
    """This is what makes the study an ablation rather than five guesses.

    If a rung changed two settings at once, its measured gain could not be
    attributed to either of them.
    """
    tracked = [
        field.name
        for field in dataclass_fields(ExtractionConfig)
        if field.name != "id"
    ]
    for previous, current in zip(LADDER, LADDER[1:]):
        changed = [
            name
            for name in tracked
            if getattr(previous, name) != getattr(current, name)
        ]
        assert len(changed) == 1, (
            f"{current.id} changed {changed}; a rung must change one thing"
        )


def test_the_receipt_schema_covers_the_four_target_fields():
    assert set(Receipt.model_fields) == {"company", "date", "address", "total"}


def test_a_prompt_without_examples_contains_none():
    config = next(c for c in LADDER if c.example_count == 0)
    prompt = build_prompt(config)
    assert EXAMPLES[0]["company"] not in prompt


def test_a_prompt_with_examples_contains_them():
    config = next(c for c in LADDER if c.example_count > 0)
    prompt = build_prompt(config)
    for example in EXAMPLES[: config.example_count]:
        assert example["company"] in prompt


def test_every_prompt_names_all_four_fields():
    for config in LADDER:
        prompt = build_prompt(config)
        for field in ("company", "date", "address", "total"):
            assert field in prompt


def test_there_are_at_least_three_examples_available():
    assert len(EXAMPLES) >= 3
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_configs.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.configs'`

- [ ] **Step 3: Write the implementation**

Create `src/configs.py`:

```python
"""The ablation ladder, as data rather than as branching code.

Each rung adds exactly one technique to the one before it, so the gain
measured at a rung is attributable to that technique alone. The runner reads
these records and knows nothing about individual rung names, which is what
lets a sixth rung be added without touching execution code.
"""

import json
from dataclasses import dataclass

from pydantic import BaseModel, Field


class Receipt(BaseModel):
    """The four SROIE fields, doubling as the Gemini response schema.

    Every field is a string, including the total: the study measures what
    the model reports, and coercing to float here would silently repair
    malformed output that the baseline configuration is meant to expose.
    """

    company: str = Field(description="The name of the business issuing the receipt")
    date: str = Field(description="The receipt date")
    address: str = Field(description="The full address of the business")
    total: str = Field(description="The grand total paid")


@dataclass(frozen=True)
class ExtractionConfig:
    id: str
    instruction: str
    use_schema: bool
    example_count: int
    retry_on_invalid: bool


_BARE_INSTRUCTION = (
    "Read this receipt image and report the company, date, address and "
    "total."
)

_JSON_INSTRUCTION = (
    "Read this receipt image and report the company, date, address and "
    "total. Answer with a single JSON object with exactly these keys: "
    '"company", "date", "address", "total". Output nothing else.'
)

EXAMPLES: tuple[dict, ...] = (
    {
        "company": "SUNRISE MINIMARKET SDN BHD",
        "date": "2018-03-14",
        "address": "NO 12 JALAN MELATI, 43000 KAJANG, SELANGOR",
        "total": "27.90",
    },
    {
        "company": "GOLDEN CAFE ENTERPRISE",
        "date": "2018-05-02",
        "address": "LOT 4B GROUND FLOOR, 81100 JOHOR BAHRU",
        "total": "8.50",
    },
    {
        "company": "BINTANG HARDWARE TRADING",
        "date": "2018-09-21",
        "address": "23 LORONG PERUSAHAAN 4, 13600 PERAI, PULAU PINANG",
        "total": "146.35",
    },
)


LADDER: tuple[ExtractionConfig, ...] = (
    ExtractionConfig(
        id="baseline",
        instruction=_BARE_INSTRUCTION,
        use_schema=False,
        example_count=0,
        retry_on_invalid=False,
    ),
    ExtractionConfig(
        id="json_prompt",
        instruction=_JSON_INSTRUCTION,
        use_schema=False,
        example_count=0,
        retry_on_invalid=False,
    ),
    ExtractionConfig(
        id="schema",
        instruction=_JSON_INSTRUCTION,
        use_schema=True,
        example_count=0,
        retry_on_invalid=False,
    ),
    ExtractionConfig(
        id="fewshot",
        instruction=_JSON_INSTRUCTION,
        use_schema=True,
        example_count=3,
        retry_on_invalid=False,
    ),
    ExtractionConfig(
        id="retry",
        instruction=_JSON_INSTRUCTION,
        use_schema=True,
        example_count=3,
        retry_on_invalid=True,
    ),
)


def build_prompt(config: ExtractionConfig) -> str:
    """Render a config's prompt. Pure: same config, same string, always."""
    parts = [config.instruction]
    if config.example_count:
        parts.append("\nHere are worked examples of the expected answer:\n")
        for example in EXAMPLES[: config.example_count]:
            parts.append(json.dumps(example, ensure_ascii=False))
    return "\n".join(parts)
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_configs.py -v`
Expected: PASS — 8 tests. Note the `baseline` rung's instruction differs from `json_prompt`'s, which is the one thing that rung changes.

- [ ] **Step 5: Commit**

```bash
git add src/configs.py tests/test_configs.py
git commit -m "feat: add the ablation ladder as declarative configs"
```

---

### Task 6: `runner.py` — cached, resumable execution

**Files:**
- Create: `src/runner.py`
- Create: `tests/test_runner.py`

**Interfaces:**
- Consumes: `ExtractionConfig`, `Receipt`, `build_prompt` from Task 5.
- Produces:
  - `MODEL_NAME: str`, `MAX_ATTEMPTS: int`, `RETRYABLE_CODES: frozenset[int]`
  - `CallResult` — frozen dataclass: `config_id`, `document_id`, `parsed` (`dict | None`), `raw_text`, `tokens_in`, `tokens_out`, `latency_seconds`, `unreachable` (bool)
  - `FileCache` — `has(config_id, document_id)`, `get(...) -> CallResult`, `put(result)`, `all_results() -> list[CallResult]`
  - `run_one(client, config, document_id, image_bytes, cache) -> CallResult`
  - `run_configs(client, configs, documents, cache, on_progress=None) -> list[CallResult]`

**The two behaviours that matter most:** a cached pair is never requested again, and one unreachable document does not discard the work already done. Both are lessons from a prior project where an aborted run threw away everything measured before it.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_runner.py`:

```python
import pytest
from google.genai import errors as genai_errors

import src.runner as runner_module
from src.configs import LADDER
from src.runner import MAX_ATTEMPTS, CallResult, FileCache, run_configs, run_one


class FakeUsage:
    def __init__(self, prompt_tokens=10, candidates_tokens=20):
        self.prompt_token_count = prompt_tokens
        self.candidates_token_count = candidates_tokens


class FakeResponse:
    def __init__(self, text='{"company": "ACME", "date": "2018-06-25", '
                            '"address": "NO 1", "total": "12.00"}'):
        self.text = text
        self.parsed = None
        self.usage_metadata = FakeUsage()


class FakeModels:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = 0

    def generate_content(self, **kwargs):
        self.calls += 1
        response = self._responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class FakeClient:
    def __init__(self, responses):
        self.models = FakeModels(responses)


def _api_error(code):
    return genai_errors.APIError(code, {"error": {"message": "boom"}})


@pytest.fixture
def no_sleep(monkeypatch):
    monkeypatch.setattr(runner_module.time, "sleep", lambda seconds: None)


def test_a_successful_call_is_parsed_and_measured(no_sleep, tmp_path):
    client = FakeClient([FakeResponse()])
    cache = FileCache(tmp_path)

    result = run_one(client, LADDER[0], "doc_001", b"png", cache)

    assert result.parsed["company"] == "ACME"
    assert result.tokens_in == 10
    assert result.tokens_out == 20
    assert result.unreachable is False


def test_unparseable_output_is_a_result_not_a_crash(no_sleep, tmp_path):
    """A malformed response is the phenomenon being measured."""
    client = FakeClient([FakeResponse(text="I think the total is about ten")])
    cache = FileCache(tmp_path)

    result = run_one(client, LADDER[0], "doc_001", b"png", cache)

    assert result.parsed is None
    assert result.unreachable is False
    assert "ten" in result.raw_text


def test_a_cached_pair_is_never_requested_again(no_sleep, tmp_path):
    cache = FileCache(tmp_path)
    first_client = FakeClient([FakeResponse()])
    run_one(first_client, LADDER[0], "doc_001", b"png", cache)

    second_client = FakeClient([])  # would IndexError if it called out
    result = run_one(second_client, LADDER[0], "doc_001", b"png", cache)

    assert second_client.models.calls == 0
    assert result.parsed["company"] == "ACME"


def test_the_cache_survives_a_new_instance(tmp_path, no_sleep):
    """Resumption after a crash reads the cache from disk, not from memory."""
    run_one(FakeClient([FakeResponse()]), LADDER[0], "doc_001", b"png", FileCache(tmp_path))

    reopened = FileCache(tmp_path)

    assert reopened.has(LADDER[0].id, "doc_001") is True


def test_different_configs_do_not_share_cache_entries(tmp_path, no_sleep):
    cache = FileCache(tmp_path)
    run_one(FakeClient([FakeResponse()]), LADDER[0], "doc_001", b"png", cache)

    assert cache.has(LADDER[1].id, "doc_001") is False


def test_a_transient_error_is_retried(no_sleep, tmp_path):
    client = FakeClient([_api_error(503), FakeResponse()])

    result = run_one(client, LADDER[0], "doc_001", b"png", FileCache(tmp_path))

    assert client.models.calls == 2
    assert result.unreachable is False


def test_a_persistent_transient_error_marks_the_document_unreachable(no_sleep, tmp_path):
    client = FakeClient([_api_error(503)] * MAX_ATTEMPTS)

    result = run_one(client, LADDER[0], "doc_001", b"png", FileCache(tmp_path))

    assert result.unreachable is True
    assert result.parsed is None
    assert client.models.calls == MAX_ATTEMPTS


def test_a_bad_request_is_not_retried(no_sleep, tmp_path):
    client = FakeClient([_api_error(400)])

    result = run_one(client, LADDER[0], "doc_001", b"png", FileCache(tmp_path))

    assert client.models.calls == 1
    assert result.unreachable is True


def test_an_unreachable_document_is_not_cached(no_sleep, tmp_path):
    """Caching a failure would make a later retry impossible."""
    cache = FileCache(tmp_path)
    run_one(FakeClient([_api_error(503)] * MAX_ATTEMPTS), LADDER[0], "doc_001", b"png", cache)

    assert cache.has(LADDER[0].id, "doc_001") is False


def test_one_unreachable_document_does_not_abort_the_run(no_sleep, tmp_path):
    """The whole point: a failure must not discard completed work."""
    client = FakeClient(
        [FakeResponse()] + [_api_error(503)] * MAX_ATTEMPTS + [FakeResponse()]
    )
    documents = [("doc_001", b"a"), ("doc_002", b"b"), ("doc_003", b"c")]

    results = run_configs(client, [LADDER[0]], documents, FileCache(tmp_path))

    assert len(results) == 3
    assert [r.unreachable for r in results] == [False, True, False]


def test_run_configs_covers_every_pair(no_sleep, tmp_path):
    client = FakeClient([FakeResponse() for _ in range(6)])
    documents = [("doc_001", b"a"), ("doc_002", b"b"), ("doc_003", b"c")]

    results = run_configs(client, list(LADDER[:2]), documents, FileCache(tmp_path))

    assert len(results) == 6
    assert {(r.config_id, r.document_id) for r in results} == {
        (config.id, document_id)
        for config in LADDER[:2]
        for document_id, _ in documents
    }
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_runner.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.runner'`

- [ ] **Step 3: Write the implementation**

Create `src/runner.py`:

```python
"""Executes (config x document) with an on-disk cache.

The cache is not an optimization. Five configurations over 150 receipts is
750 calls, which does not fit in one day of a free tier, so a run must be
able to stop and resume without re-requesting anything it already has.

A document the API will not serve is recorded as unreachable and the run
CONTINUES. Aborting would discard every document already measured, which is
exactly the failure this design exists to prevent.
"""

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

from google.genai import errors as genai_errors
from google.genai import types as genai_types

from src.configs import ExtractionConfig, Receipt, build_prompt

MODEL_NAME = "gemini-2.5-flash"
MAX_ATTEMPTS = 3

# 429 is the rate limit; 5xx is a demand spike or transient server fault.
# A 4xx other than 429 means the request itself is wrong, so retrying only
# burns quota to reach the same failure.
RETRYABLE_CODES = frozenset({429, 500, 502, 503, 504})


@dataclass(frozen=True)
class CallResult:
    config_id: str
    document_id: str
    parsed: dict | None
    raw_text: str
    tokens_in: int
    tokens_out: int
    latency_seconds: float
    unreachable: bool


class FileCache:
    """One JSON file per (config, document). Readable and resumable."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, config_id: str, document_id: str) -> Path:
        return self.root / config_id / f"{document_id}.json"

    def has(self, config_id: str, document_id: str) -> bool:
        return self._path(config_id, document_id).exists()

    def get(self, config_id: str, document_id: str) -> CallResult:
        payload = json.loads(
            self._path(config_id, document_id).read_text(encoding="utf-8")
        )
        return CallResult(**payload)

    def put(self, result: CallResult) -> None:
        path = self._path(result.config_id, result.document_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(asdict(result), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def all_results(self) -> list[CallResult]:
        return [
            CallResult(**json.loads(path.read_text(encoding="utf-8")))
            for path in sorted(self.root.glob("*/*.json"))
        ]


def _parse(raw_text: str) -> dict | None:
    """Best-effort extraction of a JSON object from a model response.

    The baseline configuration is expected to fail here often — that is the
    measurement, not a bug. Fenced code blocks are tolerated because they
    are a formatting habit rather than a wrong answer.
    """
    text = raw_text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lstrip().startswith("json"):
            text = text.lstrip()[4:]
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        return None
    try:
        value = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def run_one(
    client: Any,
    config: ExtractionConfig,
    document_id: str,
    image_bytes: bytes,
    cache: FileCache,
) -> CallResult:
    """Run one config against one document, using the cache when possible."""
    if cache.has(config.id, document_id):
        return cache.get(config.id, document_id)

    request: dict[str, Any] = {
        "model": MODEL_NAME,
        "contents": [
            genai_types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
            build_prompt(config),
        ],
    }
    if config.use_schema:
        request["config"] = genai_types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=Receipt,
        )

    attempts = MAX_ATTEMPTS if config.retry_on_invalid else 1
    started = time.perf_counter()
    last_result: CallResult | None = None

    for attempt in range(attempts):
        response = _call_with_backoff(client, request)
        if response is None:
            return CallResult(
                config_id=config.id,
                document_id=document_id,
                parsed=None,
                raw_text="",
                tokens_in=0,
                tokens_out=0,
                latency_seconds=time.perf_counter() - started,
                unreachable=True,
            )

        raw_text = response.text or ""
        usage = getattr(response, "usage_metadata", None)
        last_result = CallResult(
            config_id=config.id,
            document_id=document_id,
            parsed=_parse(raw_text),
            raw_text=raw_text,
            tokens_in=getattr(usage, "prompt_token_count", 0) or 0,
            tokens_out=getattr(usage, "candidates_token_count", 0) or 0,
            latency_seconds=time.perf_counter() - started,
            unreachable=False,
        )
        if last_result.parsed is not None or attempt == attempts - 1:
            break

    cache.put(last_result)
    return last_result


def _call_with_backoff(client: Any, request: dict) -> Any | None:
    """Return a response, or None when the document stays unreachable."""
    for attempt in range(MAX_ATTEMPTS):
        try:
            return client.models.generate_content(**request)
        except genai_errors.APIError as exc:
            code = getattr(exc, "code", None)
            if code in RETRYABLE_CODES and attempt < MAX_ATTEMPTS - 1:
                time.sleep(2 ** (attempt + 1))
                continue
            return None
    return None


def run_configs(
    client: Any,
    configs: Iterable[ExtractionConfig],
    documents: list[tuple[str, bytes]],
    cache: FileCache,
    on_progress: Callable[[CallResult], None] | None = None,
) -> list[CallResult]:
    """Run every (config, document) pair, surviving individual failures."""
    results: list[CallResult] = []
    for config in configs:
        for document_id, image_bytes in documents:
            result = run_one(client, config, document_id, image_bytes, cache)
            results.append(result)
            if on_progress is not None:
                on_progress(result)
    return results
```

- [ ] **Step 4: Run the full suite to verify everything passes**

Run: `.venv/Scripts/python.exe -m pytest -v`
Expected: PASS — the runner tests plus every earlier test.

- [ ] **Step 5: Commit**

```bash
git add src/runner.py tests/test_runner.py
git commit -m "feat: add cached resumable runner with an injected client"
```

---

### Task 7: `report.py` — the ablation table and chart

**Files:**
- Create: `src/report.py`
- Create: `tests/test_report.py`

**Interfaces:**
- Consumes: `CallResult` from Task 6, `score_record` from Task 3, `paired_bootstrap_diff` from Task 4, `LADDER` from Task 5.
- Produces:
  - `per_document_accuracy(results: list[CallResult], truth: dict[str, dict]) -> dict[str, dict[str, float]]` — config id → document id → accuracy in [0, 1]
  - `summarise(results, truth, configs) -> pd.DataFrame` — one row per config
  - `ladder_comparisons(accuracy_by_config, configs) -> pd.DataFrame` — one row per consecutive pair
  - `render_markdown_table(frame: pd.DataFrame) -> str`
  - `plot_ladder(summary: pd.DataFrame, output_path: Path) -> None`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_report.py`:

```python
import pandas as pd

from src.configs import LADDER
from src.report import (
    ladder_comparisons,
    per_document_accuracy,
    render_markdown_table,
    summarise,
)
from src.runner import CallResult


TRUTH = {
    "doc_001": {
        "company": "ACME CORP",
        "date": "2018-06-25",
        "address": "NO 1 JALAN BESAR",
        "total": "12.00",
    },
    "doc_002": {
        "company": "GLOBEX",
        "date": "2018-07-01",
        "address": "NO 2 JALAN KECIL",
        "total": "5.00",
    },
}


def _result(config_id, document_id, parsed, unreachable=False, tokens_in=10):
    return CallResult(
        config_id=config_id,
        document_id=document_id,
        parsed=parsed,
        raw_text="",
        tokens_in=tokens_in,
        tokens_out=20,
        latency_seconds=1.5,
        unreachable=unreachable,
    )


def test_a_perfect_extraction_scores_one():
    results = [_result("baseline", "doc_001", dict(TRUTH["doc_001"]))]

    accuracy = per_document_accuracy(results, TRUTH)

    assert accuracy["baseline"]["doc_001"] == 1.0


def test_a_parse_failure_scores_zero():
    results = [_result("baseline", "doc_001", None)]

    accuracy = per_document_accuracy(results, TRUTH)

    assert accuracy["baseline"]["doc_001"] == 0.0


def test_a_half_right_extraction_scores_a_half():
    parsed = dict(TRUTH["doc_001"], company="WRONG", total="99.99")
    results = [_result("baseline", "doc_001", parsed)]

    accuracy = per_document_accuracy(results, TRUTH)

    assert accuracy["baseline"]["doc_001"] == 0.5


def test_unreachable_documents_are_excluded_from_accuracy():
    """Counting them as zero would understate the model, not the API."""
    results = [
        _result("baseline", "doc_001", dict(TRUTH["doc_001"])),
        _result("baseline", "doc_002", None, unreachable=True),
    ]

    accuracy = per_document_accuracy(results, TRUTH)

    assert set(accuracy["baseline"]) == {"doc_001"}


def test_the_summary_has_one_row_per_config():
    results = [
        _result(config.id, "doc_001", dict(TRUTH["doc_001"])) for config in LADDER
    ]

    summary = summarise(results, TRUTH, LADDER)

    assert list(summary["config"]) == [config.id for config in LADDER]


def test_the_summary_reports_the_parse_failure_rate():
    results = [
        _result("baseline", "doc_001", None),
        _result("baseline", "doc_002", dict(TRUTH["doc_002"])),
    ]

    summary = summarise(results, TRUTH, LADDER[:1])

    assert summary.loc[0, "parse_failure_rate"] == 0.5


def test_the_summary_counts_unreachable_documents_separately():
    results = [
        _result("baseline", "doc_001", None, unreachable=True),
        _result("baseline", "doc_002", dict(TRUTH["doc_002"])),
    ]

    summary = summarise(results, TRUTH, LADDER[:1])

    assert summary.loc[0, "unreachable"] == 1
    assert summary.loc[0, "documents"] == 1  # only the reachable one is scored


def test_comparisons_pair_consecutive_rungs():
    accuracy = {
        "baseline": {"doc_001": 0.0, "doc_002": 0.0},
        "json_prompt": {"doc_001": 1.0, "doc_002": 1.0},
    }

    comparisons = ladder_comparisons(accuracy, LADDER[:2])

    assert len(comparisons) == 1
    row = comparisons.iloc[0]
    assert row["from"] == "baseline"
    assert row["to"] == "json_prompt"
    assert row["diff"] == 1.0
    assert row["ci_low"] > 0.0


def test_comparisons_only_use_documents_both_configs_reached():
    """An unpaired document would break the pairing the statistics assume."""
    accuracy = {
        "baseline": {"doc_001": 0.0, "doc_002": 0.0},
        "json_prompt": {"doc_001": 1.0},
    }

    comparisons = ladder_comparisons(accuracy, LADDER[:2])

    assert comparisons.iloc[0]["documents"] == 1


def test_markdown_rendering_produces_a_table():
    frame = pd.DataFrame([{"config": "baseline", "accuracy": 0.5}])

    rendered = render_markdown_table(frame)

    assert "| config | accuracy |" in rendered
    assert "| --- | --- |" in rendered
    assert "baseline" in rendered
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_report.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.report'`

- [ ] **Step 3: Write the implementation**

Create `src/report.py`:

```python
"""Turns cached call results into the tables and chart the README publishes.

Unreachable documents are excluded from accuracy rather than counted as
zero: they measure the API's availability, not the model's ability, and
scoring them would understate every configuration equally while inflating
the parse failure rate.
"""

from pathlib import Path
from statistics import fmean
from typing import Iterable, Sequence

import pandas as pd

from src.configs import ExtractionConfig
from src.runner import CallResult
from src.scoring import score_record
from src.stats import paired_bootstrap_diff


def per_document_accuracy(
    results: list[CallResult], truth: dict[str, dict]
) -> dict[str, dict[str, float]]:
    """config id -> document id -> fraction of fields correct."""
    accuracy: dict[str, dict[str, float]] = {}
    for result in results:
        if result.unreachable:
            continue
        expected = truth.get(result.document_id)
        if expected is None:
            continue
        scores = score_record(expected, result.parsed)
        accuracy.setdefault(result.config_id, {})[result.document_id] = fmean(
            1.0 if correct else 0.0 for correct in scores.values()
        )
    return accuracy


def summarise(
    results: list[CallResult],
    truth: dict[str, dict],
    configs: Sequence[ExtractionConfig],
) -> pd.DataFrame:
    """One row per configuration: accuracy, failures, cost and latency."""
    accuracy = per_document_accuracy(results, truth)
    by_config: dict[str, list[CallResult]] = {}
    for result in results:
        by_config.setdefault(result.config_id, []).append(result)

    rows = []
    for config in configs:
        config_results = by_config.get(config.id, [])
        reachable = [r for r in config_results if not r.unreachable]
        scores = accuracy.get(config.id, {})
        rows.append(
            {
                "config": config.id,
                "documents": len(scores),
                "unreachable": len(config_results) - len(reachable),
                "accuracy": fmean(scores.values()) if scores else 0.0,
                "parse_failure_rate": (
                    sum(1 for r in reachable if r.parsed is None) / len(reachable)
                    if reachable
                    else 0.0
                ),
                "tokens_in": sum(r.tokens_in for r in reachable),
                "tokens_out": sum(r.tokens_out for r in reachable),
                "latency_median": (
                    pd.Series([r.latency_seconds for r in reachable]).median()
                    if reachable
                    else 0.0
                ),
                "latency_p90": (
                    pd.Series([r.latency_seconds for r in reachable]).quantile(0.9)
                    if reachable
                    else 0.0
                ),
            }
        )
    return pd.DataFrame(rows)


def ladder_comparisons(
    accuracy_by_config: dict[str, dict[str, float]],
    configs: Sequence[ExtractionConfig],
) -> pd.DataFrame:
    """Paired bootstrap on the gain from each rung to the next."""
    rows = []
    for previous, current in zip(configs, configs[1:]):
        left = accuracy_by_config.get(previous.id, {})
        right = accuracy_by_config.get(current.id, {})
        shared = sorted(set(left) & set(right))
        if not shared:
            continue
        result = paired_bootstrap_diff(
            [left[document_id] for document_id in shared],
            [right[document_id] for document_id in shared],
        )
        rows.append(
            {
                "from": previous.id,
                "to": current.id,
                "documents": len(shared),
                "diff": result.observed_diff,
                "ci_low": result.ci_low,
                "ci_high": result.ci_high,
            }
        )
    return pd.DataFrame(rows)


def render_markdown_table(frame: pd.DataFrame) -> str:
    """Render a DataFrame as Markdown without depending on tabulate."""
    header = "| " + " | ".join(str(column) for column in frame.columns) + " |"
    separator = "| " + " | ".join("---" for _ in frame.columns) + " |"
    body = [
        "| "
        + " | ".join(
            f"{value:.3f}" if isinstance(value, float) else str(value)
            for value in record
        )
        + " |"
        for record in frame.itertuples(index=False, name=None)
    ]
    return "\n".join([header, separator, *body])


def plot_ladder(summary: pd.DataFrame, output_path: Path) -> None:
    """Accuracy by rung. Saved to disk; never shown interactively."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(figsize=(8, 4.5))
    axes.bar(summary["config"], summary["accuracy"], color="#4C72B0")
    axes.set_ylim(0, 1)
    axes.set_ylabel("Field-level accuracy")
    axes.set_xlabel("Configuration (each rung adds one technique)")
    axes.set_title("What each technique adds")
    for index, value in enumerate(summary["accuracy"]):
        axes.text(index, value + 0.02, f"{value:.3f}", ha="center")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_report.py -v`
Expected: PASS — 10 tests.

- [ ] **Step 5: Commit**

```bash
git add src/report.py tests/test_report.py
git commit -m "feat: add ablation summary, paired comparisons and chart"
```

---

### Task 8: The study script and the 25-receipt pilot

**Files:**
- Create: `scripts/run_study.py`
- Create: `data/manifest_pilot.json` (generated)
- Create: `results/pilot/` (generated)

**Interfaces:**
- Consumes: everything from Tasks 2-7.
- Produces: a validated end-to-end pipeline and the pilot's committed outputs.

**Precondition:** a real `GEMINI_API_KEY` in the environment. This task spends quota.

- [ ] **Step 1: Write the study script**

Create `scripts/run_study.py`:

```python
"""Runs the ablation over the sampled receipts. Spends real API quota.

Never run by CI or pytest. Safe to interrupt and re-run: every completed
call is cached on disk and is not requested again.

    GEMINI_API_KEY=your-key .venv/Scripts/python.exe scripts/run_study.py --size 25 --tag pilot
"""

import argparse
import io
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from google import genai

from src.configs import LADDER
from src.data import TARGET_FIELDS, read_manifest, sample_document_ids, write_manifest
from src.report import (
    ladder_comparisons,
    per_document_accuracy,
    plot_ladder,
    render_markdown_table,
    summarise,
)
from src.runner import FileCache, run_configs

ROOT = Path(__file__).resolve().parent.parent
DATASET_ID = "jsdnrs/ICDAR2019-SROIE"
SEED = 20260730


def load_documents(document_ids: list[str]) -> tuple[list[tuple[str, bytes]], dict]:
    """Return (id, jpeg bytes) pairs and the ground truth for those ids.

    Column names come from docs/dataset-notes.md — correct them here if the
    inspection in Task 1 found different ones.
    """
    from datasets import load_dataset

    dataset = load_dataset(DATASET_ID, split="train")
    wanted = set(document_ids)
    documents: list[tuple[str, bytes]] = []
    truth: dict[str, dict] = {}

    for index, row in enumerate(dataset):
        document_id = f"doc_{index:04d}"
        if document_id not in wanted:
            continue
        buffer = io.BytesIO()
        row["image"].convert("RGB").save(buffer, format="JPEG")
        documents.append((document_id, buffer.getvalue()))
        truth[document_id] = {field: str(row[field]) for field in TARGET_FIELDS}

    return documents, truth


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--tag", required=True, help="pilot or full")
    args = parser.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        raise SystemExit("Set GEMINI_API_KEY before running this script.")

    from datasets import load_dataset

    manifest_path = ROOT / "data" / f"manifest_{args.tag}.json"
    if not manifest_path.exists():
        total = len(load_dataset(DATASET_ID, split="train"))
        all_ids = [f"doc_{index:04d}" for index in range(total)]
        write_manifest(manifest_path, sample_document_ids(all_ids, args.size, SEED))
        print(f"Wrote {manifest_path}")

    document_ids = read_manifest(manifest_path)
    documents, truth = load_documents(document_ids)
    print(f"Loaded {len(documents)} receipts for tag '{args.tag}'.")

    cache = FileCache(ROOT / "cache" / args.tag)
    client = genai.Client(api_key=api_key)

    done = 0
    total_calls = len(LADDER) * len(documents)

    def progress(result) -> None:
        nonlocal done
        done += 1
        state = "UNREACHABLE" if result.unreachable else (
            "parsed" if result.parsed else "PARSE FAIL"
        )
        print(f"[{done}/{total_calls}] {result.config_id} {result.document_id}: {state}")

    results = run_configs(client, LADDER, documents, cache, on_progress=progress)

    summary = summarise(results, truth, LADDER)
    comparisons = ladder_comparisons(per_document_accuracy(results, truth), LADDER)

    output_dir = ROOT / "results" / args.tag
    output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_dir / "summary.csv", index=False)
    comparisons.to_csv(output_dir / "comparisons.csv", index=False)
    plot_ladder(summary, output_dir / "ladder.png")

    unreachable = int(summary["unreachable"].sum())
    lines = [
        f"# Results ({args.tag})",
        "",
        f"Documents requested: {len(documents)}. Configurations: {len(LADDER)}.",
        "",
        render_markdown_table(summary),
        "",
        "## Gain from each rung to the next (paired bootstrap, 95% CI)",
        "",
        render_markdown_table(comparisons),
    ]
    if unreachable:
        lines += [
            "",
            f"**PARTIAL RUN** — {unreachable} call(s) never reached the model. "
            "These figures cover only the documents that were scored; re-run "
            "to complete them.",
        ]
    (output_dir / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"\nWrote {output_dir}")
    print(render_markdown_table(summary))


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run the pilot**

```bash
GEMINI_API_KEY=$(python -c "import os;print(os.environ['GEMINI_API_KEY'])") \
  .venv/Scripts/python.exe scripts/run_study.py --size 25 --tag pilot
```

Expected: 125 calls (5 configs × 25 receipts), progress printed per call, and `results/pilot/` written. If quota runs out, re-run the identical command — cached calls are skipped.

- [ ] **Step 3: Sanity-check the pilot before spending more quota**

Read `results/pilot/results.md` and confirm all of the following:

- `baseline` has a **higher** parse failure rate than `schema`. If it does not, `_parse` in `runner.py` is too forgiving and the baseline is being flattered — tighten it and re-run only the baseline by deleting `cache/pilot/baseline/`.
- Accuracy is not 0.000 everywhere. That means the ground-truth column names in `load_documents` are wrong; fix them against `docs/dataset-notes.md`.
- Accuracy is not 1.000 everywhere. That means scoring is too lenient.
- `date` and `total` score higher than `address`. If `address` is 0.000, the Jaccard threshold or normalization needs revisiting.

Fix any problem here. A flaw found at 25 receipts costs 125 calls; the same flaw found at 150 costs 750.

- [ ] **Step 4: Commit**

```bash
git add scripts/run_study.py data/manifest_pilot.json results/pilot/
git commit -m "feat: add the study script and run the 25-receipt pilot"
```

---

### Task 9: The full run and the README

**Files:**
- Create: `data/manifest_full.json` (generated)
- Create: `results/full/` (generated)
- Create: `README.md`

**Interfaces:**
- Consumes: the validated pipeline from Task 8.
- Produces: the published finding.

- [ ] **Step 1: Run the full study**

```bash
GEMINI_API_KEY=... .venv/Scripts/python.exe scripts/run_study.py --size 150 --tag full
```

750 calls. Expect this to span several days on a free tier. Re-run the identical command each day; it resumes and re-requests nothing. Do not proceed until `unreachable` is 0, or until you accept and document a partial run.

- [ ] **Step 2: Build the error taxonomy**

Open the cached results for the best-scoring configuration, find the documents whose accuracy is below 1.0, and classify **at least 20** of their field errors into these buckets:

- `hallucinated` — a plausible value that is not on the receipt
- `wrong_field` — a real value from the receipt, but the wrong one
- `format` — right value, unrecognized format
- `illegible` — the receipt itself is unreadable at that spot
- `truncated` — a partial value

Record the counts in `results/full/error_taxonomy.md` with one real example per bucket, quoting the expected and actual values.

- [ ] **Step 3: Write the README**

Create `README.md`, in this order — finding first, method second:

```markdown
# What actually improves LLM document extraction?

[![CI](https://github.com/<user>/<repo>/actions/workflows/ci.yml/badge.svg)](https://github.com/<user>/<repo>/actions/workflows/ci.yml)

Five configurations, each adding exactly one technique to the previous one,
run over the same 150 real scanned receipts. Paired confidence intervals on
the gain from each rung, so the claims are about evidence rather than
impressions.

## The finding

<one sentence naming what earned its keep and what did not>

<paste results/full/results.md's first table>

![Accuracy by configuration](results/full/ladder.png)

## What each technique cost

<the token and latency columns, and estimated cost from published pricing
at a stated date — clearly labelled as estimated, since this study ran on a
free tier and spent no money>

## Where it still fails

<the error taxonomy, with real examples>

## Method

- **Dataset:** SROIE (ICDAR 2019 Task 3), CC-BY-4.0. 150 receipts sampled
  with seed 20260730; the exact sample is committed in `data/manifest_full.json`.
- **Scoring:** the normalization rules are in `src/scoring.py` and are unit
  tested. Totals compare numerically within 0.01; dates parse to ISO;
  company matches exactly after normalization; address uses Jaccard token
  overlap at a threshold of 0.80, with exact match reported alongside.
- **Statistics:** paired bootstrap over documents, 10,000 iterations, seed
  20260730. Documents are resampled, not fields — the four fields of one
  receipt are not independent observations.
- **Reproducing:** every call is cached on disk, so a run can be stopped and
  resumed. `pytest` runs the full suite with no API key.

## Limitations

- One dataset, one language, one provider. The ranking of these techniques
  may not transfer to other document types.
- 150 receipts. Intervals are reported precisely so the reader can judge
  what this sample can and cannot support.
- Costs are estimated from published per-token pricing, not incurred.
- Image resolution was held constant and is not part of the ablation.
```

Replace every `<...>` with real content. Cite the SROIE dataset and its
CC-BY-4.0 licence.

- [ ] **Step 4: Verify the README against the repo**

Confirm every number in the README appears in `results/full/`, every file
path named exists, and the CI badge URL points at the real repository.

- [ ] **Step 5: Run the full suite one last time**

Run: `.venv/Scripts/python.exe -m pytest -v`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add README.md data/manifest_full.json results/full/
git commit -m "docs: publish the ablation results"
```

---

## Self-Review

**Spec coverage:**

| Spec section | Task |
|---|---|
| §1 study not tool; repo is the deliverable | 9 |
| §2 out of scope documented | 9 (README limitations) |
| §3 SROIE, CC-BY-4.0, 150 sample, committed manifest | 2, 8, 9 |
| §3 pilot at 25 before full run | 8 |
| §3 verify annotations first-hand | 1 |
| §4 five rungs, one change each, declarative | 5 |
| §5 per-field accuracy, parse failure rate, tokens, latency, cost | 7, 9 |
| §6 paired bootstrap, resample documents, 10k/seed | 4, 7 |
| §7 explicit tested normalization, Jaccard + exact for address | 3 |
| §8 module layout, injected client | 2-7 |
| §9 on-disk cache, resumable, backoff, never pay twice | 6 |
| §10 unreachable excluded, parse failure is a result, partial run announces itself | 6, 7, 8 |
| §11 deterministic tests, zero API calls, CI without a key | 2 (CI), all test tasks |
| §12 README order: finding first | 9 |

No gaps.

**Placeholder scan:** the only `<...>` markers are in Task 9's README
template, where the content is the study's actual findings and cannot be
known before the run. Step 3 says to replace every one, and Step 4 verifies
it. Every code step carries real code.

**Type consistency:** `CallResult` is defined in Task 6 and consumed with
the same field names in Task 7's tests and implementation. `FileCache` is
constructed as `FileCache(path)` in Tasks 6 and 8. `score_record(expected,
actual)` is defined in Task 3 and called with that signature in Task 7.
`paired_bootstrap_diff(baseline, variant)` is defined in Task 4 and called
positionally in Task 7. `ExtractionConfig` field names (`id`, `instruction`,
`use_schema`, `example_count`, `retry_on_invalid`) are consistent across
Tasks 5, 6 and 7. `TARGET_FIELDS` is defined in Task 2 and used in Task 8.

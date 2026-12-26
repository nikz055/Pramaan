"""Checks and the go/no-go rule for the M1 smoke test.

The checks use the sample pages that ship with Patram 1.5 and the answers that
BharatGen's official example says to expect. They catch a broken setup, for
example FP16 overflow producing empty or garbled output, not small reading
errors.
"""
from __future__ import annotations

import re
import statistics
from dataclasses import dataclass, field

# Above this median time per figure/table request, building evidence cards for
# about 50 papers no longer fits the hackathon, so the plan falls back to
# answer-time reading only (see docs/PLAN.md).
GO_SECONDS_PER_ELEMENT = 60.0


@dataclass
class Case:
    name: str
    asset: str              # file in examples/assets/ of the model repository
    prompt: str
    must_contain: list[str] = field(default_factory=list)
    must_not_match: str | None = None   # regex the answer must not match
    element: bool = False   # True if it stands in for a figure/table card
    required: bool = True   # False: reported, but does not decide go/no-go
    max_new_tokens: int = 1024


CASES = [
    # Rows of the energy charges table: 301 Above | 7 | 396 | 2772.
    Case("table_markdown", "electricity-bill.png",
         "Give me the energy charges table as Markdown.",
         must_contain=["396", "2772"], element=True),
    Case("key_value_json", "electricity-bill.png",
         "Extract the units consumed and amount payable as JSON.",
         must_contain=["696", "4842"], element=True),
    # Free-text answers can be phrased many ways, so these two only report.
    Case("question", "lab-report.png", "Is the haemoglobin normal?",
         must_contain=["yes"], required=False),
    # The form is blank, so a correct answer gives no date at all.
    Case("abstention", "uidai-form.png", "What is the applicant's date of birth?",
         must_not_match=r"\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b", required=False),
    # Full-page parse, to estimate what parsing every page would cost.
    Case("full_page_markdown", "lab-report.png", "Parse this document to Markdown.",
         must_contain=["14.5"], max_new_tokens=4096),
]


def check(case: Case, answer: str) -> list[str]:
    """Return the problems found in `answer` (an empty list means it passed)."""
    problems = []
    if not answer.strip():
        problems.append("empty answer")
    flat = answer.replace(",", "").lower()
    for needle in case.must_contain:
        if needle.lower() not in flat:
            problems.append(f"missing {needle!r}")
    if case.must_not_match and re.search(case.must_not_match, answer):
        problems.append(f"matched {case.must_not_match!r}")
    return problems


def verdict(results: list[dict]) -> dict:
    """Go/no-go from the smoke-test results.

    Each result has "case", "seconds", "element", "required" and "problems".
    It is a go if every required check passed and the median time of the
    element cases is within GO_SECONDS_PER_ELEMENT.
    """
    failed = [r["case"] for r in results if r["problems"] and r.get("required", True)]
    element_times = [r["seconds"] for r in results if r["element"]]
    median = statistics.median(element_times) if element_times else None
    fast_enough = median is not None and median <= GO_SECONDS_PER_ELEMENT
    return {
        "go": not failed and fast_enough,
        "failed_checks": failed,
        "median_element_seconds": median,
        "threshold_seconds": GO_SECONDS_PER_ELEMENT,
    }

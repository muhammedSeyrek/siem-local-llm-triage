"""GBNF grammar constraining the model's triage output, and its parser.

The earlier study reported a zero percent classification rate for the local model
without retrieval. The cause was not the model's judgement: it was that free-form
output could not be parsed reliably, so a usable answer wrapped in prose counted
as a failure. A grammar removes that failure mode by construction. llama.cpp
rejects any token that would leave the grammar, so a response that does not match
the schema cannot be produced in the first place.

Key order is fixed by the grammar. That costs nothing, keeps the grammar small,
and makes the output byte-comparable across runs, which matters when the same
configuration is replayed under several seeds.

`classification` uses the same three classes as the corpus: attack, benign and
ambiguous. The third is not a hedge. A triage model that must choose between two
labels on evidence that supports neither will fabricate a reason, and the
calibration and coverage-risk analysis depends on the model being able to say
that the alert alone does not decide it.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

__all__ = [
    "TRIAGE_GBNF",
    "CLASSIFICATIONS",
    "SEVERITIES",
    "TECHNIQUE_RE",
    "TriageResponse",
    "parse_response",
    "GrammarError",
]

CLASSIFICATIONS = ("attack", "benign", "ambiguous")
SEVERITIES = ("low", "medium", "high", "critical")

# MITRE ATT&CK technique or sub-technique, e.g. T1110 or T1110.001.
TECHNIQUE_RE = re.compile(r"^T\d{4}(?:\.\d{3})?$")

# Length bounds are enforced in the parser, not the grammar. Bounded repetition
# ({m,n}) is not accepted by every llama.cpp build, and a grammar that fails to
# parse takes the whole run with it, so the grammar sticks to constructs that
# have been in GBNF from the start: literals, character classes, alternation,
# grouping, ? and +. Runaway generation is capped by n_predict instead.
MAX_TECHNIQUES = 3
MAX_ANALYSIS_CHARS = 600
MAX_RECOMMENDATION_CHARS = 300

TRIAGE_GBNF = r"""root ::= "{" nl "  \"classification\": " classification "," nl "  \"confidence\": " confidence "," nl "  \"severity\": " severity "," nl "  \"techniques\": " techniques "," nl "  \"analysis\": " text "," nl "  \"recommendation\": " text nl "}"
classification ::= "\"attack\"" | "\"benign\"" | "\"ambiguous\""
severity ::= "\"low\"" | "\"medium\"" | "\"high\"" | "\"critical\""
confidence ::= "0." digit digit | "1.00"
techniques ::= "[]" | "[" technique ("," " " technique)? ("," " " technique)? "]"
technique ::= "\"T" digit digit digit digit ("." digit digit digit)? "\""
text ::= "\"" char+ "\""
char ::= [^"\\\x7F\x00-\x1F]
digit ::= [0-9]
nl ::= "\n"
"""


class GrammarError(ValueError):
    """The response did not satisfy the schema."""


@dataclass(frozen=True, slots=True)
class TriageResponse:
    classification: str
    confidence: float
    severity: str
    techniques: tuple[str, ...]
    analysis: str
    recommendation: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "classification": self.classification,
            "confidence": self.confidence,
            "severity": self.severity,
            "techniques": list(self.techniques),
            "analysis": self.analysis,
            "recommendation": self.recommendation,
        }


def parse_response(raw: str) -> TriageResponse:
    """Parse and validate a model response.

    The grammar should make every failure here impossible. It is still checked:
    a run against a server started without the grammar, or with a stale one,
    would otherwise produce results that look valid and are not.
    """
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise GrammarError(f"not JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise GrammarError(f"expected an object, got {type(obj).__name__}")

    expected = {"classification", "confidence", "severity",
                "techniques", "analysis", "recommendation"}
    missing = expected - set(obj)
    extra = set(obj) - expected
    if missing:
        raise GrammarError(f"missing field(s): {sorted(missing)}")
    if extra:
        raise GrammarError(f"unexpected field(s): {sorted(extra)}")

    classification = obj["classification"]
    if classification not in CLASSIFICATIONS:
        raise GrammarError(f"classification must be one of {CLASSIFICATIONS}, "
                           f"got {classification!r}")

    severity = obj["severity"]
    if severity not in SEVERITIES:
        raise GrammarError(f"severity must be one of {SEVERITIES}, got {severity!r}")

    confidence = obj["confidence"]
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise GrammarError(f"confidence must be a number, got {confidence!r}")
    if not 0.0 <= float(confidence) <= 1.0:
        raise GrammarError(f"confidence must lie in [0, 1], got {confidence}")

    techniques = obj["techniques"]
    if not isinstance(techniques, list):
        raise GrammarError("techniques must be a list")
    if len(techniques) > MAX_TECHNIQUES:
        raise GrammarError(f"at most {MAX_TECHNIQUES} techniques, got {len(techniques)}")
    for t in techniques:
        if not isinstance(t, str) or not TECHNIQUE_RE.match(t):
            raise GrammarError(f"not a technique id: {t!r}")
    if len(set(techniques)) != len(techniques):
        raise GrammarError(f"duplicate techniques: {techniques}")

    for field, limit in (("analysis", MAX_ANALYSIS_CHARS),
                         ("recommendation", MAX_RECOMMENDATION_CHARS)):
        value = obj[field]
        if not isinstance(value, str):
            raise GrammarError(f"{field} must be a string")
        if not value.strip():
            raise GrammarError(f"{field} is empty")
        if len(value) > limit:
            raise GrammarError(f"{field} is {len(value)} characters, limit {limit}")

    return TriageResponse(
        classification=classification,
        confidence=float(confidence),
        severity=severity,
        techniques=tuple(techniques),
        analysis=obj["analysis"],
        recommendation=obj["recommendation"],
    )

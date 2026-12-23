"""Turn an alert into a retrieval query.

Embedding the raw log line retrieves badly. A line is mostly addresses,
timestamps, ports and user agents, and those tokens carry no behavioural meaning
while taking up most of the sequence; the few words that do say what happened
are drowned by them. An early check against ATT&CK returned "Mark-of-the-Web
Bypass" and "PubPrn" for a web directory scan.

So the query is built rather than copied: the detector's own description of the
behaviour first, then whatever structured evidence the alert carries, with the
volatile identifiers removed. This is also why the embedded text is short. The
technique side of the index is formal prose; the closer the query is to a
sentence about behaviour, the less of the gap the embedding has to cross.

BGE models expect an instruction prefix on the query side and none on the
document side, which is how the knowledge base was embedded.
"""

from __future__ import annotations

import json
import re
from typing import Any

__all__ = ["BGE_QUERY_PREFIX", "QUERY_PREFIXES", "alert_to_query", "scrub"]

# Documented on the model card for bge-*-en-v1.5. Queries get it, documents do not.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

QUERY_PREFIXES: dict[str, str] = {
    "BAAI/bge-small-en-v1.5": BGE_QUERY_PREFIX,
    "BAAI/bge-base-en-v1.5": BGE_QUERY_PREFIX,
    "BAAI/bge-large-en-v1.5": BGE_QUERY_PREFIX,
    # e5 models use their own convention.
    "intfloat/e5-large-v2": "query: ",
    "intfloat/e5-base-v2": "query: ",
    # bge-m3 and MiniLM take no instruction.
    "BAAI/bge-m3": "",
    "sentence-transformers/all-MiniLM-L6-v2": "",
}

_IPV4 = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")
_IPV6 = re.compile(r"\b(?:[0-9a-fA-F]{0,4}:){2,7}[0-9a-fA-F]{0,4}\b")
_SYSLOG_TS = re.compile(r"\b[A-Z][a-z]{2}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2}\b")
_BRACKET_TS = re.compile(r"\[\d{1,2}/[A-Za-z]{3}/\d{4}(?::\d{2}){3}\s*[+-]\d{4}\]")
_ISO_TS = re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}\S*")
_LONG_HEX = re.compile(r"\b[0-9a-fA-F]{16,}\b")
_PID = re.compile(r"\[\d{2,}\]")
_WS = re.compile(r"\s+")


def scrub(text: str) -> str:
    """Remove the identifiers that vary per event and mean nothing to retrieval.

    Addresses, timestamps, process ids and long hex strings differ between every
    alert of the same kind, so they push otherwise identical events apart in the
    embedding while saying nothing about behaviour.
    """
    for pattern in (_BRACKET_TS, _ISO_TS, _SYSLOG_TS, _IPV4, _IPV6, _LONG_HEX, _PID):
        text = pattern.sub(" ", text)
    return _WS.sub(" ", text).strip()


def _http_summary(data: dict[str, Any]) -> str:
    http = data.get("http") if isinstance(data.get("http"), dict) else {}
    method = http.get("http_method") or data.get("method") or ""
    url = http.get("url") or data.get("url") or ""
    status = http.get("status") or data.get("status") or ""
    bits = [str(b) for b in (method, url, status) if b]
    return " ".join(bits)


def alert_to_query(alert: dict[str, Any], max_chars: int = 320) -> str:
    """Build the text that gets embedded for this alert.

    Order matters: the behavioural description leads, because that is the part
    with the same register as a technique description. Evidence follows.
    """
    parts: list[str] = []

    name = str(alert.get("alert_name") or "").strip()
    description = str(alert.get("rule_description") or "").strip()
    if name:
        parts.append(name.rstrip("."))
    # For Suricata the wrapper description repeats the signature; keep it only
    # when it says something the signature did not.
    if description and description.rstrip(".") != name.rstrip("."):
        parts.append(description.rstrip("."))

    try:
        raw = json.loads(alert.get("raw_json") or "{}")
    except (json.JSONDecodeError, TypeError):
        raw = {}
    data = raw.get("data") if isinstance(raw.get("data"), dict) else {}
    suricata = data.get("alert") if isinstance(data.get("alert"), dict) else {}

    category = str(suricata.get("category") or "").strip()
    if category and category.lower() != "not suspicious traffic":
        parts.append(category)

    http = _http_summary(data)
    if http:
        parts.append(scrub(http))

    full_log = raw.get("full_log")
    if isinstance(full_log, str) and full_log.strip():
        cleaned = scrub(full_log)
        # The description already names the behaviour; the line adds the specifics.
        if cleaned and cleaned.lower() not in " ".join(parts).lower():
            parts.append(cleaned)

    location = str(alert.get("location") or "").strip()
    if location and not http:
        parts.append(f"source {location}")

    query = ". ".join(p for p in parts if p)
    return query[:max_chars].strip()


def with_prefix(query: str, model: str) -> str:
    """Apply the model's retrieval instruction, if it has one."""
    return QUERY_PREFIXES.get(model, "") + query

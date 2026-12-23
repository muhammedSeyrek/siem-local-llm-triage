"""Build the ATT&CK knowledge base from the MITRE STIX bundle.

Produces `attack_kb/techniques.jsonl` and `attack_kb/attack_version.txt`. The
version file records the ATT&CK version, the source URL and the SHA-256 of the
bundle, which the run manifest refers to: a result that cannot be tied to a
specific ATT&CK version cannot be reproduced, because technique identifiers are
added, renamed and revoked between versions.

The bundle is pinned to a version rather than taken from `master`, so rebuilding
the knowledge base a year from now produces the same file.

Revoked and deprecated techniques are dropped. Keeping them would let retrieval
ground an answer in an identifier that no longer exists, which is the failure the
grammar cannot catch on its own: it constrains the shape of a technique id, not
whether MITRE still publishes it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

__all__ = ["Technique", "extract_techniques", "clean_description", "load_catalog",
           "unknown_techniques", "DEFAULT_VERSION", "bundle_url"]

DEFAULT_VERSION = "20.1"
_BASE = ("https://raw.githubusercontent.com/mitre-attack/attack-stix-data/"
         "master/enterprise-attack/enterprise-attack-{version}.json")

# ATT&CK prose carries inline citation markers and markdown links. They add
# nothing an embedding can use and make the retrieved context noisier to read.
_CITATION = re.compile(r"\(Citation:[^)]*\)")
_MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_CODE = re.compile(r"<code>(.*?)</code>", re.DOTALL)
_WS = re.compile(r"\s+")


def bundle_url(version: str = DEFAULT_VERSION) -> str:
    return _BASE.format(version=version)


def clean_description(text: str | None) -> str:
    if not text:
        return ""
    text = _CITATION.sub("", text)
    text = _MD_LINK.sub(r"\1", text)
    text = _CODE.sub(r"\1", text)
    return _WS.sub(" ", text).strip()


@dataclass(frozen=True, slots=True)
class Technique:
    technique_id: str
    name: str
    is_subtechnique: bool
    parent_id: str | None
    tactics: tuple[str, ...]
    platforms: tuple[str, ...]
    url: str
    description: str
    # What the retriever embeds. Name and tactics are repeated into it on
    # purpose: an alert names a behaviour, and the tactic words carry much of
    # the signal that matches it.
    text: str

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


def _attack_id(obj: dict[str, Any]) -> tuple[str, str] | None:
    for ref in obj.get("external_references") or ():
        if ref.get("source_name") == "mitre-attack" and ref.get("external_id"):
            return str(ref["external_id"]), str(ref.get("url") or "")
    return None


def extract_techniques(bundle: dict[str, Any], max_description: int = 1200) -> list[Technique]:
    out: list[Technique] = []
    for obj in bundle.get("objects") or ():
        if obj.get("type") != "attack-pattern":
            continue
        if obj.get("revoked") or obj.get("x_mitre_deprecated"):
            continue
        ident = _attack_id(obj)
        if ident is None:
            continue
        technique_id, url = ident

        tactics = tuple(
            str(p["phase_name"])
            for p in obj.get("kill_chain_phases") or ()
            if p.get("kill_chain_name") == "mitre-attack" and p.get("phase_name")
        )
        is_sub = bool(obj.get("x_mitre_is_subtechnique"))
        parent = technique_id.split(".")[0] if is_sub and "." in technique_id else None
        description = clean_description(obj.get("description"))[:max_description]
        tactic_words = ", ".join(t.replace("-", " ") for t in tactics)

        out.append(Technique(
            technique_id=technique_id,
            name=str(obj.get("name") or ""),
            is_subtechnique=is_sub,
            parent_id=parent,
            tactics=tactics,
            platforms=tuple(str(p) for p in obj.get("x_mitre_platforms") or ()),
            url=url,
            description=description,
            text=f"{obj.get('name')}. Tactics: {tactic_words}. {description}".strip(),
        ))

    # Sorted so the output file is byte-identical across runs on the same bundle.
    out.sort(key=lambda t: (t.technique_id.split(".")[0], t.technique_id))
    return out


def load_catalog(path: Path) -> dict[str, Technique]:
    """Read techniques.jsonl back, keyed by technique id.

    Used to check that a technique the model named actually exists. The grammar
    constrains the shape of an identifier; only the catalogue knows whether MITRE
    publishes it.
    """
    catalog: dict[str, Technique] = {}
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{n}: {exc}") from exc
            catalog[row["technique_id"]] = Technique(
                technique_id=row["technique_id"],
                name=row["name"],
                is_subtechnique=row["is_subtechnique"],
                parent_id=row["parent_id"],
                tactics=tuple(row["tactics"]),
                platforms=tuple(row["platforms"]),
                url=row["url"],
                description=row["description"],
                text=row["text"],
            )
    return catalog



def unknown_techniques(ids: Iterator[str] | tuple[str, ...] | list[str],
                       catalog: dict[str, Technique]) -> tuple[str, ...]:
    """Technique ids the model named that ATT&CK does not publish.

    The grammar guarantees that an id has the shape T#### or T####.###. It cannot
    guarantee that the technique exists, and a model asked to name one will
    produce a well-formed identifier whether or not it knows a real answer. In an
    early probe of this pipeline, llama 3.1 8B answered a brute-force alert with
    T1142, which is the shape of a technique id and is not a technique: it was
    revoked. Counting these is how technique hallucination is measured, and
    grounding them in retrieval is what the RAG arm is supposed to fix.
    """
    return tuple(t for t in ids if t not in catalog)


def _read_bundle(stix: Path | None, version: str, cache: Path) -> tuple[dict[str, Any], str, str]:
    """Return (bundle, sha256, source). Downloads only when no local file is given."""
    if stix is not None:
        raw = stix.read_bytes()
        return json.loads(raw), hashlib.sha256(raw).hexdigest(), str(stix)

    url = bundle_url(version)
    if cache.exists():
        raw = cache.read_bytes()
    else:
        print(f"downloading {url}", file=sys.stderr)
        with urllib.request.urlopen(url, timeout=300) as resp:  # noqa: S310
            raw = resp.read()
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(raw)
    return json.loads(raw), hashlib.sha256(raw).hexdigest(), url


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build the ATT&CK knowledge base.")
    ap.add_argument("--out", type=Path, default=Path("attack_kb"))
    ap.add_argument("--version", default=DEFAULT_VERSION,
                    help=f"ATT&CK version to pin. Default {DEFAULT_VERSION}")
    ap.add_argument("--stix", type=Path, default=None,
                    help="Use a local STIX bundle instead of downloading.")
    ap.add_argument("--cache", type=Path, default=None,
                    help="Where to keep the downloaded bundle. Default <out>/.stix_cache.json")
    args = ap.parse_args(argv)

    cache = args.cache or (args.out / ".stix_cache.json")
    bundle, sha256, source = _read_bundle(args.stix, args.version, cache)

    collection = next((o for o in bundle.get("objects") or ()
                       if o.get("type") == "x-mitre-collection"), {})
    declared = str(collection.get("x_mitre_version") or "")
    if args.stix is None and declared and declared != args.version:
        print(f"WARNING: bundle declares version {declared}, asked for {args.version}",
              file=sys.stderr)

    techniques = extract_techniques(bundle)
    if not techniques:
        print("no techniques extracted; is this an enterprise-attack bundle?", file=sys.stderr)
        return 1

    args.out.mkdir(parents=True, exist_ok=True)
    jsonl = args.out / "techniques.jsonl"
    with open(jsonl, "w", encoding="utf-8", newline="\n") as fh:
        for t in techniques:
            fh.write(t.to_json() + "\n")

    subs = sum(1 for t in techniques if t.is_subtechnique)
    version_text = "\n".join([
        f"attack_version: {declared or args.version}",
        f"source: {source}",
        f"source_sha256: {sha256}",
        f"techniques: {len(techniques)}",
        f"  parent: {len(techniques) - subs}",
        f"  sub: {subs}",
        "revoked_and_deprecated: excluded",
        f"built: {datetime.now(timezone.utc).replace(microsecond=0).isoformat()}",
    ]) + "\n"
    (args.out / "attack_version.txt").write_text(version_text, encoding="utf-8")

    print(f"{len(techniques)} techniques -> {jsonl}", file=sys.stderr)
    print(version_text, file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

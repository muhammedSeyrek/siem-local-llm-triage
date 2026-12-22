"""The provenance record - STRUCTURE.md section 4 (FROZEN).

The harness appends exactly one line to `results/_manifest.jsonl` per completed
run. The paper's reproducibility claim rests on this file, and it cannot be
back-filled: a run whose model digest or corpus hash was not recorded at the
time is a run that cannot be tied to its inputs afterwards.

Field order below is the field order in STRUCTURE.md section 4 and is preserved
on serialization so that `git diff` on the manifest stays readable.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import uuid
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

__all__ = [
    "RunRecord",
    "append_run",
    "read_runs",
    "run_exists",
    "file_sha256",
    "git_commit",
    "now_iso",
    "new_run_id",
    "MANIFEST_NAME",
]

MANIFEST_NAME = "_manifest.jsonl"

_REQUIRED_STR = (
    "run_id",
    "config_name",
    "config_sha256",
    "corpus_file",
    "corpus_sha256",
    "attack_kb_version",
    "attack_kb_sha256",
    "model_name",
    "model_quant",
    "model_digest",
    "started_at",
    "finished_at",
    "git_commit",
    "host",
    "llama_cpp_version",
)


@dataclass(frozen=True, slots=True)
class RunRecord:
    """One completed run. Every field is mandatory; `energy_wh` may be null."""

    run_id: str
    config_name: str
    config_sha256: str
    corpus_file: str
    corpus_sha256: str
    attack_kb_version: str
    attack_kb_sha256: str
    model_name: str
    model_quant: str
    model_digest: str
    seed: int
    n_alerts: int
    started_at: str
    finished_at: str
    git_commit: str
    host: str
    llama_cpp_version: str
    latency_p50_ms: int
    latency_p95_ms: int
    peak_vram_mb: int
    energy_wh: float | None = None

    def __post_init__(self) -> None:
        from .naming import parse_config_name

        parse_config_name(self.config_name)

        for name in _REQUIRED_STR:
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"manifest field {name!r} must be a non-empty string")

        for name in ("seed", "n_alerts", "latency_p50_ms", "latency_p95_ms", "peak_vram_mb"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"manifest field {name!r} must be a non-negative integer")

        if self.latency_p95_ms < self.latency_p50_ms:
            raise ValueError("latency_p95_ms must be >= latency_p50_ms")

        if self.n_alerts == 0:
            raise ValueError("n_alerts must be > 0; a run over zero alerts is not a run")

        if self.energy_wh is not None and (
            not isinstance(self.energy_wh, (int, float)) or self.energy_wh < 0
        ):
            raise ValueError("energy_wh must be a non-negative number or null")

        for name in ("started_at", "finished_at"):
            try:
                parsed = datetime.fromisoformat(getattr(self, name))
            except ValueError as exc:
                raise ValueError(
                    f"manifest field {name!r} must be an ISO 8601 timestamp with UTC offset, "
                    f"e.g. 2026-12-03T22:14:07+03:00"
                ) from exc
            # A naive timestamp parses but is useless for provenance: runs on hosts in
            # different zones become unorderable. The offset is mandatory.
            if parsed.utcoffset() is None:
                raise ValueError(
                    f"manifest field {name!r} is missing its UTC offset, "
                    f"e.g. 2026-12-03T22:14:07+03:00"
                )

        if datetime.fromisoformat(self.finished_at) < datetime.fromisoformat(self.started_at):
            raise ValueError("finished_at precedes started_at")

    def to_json(self) -> str:
        """One JSON object on one line, fields in STRUCTURE.md order."""
        return json.dumps(asdict(self), ensure_ascii=False, separators=(",", ":"))

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> RunRecord:
        known = {f.name for f in fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"unknown manifest field(s): {sorted(unknown)}")
        missing = known - set(raw) - {"energy_wh"}
        if missing:
            raise ValueError(f"missing manifest field(s): {sorted(missing)}")
        return cls(**raw)


def manifest_path(results_root: Path | str = "results") -> Path:
    return Path(results_root) / MANIFEST_NAME


def append_run(record: RunRecord, results_root: Path | str = "results") -> Path:
    """Append one record. Written as a single line and fsynced before returning.

    Refuses to write a `run_id` that is already present, so a resumed or
    re-executed run cannot silently produce two provenance records.
    """
    path = manifest_path(results_root)
    path.parent.mkdir(parents=True, exist_ok=True)

    if run_exists(record.run_id, results_root):
        raise ValueError(f"run_id {record.run_id!r} is already recorded in {path}")

    line = record.to_json() + "\n"
    with open(path, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())
    return path


def read_runs(results_root: Path | str = "results") -> Iterator[RunRecord]:
    """Yield every recorded run. Raises on a malformed line, naming its number."""
    path = manifest_path(results_root)
    if not path.exists():
        return
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield RunRecord.from_dict(json.loads(line))
            except (ValueError, json.JSONDecodeError) as exc:
                raise ValueError(f"{path}:{n}: malformed manifest line: {exc}") from exc


def run_exists(run_id: str, results_root: Path | str = "results") -> bool:
    return any(r.run_id == run_id for r in read_runs(results_root))


# --- helpers for populating a record -------------------------------------------------

def file_sha256(path: Path | str, chunk: int = 1 << 20) -> str:
    """Streaming SHA-256; the corpus files are too large to read whole."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def git_commit(repo: Path | str = ".") -> str:
    """Current commit, suffixed `-dirty` when the working tree has changes."""
    def run(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=str(repo), capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        sha = run("rev-parse", "HEAD")
        dirty = run("status", "--porcelain")
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        raise RuntimeError(
            "cannot read the git commit; a run must be traceable to a commit, "
            "so commit the working tree before running the harness"
        ) from exc
    return f"{sha}-dirty" if dirty else sha


def now_iso() -> str:
    """Local time with UTC offset, e.g. 2026-12-03T22:14:07+03:00 (no microseconds)."""
    return datetime.now().astimezone().replace(microsecond=0).isoformat()


def new_run_id() -> str:
    return str(uuid.uuid4())

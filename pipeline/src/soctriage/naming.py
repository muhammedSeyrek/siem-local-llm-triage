"""Configuration names and result paths - STRUCTURE.md section 3 (FROZEN).

The binding chain is:

    configs/*.yaml  ->  name: llama8b_q4_singlepass_k3
                    ->  results/llama8b_q4_singlepass_k3/seed_0.jsonl

One-to-one, no exceptions. Template:

    <model><size>_<quant>_<strategy>_k<k>

`_` is the field separator, so no field may contain `_`. Examples:
`qwen14b_q4_pcj_k3`, `llama3b_fp16_singlepass_k1`, `mixtral8x7b_q4_selfcons_k5`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

__all__ = ["ConfigName", "parse_config_name", "is_valid_config_name", "result_dir", "seed_file"]

# Field separator is `_`, so each field is `_`-free by construction.
_PATTERN = re.compile(
    r"^(?P<model>[a-z][a-z0-9]*?)"       # model family, e.g. llama, qwen, mixtral
    r"(?P<size>\d+(?:x\d+)?b)"           # parameter size, e.g. 8b, 14b, 8x7b
    r"_(?P<quant>[a-z0-9]+)"             # quantization token, e.g. q4, q8, fp16
    r"_(?P<strategy>[a-z0-9]+)"          # strategy, e.g. singlepass, pcj, selfcons
    r"_k(?P<k>\d+)$"                     # retrieval depth
)


@dataclass(frozen=True, slots=True)
class ConfigName:
    """A parsed configuration name. `str(ConfigName)` round-trips exactly."""

    model: str
    size: str
    quant: str
    strategy: str
    k: int

    def __str__(self) -> str:
        return f"{self.model}{self.size}_{self.quant}_{self.strategy}_k{self.k}"


def parse_config_name(name: str) -> ConfigName:
    """Parse a configuration name, or raise ValueError naming what is wrong."""
    m = _PATTERN.match(name)
    if m is None:
        raise ValueError(
            f"configuration name {name!r} does not match the frozen template "
            "<model><size>_<quant>_<strategy>_k<k> "
            "(lower-case, no spaces, no `_` inside a field); "
            "see STRUCTURE.md section 3"
        )
    parsed = ConfigName(
        model=m["model"],
        size=m["size"],
        quant=m["quant"],
        strategy=m["strategy"],
        k=int(m["k"]),
    )
    # Guard against names that parse but do not round-trip, e.g. `k03`.
    if str(parsed) != name:
        raise ValueError(
            f"configuration name {name!r} is not canonical; the canonical form is {str(parsed)!r}"
        )
    return parsed


def is_valid_config_name(name: str) -> bool:
    try:
        parse_config_name(name)
    except ValueError:
        return False
    return True


def result_dir(name: str, results_root: Path | str = "results") -> Path:
    """`results/<config_name>/`. Validates the name first."""
    parse_config_name(name)
    return Path(results_root) / name


def seed_file(name: str, seed: int, results_root: Path | str = "results") -> Path:
    """`results/<config_name>/seed_<n>.jsonl`. Seeds are zero-indexed."""
    if seed < 0:
        raise ValueError(f"seed must be zero-indexed and non-negative, got {seed}")
    return result_dir(name, results_root) / f"seed_{seed}.jsonl"

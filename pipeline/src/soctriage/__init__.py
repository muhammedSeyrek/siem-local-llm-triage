"""Local-LLM + RAG triage of SIEM alerts: research pipeline.

Layout and naming are fixed by STRUCTURE.md (FROZEN 2026-11-26). The three
bindings that analysis scripts depend on live in this package:

* `soctriage.naming`   - configuration name template and result paths (section 3)
* `soctriage.manifest` - the `results/_manifest.jsonl` provenance record (section 4)
"""

__version__ = "0.1.0"

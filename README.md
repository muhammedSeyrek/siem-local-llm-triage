# siem-local-llm-triage

Privacy-preserving triage of SIEM alerts with locally deployed large language
models and retrieval-augmented generation over MITRE ATT&CK.

The system consumes Wazuh and Suricata alerts, retrieves relevant ATT&CK
techniques from a local knowledge base, classifies and enriches each alert with a
quantized local model, and produces an escalation recommendation. No alert content
leaves the organizational perimeter at any point.

**Status:** pre-submission. An earlier, small-scale version of this work was first
submitted on 2026-04-25; this repository is the public record of the extended
study. Repository layout is specified and frozen in [`STRUCTURE.md`](STRUCTURE.md);
the phase plan and its completion criteria are in [`PLAN.md`](PLAN.md).

## Architecture

The central design decision is that the laboratory is a **data source, not a
measurement instrument**. An earlier iteration ran the evaluation inside the live
lab, which did not scale past a few dozen alerts. Generation, measurement and
demonstration are now separated into three stages.

### Stage A: corpus production (once, in Docker)

Wazuh, Suricata and OWASP Juice Shop are brought up, alerts are generated, and the
stack is shut down. Three sources feed one normalized corpus:

| Source | Contribution |
|---|---|
| AIT-ADS | 2.3M labeled alerts, downloaded as JSON; nothing to install |
| AIT-LDSv2 replay | A variant produced under this project's own rule set |
| Juice Shop + Atomic Red Team | This project's own testbed; each atomic test is already mapped to an ATT&CK technique, which yields ground truth at no cost |

Output is a single frozen artifact: `corpus/corpus_v1.jsonl`, with a version
number, SHA-256 sums and a measured inter-annotator agreement. Ground-truth
labeling happens on the frozen corpus, never during an experiment.

Alerts are labeled `attack`, `benign` or `ambiguous`. The third class matters:
`labels.csv` in AIT-ADS gives attack *windows*, and not every alert inside a window
is an attack alert. Alerts that fall in a window but cannot reasonably be tied to
the attack are marked `ambiguous` and sent to human review rather than silently
counted as positives.

### Stage B: evaluation (repeatedly, on bare metal, with the GPU)

The evaluation never runs in a virtual machine: consumer VMware does not pass a
GPU through cleanly, and latency measured inside a VM is not credible. The harness
reads the frozen JSONL and writes a result JSONL. No network, no live SIEM, no
webhook. An experiment is a pure function: corpus plus configuration to result.

Output grammar is enforced with GBNF, so a parse failure is not a possible outcome.

### Stage C: deployment validation (once, small)

The Docker lab comes back up and the real loop is demonstrated end to end: Wazuh
raises an alert, the integrator posts it to the service, the service enriches it,
the result is written back to Wazuh. Two to three hundred alerts is enough. What is
measured here is deployability, not scientific performance: p50 and p95 end-to-end
latency, queue behaviour, and what happens when the service dies. None of the
paper's result tables come from this stage.

## Implementation languages

Language per component, following the measurements reported in the citation below
rather than preference:

| Layer | Language | Rationale |
|---|---|---|
| Research pipeline, metrics, corpus processing, QLoRA | Python | The workload is I/O-bound; reference implementations for the statistics and ML live here |
| Stage C deployment service | Rust | Security-critical parser handling attacker-influenced JSON; measured startup, binary size and network throughput |
| Stage C comparison service | Python | Same contract, for a p95 and RSS comparison against Rust |
| Laboratory infrastructure | Docker Compose and shell | - |

A vector database is deliberately **not** used in production. With 703 techniques
at 768 dimensions the index is about 2 MB, and a flat in-memory cosine scan in Rust
answers in microseconds. ChromaDB is kept in the research pipeline for convenience
and persistence only.

Yıldırım, M., & Seyrek, M. (2026). Memory Safety and Network Communication in
Programming Languages: A Cyber Security-Focused Comparative and Empirical Analysis
of Rust, Go, Haskell and Other Modern Languages. *Karadeniz Fen Bilimleri Dergisi*,
16(4), 1646-1672. https://doi.org/10.31466/kfbd.1976620

## Getting started

```
make setup          # create the pipeline environment from uv.lock
make corpus         # raw -> normalize -> align -> sample -> hash
make kb             # STIX -> attack_kb/techniques.jsonl + embeddings.npy
make smoke          # 20 alerts, 2 models: verify the pipeline runs
make run CONFIG=llama8b_q4_singlepass_k3
make metrics
make figures
```

`make help` lists every target. Step-by-step reproduction instructions are in
`paper/reproduce.md`.

Requires `git-lfs`; run `git lfs install` before producing any corpus or result
file, or large artifacts will be committed as raw blobs.

## Reproducibility

Every completed run appends one line to `results/_manifest.jsonl` recording the
configuration hash, corpus hash, ATT&CK version, model digest, seed, git commit,
host, latency percentiles, peak VRAM and energy. The file is append-only and
cannot be back-filled. Configuration names map one-to-one onto result directories,
and both are locked by tests in `pipeline/tests/`.

## License

Apache-2.0. See [`LICENSE`](LICENSE).

# Repository Structure Contract

**Status: FROZEN — 2026-11-26**

This document defines the repository layout and naming conventions as binding
specification. The structure is frozen; changes are permitted only through the
procedure described in section 8.

Rationale: once experiment runs begin, result paths, configuration names and the
manifest schema are hard-wired into the analysis scripts. Changing them later
invalidates results that have already been produced.

---

## 1. Tree

```
siem-local-llm-triage/
├── README.md                  # architecture, language rationale, KFBD citation
├── PLAN.md                    # phase plan and completion criteria
├── STRUCTURE.md               # this file
├── LICENSE                    # Apache-2.0
├── CITATION.cff
├── Makefile                   # single-command entry points
├── .gitattributes             # git-lfs rules
├── .gitignore
│
├── corpus/                    # Stage A output — the project's primary artifact
│   ├── raw/                   # NEVER COMMITTED — downloaded third-party data
│   │   ├── ait_ads/
│   │   ├── guide/
│   │   └── own_testbed/
│   ├── corpus_v1.jsonl        # git-lfs — merged, normalized, labeled corpus
│   ├── splits/
│   │   ├── screen_500.jsonl   # broad screening
│   │   ├── core_2000.jsonl    # main results and ablations
│   │   └── full_20k.jsonl     # headline configurations
│   ├── annotation/
│   │   ├── guideline.md       # annotation guideline
│   │   ├── annotator_a.csv
│   │   ├── annotator_b.csv
│   │   ├── annotator_c.csv
│   │   ├── adjudicated.csv    # final labels after disagreement resolution
│   │   └── agreement.json     # Cohen's / Fleiss' kappa
│   ├── VERSION
│   └── SHA256SUMS
│
├── attack_kb/                 # MITRE ATT&CK knowledge base (DATA)
│   ├── attack_version.txt     # ATT&CK version + STIX bundle SHA-256
│   ├── techniques.jsonl
│   └── embeddings.npy         # git-lfs
│
├── pipeline/                  # Python research pipeline
│   ├── pyproject.toml
│   ├── uv.lock                # dependency lock — mandatory
│   ├── src/soctriage/
│   │   ├── corpus/            # normalize.py, align.py, sample.py
│   │   ├── attack_kb/         # build_kb.py (STIX -> techniques + embeddings) [CODE]
│   │   ├── retrieval/         # embed.py, chroma_store.py, flat_index.py, hybrid.py
│   │   ├── inference/         # llama_client.py, grammar.py, batching.py
│   │   ├── strategies/        # single_pass.py, self_consistency.py,
│   │   │                      #   propose_challenge_judge.py
│   │   ├── metrics/           # classification.py, calibration.py, ranking.py,
│   │   │                      #   retrieval.py, stats.py
│   │   ├── privacy/           # leak_scan.py, redact.py
│   │   ├── finetune/          # qlora_train.py, split_scenarios.py
│   │   └── harness.py         # config -> results, resume-capable
│   └── tests/
│
├── service/                   # Stage C deployment service
│   ├── rust/                  # primary implementation
│   │   ├── Cargo.toml
│   │   ├── Cargo.lock
│   │   └── src/
│   │       ├── main.rs
│   │       ├── webhook.rs     # Wazuh integrator receiver
│   │       ├── alert.rs       # safe parsing via serde
│   │       ├── index.rs       # 703 techniques, flat in-memory cosine
│   │       ├── llm.rs         # llama.cpp HTTP client
│   │       ├── escalation.rs  # decision engine
│   │       └── telemetry.rs   # p50/p95, RSS
│   └── python/                # comparison implementation, same contract
│       ├── app.py
│       └── requirements.lock
│
├── lab/                       # Stage A and Stage C infrastructure
│   ├── docker-compose.yml     # wazuh manager + indexer, juice shop
│   ├── wazuh/                 # ossec.conf, integrator definition, local_rules.xml
│   ├── suricata/              # ruleset version note, local.rules
│   └── attack/                # atomic red team / caldera scenarios [SCENARIOS]
│
├── configs/                   # experiment configurations (YAML)
│   ├── _base.yaml             # shared defaults
│   ├── sweep_models.yaml
│   ├── sweep_quant.yaml
│   ├── ablation_rag.yaml
│   ├── isocompute.yaml
│   └── privacy.yaml
│
├── results/                   # git-lfs
│   ├── _manifest.jsonl        # provenance record — one line per run
│   └── <config_name>/
│       └── seed_<n>.jsonl
│
├── analysis/
│   ├── pareto.py              # accuracy / cost Pareto frontier
│   ├── privacy_tax.py         # local vs cloud vs redacted
│   ├── coverage_risk.py       # selective prediction curves
│   ├── leakage.py             # sensitive-entity distribution per alert
│   ├── generalization.py      # cross-scenario fine-tuning
│   ├── tables.py              # generates all tables
│   └── out/                   # generated figures and tables (PDF/PNG/TeX)
│
└── paper/
    ├── env.md                 # hardware, driver, CUDA versions
    ├── perf.md                # measured tok/s, prefill, VRAM
    ├── methodology_notes.md   # power analysis, justification for n and seeds
    └── reproduce.md           # step-by-step reproduction instructions
```

---

## 2. Directory contracts

| Directory | Holds | Never holds |
|---|---|---|
| `corpus/raw/` | Downloaded third-party data, unmodified | Anything committed to git |
| `corpus/` | Normalized, labeled, hashed corpus | Raw data, temporary files |
| `attack_kb/` | ATT&CK data and embeddings | Code |
| `pipeline/` | Python code and tests | Data, results, model weights |
| `service/` | Deployment service code | Research code, metric computation |
| `lab/` | Infrastructure definitions and attack scenarios | Generated alerts (those go to `corpus/raw/`) |
| `configs/` | YAML only | Scripts |
| `results/` | JSONL output and the manifest only | Figures, tables, analysis |
| `analysis/` | Scripts that produce figures and tables | Code that runs experiments |
| `paper/` | Prose and measurement notes | Generated figures (those live in `analysis/out/`) |

**Critical distinction:** `attack_kb/` is data, `pipeline/src/soctriage/attack_kb/` is
code, and `lab/attack/` holds attack scenarios. These are three different things in
three different places.

---

## 3. Naming conventions

- Directory and file names: `snake_case`, ASCII only, no spaces.
- Configuration name = directory name under `results/`. One-to-one, no exceptions.
  Example: `name: llama8b_q4_singlepass_k3` in `configs/sweep_models.yaml`
  maps to `results/llama8b_q4_singlepass_k3/seed_0.jsonl`
- Configuration name template: `<model><size>_<quant>_<strategy>_k<k>`
  Examples: `qwen14b_q4_pcj_k3`, `llama3b_fp16_singlepass_k1`
- Seed files: `seed_0.jsonl` … `seed_<n-1>.jsonl`. Zero-indexed.
- Figure scripts are named by content, **never by figure number**
  (figure numbering changes during writing).
- Corpus versions: `corpus_v1.jsonl`, `corpus_v2.jsonl`. The filename carries the
  version; files are never overwritten in place.

---

## 4. `results/_manifest.jsonl` schema

The harness appends one line per completed run. This file is the provenance record;
the paper's reproducibility claim rests on it.

```json
{
  "run_id": "uuid",
  "config_name": "llama8b_q4_singlepass_k3",
  "config_sha256": "...",
  "corpus_file": "corpus/splits/core_2000.jsonl",
  "corpus_sha256": "...",
  "attack_kb_version": "v16.1",
  "attack_kb_sha256": "...",
  "model_name": "llama-3.1-8b-instruct",
  "model_quant": "Q4_K_M",
  "model_digest": "...",
  "seed": 0,
  "n_alerts": 2000,
  "started_at": "2026-12-03T22:14:07+03:00",
  "finished_at": "2026-12-04T00:41:52+03:00",
  "git_commit": "...",
  "host": "env.md#workstation-1",
  "llama_cpp_version": "...",
  "latency_p50_ms": 6410,
  "latency_p95_ms": 9820,
  "peak_vram_mb": 7340,
  "energy_wh": 112.4
}
```

---

## 5. git-lfs and .gitignore

**Tracked with git-lfs** (`.gitattributes`):
```
corpus/*.jsonl        filter=lfs diff=lfs merge=lfs -text
corpus/splits/*.jsonl filter=lfs diff=lfs merge=lfs -text
attack_kb/*.npy       filter=lfs diff=lfs merge=lfs -text
results/**/*.jsonl    filter=lfs diff=lfs merge=lfs -text
analysis/out/*.pdf    filter=lfs diff=lfs merge=lfs -text
```

**Never committed** (`.gitignore`):
```
corpus/raw/
*.gguf
*.safetensors
models/
__pycache__/
.venv/
target/
.pytest_cache/
.chroma/
*.log
```

If `results/` exceeds 100 MB in total, move it to Zenodo and keep only
`_manifest.jsonl` plus the DOI reference in the repository.

---

## 6. Makefile entry points

Single-command entry points. The reproduction instructions refer to these.

```
make corpus        # raw -> normalize -> align -> sample -> hash
make kb            # STIX -> attack_kb/techniques.jsonl + embeddings
make smoke         # 20 alerts, 2 models — verify the pipeline runs
make run CONFIG=   # run a single configuration (resume-capable)
make sweep SET=    # run a configuration set sequentially
make metrics       # results -> metric tables
make figures       # all figures into analysis/out
make service-rust  # build the Rust service
make lab-up        # docker compose up
make lab-down      # docker compose down -v
```

---

## 7. Language boundaries

| Layer | Language | Rationale |
|---|---|---|
| Research pipeline, metrics, ML, corpus processing | Python | I/O-bound workload; scipy/sklearn/PyTorch reference implementations |
| Stage C deployment service | Rust (primary) | Security-critical parser; measured startup and network performance |
| Stage C comparison implementation | Python | For p95/RSS comparison against Rust |
| Lab infrastructure | Docker Compose + shell | — |

Language selection follows the measurements reported in:
Yıldırım, M., & Seyrek, M. (2026). Memory Safety and Network Communication in
Programming Languages: A Cyber Security-Focused Comparative and Empirical Analysis
of Rust, Go, Haskell and Other Modern Languages. *Karadeniz Fen Bilimleri Dergisi*,
16(4), 1646–1672. https://doi.org/10.31466/kfbd.1976620

**Rule:** no Rust in the research pipeline, no heavy Python dependencies in the
deployment service. New components take their language from the table above.

---

## 8. Change policy

The structure is frozen. A change is made only if all three conditions hold:

1. The current structure **cannot** accommodate the work (an impossibility, not a
   preference).
2. The change does not invalidate the path or manifest schema of any result already
   produced; if it does, the affected runs must be re-executed.
3. The change is recorded in this file with a date and a rationale, and committed.

Adding new files is not a change — it is unrestricted as long as it respects the
directory contracts above. **Moving** or **renaming** directories, or altering the
configuration/result naming templates, is a change and is subject to the procedure
above.

### Change log

| Date | Change | Rationale |
|---|---|---|
| 2026-11-26 | Initial freeze | — |

# Phase plan

Dated and public, so that progress is verifiable. Phases run in order. Each has a
goal, concrete steps and a **done criterion**. Do not start the next phase before
the criterion is met: the most common failure mode is writing the harness before
the corpus has settled.

Paths below follow `STRUCTURE.md` (FROZEN 2026-11-26).

---

## Phase 0: setup

1. Public GitHub repository `siem-local-llm-triage`, Apache-2.0.
2. Directory tree per `STRUCTURE.md` section 1.
3. `README.md`: architecture summary, components, and the note that the initial
   submission was 2026-04-25. This commit starts the priority trail.
4. `PLAN.md`: this plan.
5. Start the AIT-ADS download: `zenodo.org/records/8263181` -> `ait_ads.zip`
   (96 MB compressed, about 2.9 GB extracted).
6. Run `nvidia-smi`; record driver and CUDA version in `paper/env.md`, plus the
   llama.cpp build or Ollama version if installed.

**Done:** repository public, first commit pushed, archive downloaded.

---

## Phase 1, week 1: corpus

The critical phase. Rushing here invalidates everything downstream.

1. Extract the archive into its own empty directory, `corpus/raw/ait_ads/`. Keep
   scripts elsewhere and pass paths as arguments: downloaded data is untrusted
   input, and an interpreter started inside that directory can load code from it.
2. Inspect the structure: `<scenario>_wazuh.json` holds Wazuh and Suricata alerts,
   `labels.csv` holds the start and end times of attack phases.
3. Write `pipeline/src/soctriage/corpus/normalize.py`. One schema:
   `alert_id, source, rule_id, rule_level, rule_description, raw_json, timestamp,
   scenario, label, label_source, attack_phase, gt_technique, annotator_agreement`
4. **Label alignment, carefully.** `labels.csv` gives attack *windows*; an alert
   inside a window is not necessarily an attack alert, since benign activity runs
   concurrently. Follow the AIT-ADS alignment procedure and mark alerts that fall
   inside a window but cannot reasonably be associated with the attack as
   `ambiguous`, for human review. Three classes: attack, benign, ambiguous.
5. **Define the operational funnel.** Which `rule_level` threshold admits an alert
   to the LLM layer? State it explicitly and drop everything below it from the
   corpus. This single decision removes the class of trivial negatives that
   dominated the earlier study's false positives.
6. Stratified sampling in `pipeline/src/soctriage/corpus/sample.py`:
   - `corpus/splits/screen_500.jsonl` for broad screening
   - `corpus/splits/core_2000.jsonl` for main results, stratified by source,
     rule_level, label and scenario
   - `corpus/splits/full_20k.jsonl` for headline configurations
7. **Annotation round.** A 500-alert golden subset drawn from `core_2000`. Write
   `corpus/annotation/guideline.md` first, with explicit rules for borderline
   cases, then annotate independently: the author, the co-author, and an external
   analyst if one can be found. Compute Cohen's or Fleiss' kappa into
   `corpus/annotation/agreement.json`. **If kappa is below 0.6 the guideline is
   broken: fix it and repeat.** Disagreements are resolved into
   `corpus/annotation/adjudicated.csv`.
8. Freeze: `corpus/corpus_v1.jsonl`, `corpus/SHA256SUMS`, `corpus/VERSION`.

**Done:** frozen corpus with hashes, kappa at or above 0.6, guideline committed.

---

## Phase 2, week 2: harness

1. Build llama.cpp with CUDA. Blackwell needs `sm_120` and CUDA 12.8 or newer; the
   build can take a day, which is normal.
2. Write the **GBNF grammar** forcing the output schema: `classification`,
   `confidence`, `severity`, `techniques[]`, `analysis`, `recommendation`. After
   this, a parse failure is no longer a possible outcome. This was the root cause
   of the zero-percent row in the earlier study.
3. `pipeline/src/soctriage/harness.py`, taking `configs/<name>.yaml`. Mandatory
   properties:
   - seed management and repetition count
   - retrieval cache: once per alert, shared across configurations
   - JSONL append after each batch, and **resume**, so a crashed run does not
     restart from zero
   - per alert: latency, prompt and output token counts, peak VRAM from an
     `nvidia-smi` log, and power draw
   - one `results/_manifest.jsonl` line per completed run, written through
     `soctriage.manifest`. Do not defer this; it cannot be back-filled, and the
     reproducibility claim is tested here first.
4. `pipeline/src/soctriage/metrics/`: accuracy, balanced accuracy, MCC, Cohen's
   kappa, macro-F1, PR-AUC, bootstrap 95 percent CI, McNemar, ECE with a
   reliability diagram, alert reduction at fixed recall, coverage-risk curve.
5. Smoke test: 20 alerts by 2 models, end to end.

**Done:** one command runs a configuration, writes results and metrics, and can be
interrupted and resumed.

---

## Phase 3, week 3: pilot and calibration

The size of the experiment matrix is decided here by measurement, not estimate.

1. Measure real throughput: 3B, 8B and 14B at Q4, batch 1 and batch 8/16/32.
   Tokens per second, prefill, seconds per alert. Record in `paper/perf.md`; these
   numbers go into the paper.
2. Measure the prompt token distribution separately for k in {1, 3, 5}. How much of
   the latency is prefill?
3. **Variance:** one configuration, 200 alerts, 10 seeds. Report the standard
   deviation across runs and the per-alert class consistency as Fleiss' kappa.
   This is already a finding.
4. **Power analysis:** from the measured variance, compute the n and seed count
   needed to detect a 5-point F1 difference at 80 percent power. Record in
   `paper/methodology_notes.md`. This paragraph closes the sample-size question.
5. Fix the matrix against measured throughput: how many configurations, at what
   alert count, over how many days.

**Done:** measured throughput table, justified n and seed count, scheduled matrix.

---

## Phase 4, weeks 4-5: model and quantization sweep

1. Local: 3B, 8B, 14B, all at Q4_K_M, on `core_2000`, at the chosen seed count.
2. Quantization ladder: FP16 to Q8 to Q5 to Q4 on 3B, Q8 to Q5 to Q4 on 8B.
3. **Measure the cliff:** run 32B Q4 with offload and document the latency jump
   between 14B and 32B. This is the sharpest point of the Pareto figure.
4. Rented-GPU round, batched into one session: 8B FP16, 32B without offload, 70B,
   and a cloud reference model. Budget 30 to 80 USD.
5. Leave runs overnight, inspect in the morning, commit `results/` daily.

**Done:** every data point for the accuracy-cost Pareto frontier, with CIs.

---

## Phase 5, week 6: RAG ablation

1. Arms: LLM-only with grammar, BM25, dense at k in {1, 3, 5, 10}, hybrid RRF, and
   hybrid plus reranker.
2. Threshold sweep: 0.5, 0.65, 0.8, none.
3. Embedding comparison: nomic-embed-text, bge-m3, e5-large.
4. **Measure retrieval separately:** Recall@k, MRR, nDCG@3. This needs
   technique-level ground truth, from Atomic Red Team output or the `gt_technique`
   field of the golden subset.
5. Produce the k against latency curve, joined with the prefill measurement from
   Phase 3.

**Done:** the contribution of RAG is isolated numerically; k and threshold are
justified rather than assumed.

---

## Phase 6, week 7: iso-compute experiment

The heart of the paper.

1. Strategies: single pass, self-consistency at n in {3, 5}, propose-challenge-judge
   as three calls, and an added verification round.
2. **Iso-budget comparison:** at 15 s and 30 s per alert ceilings, run each model
   with the richest strategy that fits the budget. 3B with many calls, against 8B
   with a middling strategy, against 14B with a single pass.
3. Output: at the same latency budget, which (model, strategy) pair wins?
4. Calibration and abstention: coverage-risk curves, producing the sentence
   "at X percent coverage, Y percent precision".

**Done:** the iso-compute question is answered. This single table is the main
contribution.

---

## Phase 7, week 8: QLoRA fine-tuning

1. Split AIT scenarios into train and test **by scenario, not by alert**.
2. QLoRA for 3B and 8B: 4-bit base, gradient checkpointing, sequence length 2048,
   batch 1 with gradient accumulation. Fits in 12 GB.
3. Test on unseen scenarios, producing the cross-scenario generalization figure.
4. Also run the fine-tuned model under the best strategy from Phase 6.

**Done:** the "absence of fine-tuning" limitation of the earlier study has become a
contribution.

---

## Phase 8, week 9: privacy measurement and external validity

1. **Leakage quantification:** Presidio plus custom patterns for RFC1918
   addresses, hostnames, user names, file paths and key or JWT shapes. Count
   sensitive entities per alert across the corpus; report the per-alert mean and
   the corpus total.
2. **Threat model table:** cloud provider, network observer, insider,
   sub-processors, against what each can see, against what the architecture
   guarantees.
3. **Redaction arm:** anonymize, then send to a cloud model. Report the performance
   cost and the residual risk. Three-way comparison: local, raw cloud, redacted
   cloud.
4. **Regulatory map:** GDPR Articles 28 and 44-49, KVKK Article 9, HIPAA business
   associate agreements, against which architectural decision each one forces.
5. **GUIDE external-validity run:** stratified 20k to 50k alerts, prompt adapted to
   its entity and evidence schema, the best three configurations. Real analyst
   labels are the direct answer to the single-annotator criticism.

**Done:** the "privacy-preserving" claim in the title is measured for the first
time.

---

## Phase 9, week 10: escalation, statistics, live demo

1. Have annotators add an **expected escalation level** to the golden subset.
   Metrics: quadratic weighted kappa, Spearman's rho, MAE.
2. Queue simulation: replay alerts on their timestamps against a fixed analyst
   capacity, rule-based ordering against LLM ordering, measuring waiting time and
   time to attack detection.
3. Confidence-modifier ablation, on and off.
4. **All statistical tests:** McNemar with effect size, multiple-comparison
   correction (Holm or Benjamini-Hochberg), confidence intervals on every table.
5. **Stage C demo:** bring the Docker lab up and run the Wazuh to webhook to
   service to write-back loop over 200 to 300 alerts. Report p50 and p95
   end-to-end latency. One sequence diagram and one screenshot.

**Done:** no unvalidated contribution remains.

---

## Phase 10, weeks 11-12: writing and submission

1. **Draw the five figures first.** Write the text to explain the figures, not the
   other way round.
2. Rewrite related work from scratch: ALERT-BENCH/AIDA, Landauer (AIT), "Let the
   Alerts Speak", GUIDE/Freitas, the alert-screening survey, CyberSOCEval,
   AQUA-LLM, Miller on error bars, TRAM/SynthCTI. Fix the author-less citations.
   Reduce Abuaziz and Celiktas to three or four places.
3. Rebuild Table 1 with nuance. Do not award the proposed framework a checkmark in
   every column.
4. Positioning paragraph: the effect observed at small scale in April 2026 was
   confirmed at scale by Tsegai et al. (2026); this work adds the data-sovereignty
   constraint.
5. Reproducibility package: `lab/docker-compose.yml`, pinned versions (ATT&CK
   version and STIX hash, model digests, ET Open date, Suricata version), all
   seeds, raw outputs, Zenodo DOI.
6. Post to arXiv under cs.CR once the draft is strong, immediately before
   submission.
7. Submit to Computers & Security. Declare the preprint in the cover letter.

---

## Weekly rhythm

Data and code for the first two days, then leave runs overnight and inspect
results in the morning. Commit `results/` daily. Check the phase's done criterion
at the end of the week.

## Cut order, if time runs short

1. Reranker ablation (Phase 5)
2. QLoRA (Phase 7)
3. GUIDE arm (Phase 8.5)
4. Queue simulation (Phase 9.2)

**Never cut:** corpus and kappa (Phase 1), harness and grammar (Phase 2), power
analysis (Phase 3), model and quantization sweep (Phase 4), the iso-compute
experiment (Phase 6), privacy measurement (Phase 8.1 to 8.4), statistics
(Phase 9.4). These are the skeleton of the paper.

## Hardware note

The Wazuh indexer, manager and Juice Shop together take 8 to 12 GB under Docker.
Loading a 14B model on top of that will stall a 32 GB machine. **Never run Stage A
or C at the same time as Stage B.** There is no need to: Stage A finishes once.

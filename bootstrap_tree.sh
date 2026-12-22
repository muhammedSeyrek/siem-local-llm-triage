#!/usr/bin/env bash
# Create the directory tree defined in STRUCTURE.md section 1.
# Idempotent: safe to re-run. Creates directories and .gitkeep placeholders only;
# it never overwrites an existing file.
set -euo pipefail

ROOT="${1:-.}"
cd "$ROOT"

dirs=(
  corpus/raw/ait_ads
  corpus/raw/guide
  corpus/raw/own_testbed
  corpus/splits
  corpus/annotation
  attack_kb
  pipeline/src/soctriage/corpus
  pipeline/src/soctriage/attack_kb
  pipeline/src/soctriage/retrieval
  pipeline/src/soctriage/inference
  pipeline/src/soctriage/strategies
  pipeline/src/soctriage/metrics
  pipeline/src/soctriage/privacy
  pipeline/src/soctriage/finetune
  pipeline/tests
  service/rust/src
  service/python
  lab/wazuh
  lab/suricata
  lab/attack
  configs
  results
  analysis/out
  paper
)

for d in "${dirs[@]}"; do
  mkdir -p "$d"
done

# .gitkeep only where the directory would otherwise be empty in a fresh clone.
keep=(
  corpus/splits
  corpus/annotation
  attack_kb
  pipeline/tests
  service/rust/src
  service/python
  lab/wazuh
  lab/suricata
  lab/attack
  results
  analysis/out
  paper
)
for d in "${keep[@]}"; do
  [ -e "$d/.gitkeep" ] || touch "$d/.gitkeep"
done

# corpus/raw/ is never committed (STRUCTURE.md section 5) - no .gitkeep there.

echo "Tree created under $(pwd)"

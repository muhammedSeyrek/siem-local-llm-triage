# Working conventions

Project: local-LLM + RAG triage of SIEM alerts. Read `STRUCTURE.md` first; it is a
frozen contract, not a suggestion.

## Commit messages

- Write them in **English**, always, regardless of the language of the conversation.
- Imperative mood, capitalised, no trailing period in the subject:
  `Add corpus normalizer for AIT-ADS alerts`, not `Added...` or `adding...`.
- Subject under 72 characters. Body optional; when present, explain *why*, not *what*.
- **No emoji** anywhere in the subject or body.
- **No AI attribution of any kind.** Do not append `Generated with Claude Code`,
  `Co-Authored-By: Claude`, any `Co-Authored-By` trailer for a tool, or any link,
  badge or footer naming an assistant. A commit is authored by the repository owner.
- Reference the contract when a change touches it, e.g.
  `Enforce config name template from STRUCTURE.md section 3`.

## No emoji, anywhere

Not in commit messages, code, comments, docstrings, documentation, log output,
figure labels, or CLI help text. This is a repository that accompanies a submitted
paper; the output has to read as research code.

## Language

- All repository artefacts are written in English: `README.md`, `PLAN.md`,
  `STRUCTURE.md`, annotation guidelines, `paper/*.md`, docstrings, comments.
- Conversation with the maintainer may be in Turkish. The files are not.

## Structure

- `STRUCTURE.md` is FROZEN. Adding files is free; moving or renaming directories,
  or altering the configuration and result naming templates, requires the procedure
  in section 8 and a dated entry in its change log.
- The three bindings that must never drift: configuration name -> result directory
  name -> `results/_manifest.jsonl` schema. They are implemented in
  `pipeline/src/soctriage/naming.py` and `pipeline/src/soctriage/manifest.py`, and
  locked by the tests in `pipeline/tests/`. If a change makes those tests fail, the
  change is wrong, not the tests.
- Language boundaries are set by section 7: no Rust in the research pipeline, no
  heavy Python dependencies in the deployment service.

## Never commit

`corpus/raw/`, model weights (`*.gguf`, `*.safetensors`), virtualenvs, or build
output. See `.gitignore`. Large generated artefacts go through git-lfs per
`.gitattributes`; `results/_manifest.jsonl` is deliberately excluded from lfs so it
stays diffable and readable on the GitHub web view.

## Provenance

`results/_manifest.jsonl` is append-only and cannot be back-filled. A run that was
not recorded with its model digest, corpus hash and git commit at the time it ran
cannot be tied to its inputs afterwards, and the reproducibility claim in the paper
rests on it. Never edit or regenerate past lines.

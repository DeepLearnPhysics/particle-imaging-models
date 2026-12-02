---
name: pimm-library
description: >-
  Reference for the pimm (particle imaging models) research library — how the
  codebase fits together and the conventions for extending it. Use when working
  in the particle-imaging-models repo: understanding the architecture, registries,
  or control flow; adding or modifying a model, dataset, transform, hook, loss, or
  config; loading/exporting checkpoints; configuring the training engine or
  distributed setup; launching runs with `pimm launch`/`pimm submit`; or using the
  shared utilities.
---

# pimm Library Reference

The canonical pimm library documentation lives at
**`.agents/skills/library/`** (relative to the repo root). This entry exists so
Claude Code auto-discovers the skill; the content is maintained there.

## How to use

1. Read the index first: **`.agents/skills/library/SKILL.md`** — it has the topic
   map and the shared conventions.
2. Then open the matching topic doc in `.agents/skills/library/`:
   - `architecture.md` — package map, abstractions, registries, control flow
   - `launching.md` — `pimm launch`/`pimm submit`, `train.sh`/`test.sh`, config paths
   - `training-engine.md` — trainer lifecycle, distributed, stateful dataloading, resume
   - `hooks-and-checkpointing.md` — hooks, checkpoint payloads/formats, DCP, eval hooks
   - `datasets.md` — datasets, readers, transforms, collation, modalities
   - `models-and-loading.md` — model registration, forward/loss contract, `pimm/export/`
   - `config-system.md` — Python config inheritance, CLI overrides, artifacts
   - `development.md` — installs, tests, docs, releases, contributor checks
   - `utilities.md` — registries, comm, logging, optimizers, schedulers, paths, events

Verify specifics against the live source — the docs track the code, but the code
is ground truth.

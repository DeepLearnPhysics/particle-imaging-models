---
name: pimm-library
description: Use for pimm work that needs repository-specific architecture, extension, training, or launch conventions.
---

# pimm Library Reference

pimm is a particle-imaging research library built on Pointcept.
Consult the relevant sections below when the task needs pimm's wiring or operational contracts.
Use the live source to resolve discrepancies with these references.

## Shared conventions

- Prefer existing extension points when they correctly express the change: configs, models, hooks, datasets, transforms, and losses.
  Make necessary framework changes within the user's authorized task scope and preserve explicit user restrictions.
- Keep Python configs declarative, without module imports.
  Put executable behavior in the appropriate implementation and select registered components from configs.
- Register new components through the relevant package `__init__.py` imports so they remain discoverable in a fresh process and after resume.
  Config-only import side effects do not reliably survive config serialization.

## Topic map

All paths are relative to this skill directory.
Read the sections that inform the current task.

| Task | Reference |
| --- | --- |
| Package map, registries, builders, and control flow | [architecture.md](architecture.md) |
| Local and Slurm execution, launch YAML, CLI flags, and shell entrypoints | [launching.md](launching.md) |
| Trainer lifecycle, distributed setup, stateful loading, AMP, and resume | [training-engine.md](training-engine.md) |
| Hooks, checkpoint formats, atomic saves, logging, and evaluation | [hooks-and-checkpointing.md](hooks-and-checkpointing.md) |
| Datasets, readers, transforms, collation, and modality contracts | [datasets.md](datasets.md) |
| Model registration, forward/loss contracts, and checkpoint export/loading | [models-and-loading.md](models-and-loading.md) |
| Config inheritance, overrides, serialization, and experiment variants | [config-system.md](config-system.md) |
| Installation, tests, docs, releases, and contributor checks | [development.md](development.md) |
| Shared registries, communication, optimizers, schedulers, paths, and events | [utilities.md](utilities.md) |

## Maintenance

Update the affected topic reference when its documented contract changes.
Keep detailed interface guidance in its topic reference; user-facing guides belong in `docs/`.

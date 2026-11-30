# ADR-0011: Project mission, license neutrality, independently releasable modules

- Status: Accepted
- Date: 2026-11-30
- Context source: user mission update

## Context

This is a long-term personal R&D project. It serves four purposes at once:

1. Building skills as an OCR / AI core engineer.
2. Researching our own Document AI algorithms and models.
3. Building open source and contributing back to existing ecosystems.
4. Keeping future commercialization possible (SDK, API, on-prem).

Earlier docs assumed a closed-source commercial product ("Proprietary"). Neither the final project license nor how much of the code will be made public has been decided.

## Decision

1. **The project license stays undecided.**
   - `pyproject.toml` and README say "not yet licensed", not "Proprietary".
   - Until a decision is made, no rights are granted. That is the default when no license is given.
2. **Dependency and borrowed-code rules work for every distribution option.**
   - These options must all stay possible: full open source under a permissive license, open core, a proprietary SDK, and selling model weights.
   - Therefore:
     - Runtime dependencies must remain compatible with permissive open-source distribution **and** with proprietary distribution. This is the existing policy: no copyleft or NC.
     - We do not copy code into this repository unless its license is compatible with both Apache-2.0 release and proprietary use. In practice that means MIT, BSD or Apache-2.0, with the attribution kept.
     - Reading GPL/AGPL implementations to understand them is allowed. Copying from them, or translating them line by line, is not.
     - Every borrowed snippet is recorded with its source and license in `docs/research/` or `licenses/`.
     - Training data and teacher models are checked for redistribution of the *resulting weights*, because selling weights is one of the options.
3. **The code is organized as independently releasable modules.**
   - These are logical boundaries now. They become separate packages only when there is a need.
   - The boundaries are listed in ARCHITECTURE.md §7.
   - Each module has a single responsibility, depends only on modules below it, and has its own tests. That way any module can be published, contributed upstream or kept private without untangling the others.
4. **Research documentation is part of "done".**
   - A core algorithm feature is complete only when all three exist:
     - the implementation and its tests
     - measured results
     - a research note in `docs/research/` that follows the template: principle, problems in existing techniques, alternatives, hypothesis, environment, results, failures, limits and next steps
   - The note is written so the developer can explain the technique without looking at the code.
5. **The priority order is updated.**
   1. OCR algorithms
   2. CV models
   3. Real training
   4. Inference and optimization
   5. C++ core
   6. Document structure
   7. Evaluation and reliability
   8. SDK and productization

   Phase 1 continues as planned. Its adapter work (PP-OCR postprocessing, CTC decoding) is now also the first OCR-core study.

## Consequences

- Two new research tracks are added to ROADMAP: OCR Core (R-OCR) and Native Runtime (R-NAT).
- **Native Runtime needs a C++ toolchain.** None is installed: there is no MSVC, CMake, Ninja, clang, gcc or nvcc. Installing one is a system-level change that requires approval.
- License-sensitive choices must state their impact on each distribution option.
  - For example, PaddleOCR-VL weights are Apache-2.0. That makes them redistributable inside an open-source release, but our own fine-tuned derivative still carries the Apache-2.0 NOTICE obligations.

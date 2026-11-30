# ADR-0003: Enforce license classification in code

- Status: Accepted (Phase 0) · Date: 2026-11-27

## Context

The spec requires that benchmark-only models stay separate from commercial deployment models. That separation has to hold both logically and physically.

Docs alone do not prevent someone from wiring a non-commercial model into the product.

## Decision

- Every adapter carries a `ModelCard` with these fields:
  - code license
  - weights license
  - base model and its license
  - verification date
  - `CommercialStatus`
- `AdapterRegistry(profile)` refuses to register an adapter whose status the profile does not allow:
  - The `product` profile accepts {allowed, conditional}.
  - The `benchmark` profile accepts {allowed, conditional, benchmark_only}.
  - `review` and `excluded` are never accepted.
- Physical separation is planned for Phase 1:
  - Benchmark-only adapters live outside the product package, in their own environment.
  - Product wheel builds exclude them.

## Consequences

- A license status change requires a code change to the `ModelCard`, which makes it reviewable.
- The gate does **not** replace legal review. It only prevents accidental use.

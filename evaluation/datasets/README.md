# Evaluation datasets

Dataset files are **not committed**. Each dataset gets `evaluation/datasets/<name>/manifest.json`, which holds:

- source URL
- license and its status (see docs/LICENSE_INVENTORY.md §E)
- version or revision
- split
- the list of document SHA-256 hashes

Training pipelines must check this hash list so that evaluation documents never end up in training data.

Planned for Phase 1 (sample sizes need approval first):

| name | status |
|---|---|
| kdoc_ocrbench_v2 | COND, CC BY 4.0 |
| doclaynet_test | ALLOW, CDLA-P-1.0 |
| pubtabnet_val | COND |
| internal_v0 | owned; KOGL type 1 public documents plus synthetic documents |
| omnidocbench, more | REVIEW: do not download until legal approves |

"""Write the DocOCR default-configuration freeze record (Stage E, before the Final Blind Test).

    .venv-ml\\Scripts\\python scripts/freeze_record.py --out evaluation/freeze/dococr_v0.2.0rc1.json

Records, for the default CPU and CUDA engines and for the v0.1-equivalent configuration
(EXP-004 v01_greedy): package version, git HEAD and dirty state, model file hashes, dictionary
hash, every config value and ``config_sha256``, preprocessing / postprocessing / decoding
descriptions and the actual execution providers. No document is read.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                          check=False).stdout.strip()


def describe(device: str, overrides: dict[str, Any]) -> dict[str, Any]:
    from document_intelligence.pipeline.dococr import DocOCRConfig, DocOCREngine

    eng = DocOCREngine(DocOCRConfig(device=device, **overrides))  # type: ignore[arg-type]
    eng.load()
    d = eng.describe()
    keep = ("det_model", "rec_model", "det_revision", "rec_revision", "device", "det_ep", "rec_ep",
            "det_limit", "db", "decoder", "rec_batch_size", "intra_op_threads", "cuda_tf32",
            "model_files", "dictionary", "rec_output", "precision", "config", "config_sha256",
            "preprocessing", "postprocessing", "cuda_provider_options", "rec_output_mode",
            "model_variants")
    return {k: d.get(k) for k in keep}


def main(argv: list[str] | None = None) -> int:
    import document_intelligence

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    v01 = {"space_bias_ko": 0.0, "space_bias_lat": 0.0}
    rec = {
        "kind": "DocOCR default-configuration freeze (Stage E, before opening the Final Blind)",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "package_version": document_intelligence.__version__,
        "git_parent": _git("rev-parse", "HEAD"),
        "git_dirty_files": [x for x in _git("status", "--porcelain", "--untracked-files=no")
                            .splitlines() if x],
        "adr": "ADR-0014 (EXP-004 V2' default); everything else as v0.1 (ADR-0012)",
        "default_cpu": describe("cpu", {}),
        "default_cuda": describe("cuda", {}),
        "v01_equivalent_cuda": describe("cuda", v01),
        "v01_equivalent_cpu": describe("cpu", v01),
        "rules": ["no default setting or algorithm change during Stage E; a needed change stops "
                  "the stage and the Final Blind is recorded as no longer blind",
                  "the Final Blind Test is opened once, with a logged unseal reason"],
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1, ensure_ascii=False, default=str) + "\n",
                   encoding="utf-8")
    print(json.dumps({k: rec[k][ "config_sha256"] if isinstance(rec[k], dict) and "config_sha256"
                      in rec[k] else None for k in rec if k.startswith(("default", "v01"))}))
    return 0


if __name__ == "__main__":
    sys.exit(main())

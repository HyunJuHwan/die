"""Dataset manifests: provenance, license, version, split and per-file hashes.

Manifests (small JSON) are committed under ``evaluation/datasets/<name>/manifest.json``.
Data files live outside git (``data/datasets/<name>/``) and are verified against the hashes.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from document_intelligence.evaluation.groundtruth import GTDocument

REPO_ROOT = Path(__file__).resolve().parents[3]
MANIFEST_DIR = REPO_ROOT / "evaluation" / "datasets"
DATA_DIR = REPO_ROOT / "data" / "datasets"


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ManifestEntry(_M):
    doc_id: str
    file: str  # relative to the dataset data dir
    sha256: str
    gt_file: str | None = None
    gt_sha256: str | None = None
    kind: str | None = None
    languages: list[str] = Field(default_factory=list)
    split: Literal["tuning", "eval", "calibration"]
    attribution: str | None = None  # per-file attribution (e.g. KOGL type 1)


class DatasetManifest(_M):
    name: str
    version: str
    synthetic: bool
    description: str
    source_url: str | None = None
    source_revision: str | None = None
    license: str
    license_status: Literal["allowed", "conditional", "review", "excluded", "internal"]
    usage: list[Literal["internal_eval", "tuning", "training"]]
    attribution: str | None = None
    copyright_notice: str | None = None
    notes: str = ""
    entries: list[ManifestEntry] = Field(default_factory=list)

    def split(self, split: str) -> list[ManifestEntry]:
        return [e for e in self.entries if e.split == split]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(name: str, manifest_dir: Path = MANIFEST_DIR) -> DatasetManifest:
    return DatasetManifest.model_validate_json(
        (manifest_dir / name / "manifest.json").read_text(encoding="utf-8"))


def save_manifest(m: DatasetManifest, manifest_dir: Path = MANIFEST_DIR) -> Path:
    p = manifest_dir / m.name / "manifest.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(m.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return p


def verify_files(m: DatasetManifest, data_dir: Path) -> list[str]:
    problems = []
    for e in m.entries:
        for rel, expected in ((e.file, e.sha256), (e.gt_file, e.gt_sha256)):
            if rel is None:
                continue
            p = data_dir / rel
            if not p.is_file():
                problems.append(f"missing {rel}")
            elif expected and sha256_file(p) != expected:
                problems.append(f"hash mismatch {rel}")
    return problems


def load_gt(m: DatasetManifest, entry: ManifestEntry, data_dir: Path) -> GTDocument | None:
    if entry.gt_file is None:
        return None
    return GTDocument.model_validate_json((data_dir / entry.gt_file).read_text(encoding="utf-8"))


def build_smoke(out_dir: Path, font_dir: Path, seeds_per_kind: int = 2,
                kinds: list[str] | None = None, seeds: list[int] | None = None,
                name: str = "smoke", split: str | None = None) -> DatasetManifest:
    """Generate the synthetic smoke set. Seed 0 of each kind -> 'tuning', others -> 'eval'.

    ``seeds`` / ``name`` / ``split`` generate an additional set from other seeds (EXP-010
    ``smoke_calib``: seeds 2-5, split 'calibration'); seeds 0 and 1 belong to ``smoke``."""
    from document_intelligence.evaluation.synth.generator import (
        GENERATOR,
        KINDS,
        generate,
        register_fonts,
    )

    register_fonts(font_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for kind in kinds or list(KINDS):
        for seed in (seeds if seeds is not None else range(seeds_per_kind)):
            sp = split or ("tuning" if seed == 0 else "eval")
            pdf, gt = generate(kind, seed, sp)
            pdf_p = out_dir / f"{gt.doc_id}.pdf"
            gt_p = out_dir / f"{gt.doc_id}.gt.json"
            pdf_p.write_bytes(pdf)
            gt_p.write_text(json.dumps(gt.model_dump(mode="json"), ensure_ascii=False, indent=1),
                            encoding="utf-8")
            entries.append(ManifestEntry(
                doc_id=gt.doc_id, file=pdf_p.name, sha256=sha256_file(pdf_p),
                gt_file=gt_p.name, gt_sha256=sha256_file(gt_p), kind=kind,
                languages=gt.languages, split=sp))  # type: ignore[arg-type,unused-ignore]
    return DatasetManifest(
        name=name, version="0.1.0", synthetic=True,
        description="SYNTHETIC functional smoke set (generated). Not representative of real "
                    "documents; never report results on it as real-document performance.",
        license="internal (generated); fonts: NanumGothic, SIL OFL 1.1",
        license_status="internal", usage=["internal_eval", "tuning"],
        attribution="NanumGothic font (c) NAVER Corporation, SIL Open Font License 1.1",
        notes=(f"generator={GENERATOR}; seeds={sorted(seeds)}" if seeds is not None
               else f"generator={GENERATOR}; seeds_per_kind={seeds_per_kind}"),
        entries=entries,
    )

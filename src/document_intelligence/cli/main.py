"""`docintel` CLI.

Only implemented commands are registered. Commands that need the ML environment
(``doctor`` GPU checks, model adapters) report ``skip`` when run from the core env.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from document_intelligence import __version__
from document_intelligence.schemas import SCHEMA_VERSION, Document

DEFAULT_CATALOG = Path(os.environ.get("DOCINTEL_MODEL_CONFIGS", "configs/models"))


def _print(obj: object) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2, default=str))


def _cmd_version(_: argparse.Namespace) -> int:
    _print({"engine": __version__, "udr_schema": SCHEMA_VERSION})
    return 0


def _cmd_schema(args: argparse.Namespace) -> int:
    schema = json.dumps(Document.model_json_schema(), indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(schema, encoding="utf-8")
    else:
        print(schema)
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    from document_intelligence.core.ingest.guard import inspect_file

    f = inspect_file(args.file)
    out: dict[str, object] = {"media_type": f.media_type, "size_bytes": f.size_bytes,
                              "sha256": f.sha256}
    if f.media_type == "application/pdf" and not args.no_analyze:
        from document_intelligence.adapters.native.pdfium_reader import analyze_pdf

        out["pages"] = [a.model_dump(mode="json") for a in analyze_pdf(f.path)]
    _print(out)
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    from document_intelligence.runtime.doctor import run_doctor

    checks = run_doctor(args.device)
    if args.json:
        from document_intelligence.runtime.doctor import as_dicts

        _print(as_dicts(checks))
    else:
        for c in checks:
            print(f"[{c.status:4}] {c.name:12} {c.detail}")
    failed = [c for c in checks if c.status == "fail"]
    return 1 if failed else 0


def _cmd_models_list(args: argparse.Namespace) -> int:
    from document_intelligence.core.model_registry import (
        DeploymentProfile,
        ModelCatalog,
        evaluate_gate,
    )

    cat = ModelCatalog.from_dir(Path(args.catalog))
    rows = []
    for r in cat.all():
        b = evaluate_gate(r, DeploymentProfile.BENCHMARK)
        p = evaluate_gate(r, DeploymentProfile.PRODUCT)
        rows.append({
            "model_id": r.model_id, "tasks": r.capability.tasks,
            "scripts": r.capability.supported_scripts,
            "validated_languages": sorted(r.capability.validated_languages),
            "status": r.license.commercial_status.value,
            "license_verification": r.license.risk.license_verification,
            "benchmark": b.allowed, "product": p.allowed,
            "product_blockers": p.reasons,
        })
    if args.json:
        _print(rows)
    else:
        for row in rows:
            print(f"{row['model_id']:38} {row['status']:9} verif={row['license_verification']:9}"
                  f" bench={'Y' if row['benchmark'] else 'N'} "
                  f"product={'Y' if row['product'] else 'N'}  "
                  f"validated={row['validated_languages'] or '-'}")
    return 0


def _cmd_license_audit(args: argparse.Namespace) -> int:
    from document_intelligence.devtools.license_audit import main as audit

    return audit(["--allow-unknown"] if args.allow_unknown else [])


def _cmd_eval_text(args: argparse.Namespace) -> int:
    from document_intelligence.evaluation.metrics.text import TextNormalization, cer, wer

    ref = Path(args.ref).read_text(encoding="utf-8")
    hyp = Path(args.hyp).read_text(encoding="utf-8")
    norm = TextNormalization()
    c, cj, w = cer(ref, hyp, norm), cer(ref, hyp, norm, unit="jamo"), wer(ref, hyp, norm)
    _print({"normalization": "NFC+collapse_ws", "cer": c.rate, "cer_jamo": cj.rate,
            "wer": w.rate, "ref_chars": c.reference_length, "ref_words": w.reference_length})
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="docintel", description="Document Intelligence Engine")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("version", help="engine and schema versions").set_defaults(func=_cmd_version)

    s = sub.add_parser("schema", help="print UDR JSON Schema")
    s.add_argument("--out")
    s.set_defaults(func=_cmd_schema)

    i = sub.add_parser("inspect", help="validate an input file and analyze PDF pages")
    i.add_argument("file")
    i.add_argument("--no-analyze", action="store_true")
    i.set_defaults(func=_cmd_inspect)

    d = sub.add_parser("doctor", help="verify runtimes by running real smoke inferences")
    d.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    d.add_argument("--json", action="store_true")
    d.set_defaults(func=_cmd_doctor)

    m = sub.add_parser("models", help="model catalog")
    msub = m.add_subparsers(dest="models_cmd", required=True)
    ml = msub.add_parser("list", help="list models with license-gate decisions")
    ml.add_argument("--catalog", default=str(DEFAULT_CATALOG))
    ml.add_argument("--json", action="store_true")
    ml.set_defaults(func=_cmd_models_list)

    lic = sub.add_parser("license", help="license tooling")
    lsub = lic.add_subparsers(dest="license_cmd", required=True)
    la = lsub.add_parser("audit", help="scan installed distributions' license metadata")
    la.add_argument("--allow-unknown", action="store_true")
    la.set_defaults(func=_cmd_license_audit)

    e = sub.add_parser("eval-text", help="CER/WER between two UTF-8 text files")
    e.add_argument("--ref", required=True)
    e.add_argument("--hyp", required=True)
    e.set_defaults(func=_cmd_eval_text)

    _register_extra(sub)
    return p


def _register_extra(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Commands implemented in later milestones register here (parse/benchmark/regression)."""
    from document_intelligence.cli import extra

    extra.register(sub)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

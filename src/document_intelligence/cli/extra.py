"""CLI: parse, dataset, benchmark, regression."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _cmd_parse(args: argparse.Namespace) -> int:
    from document_intelligence.core.ingest.guard import inspect_file
    from document_intelligence.exporters.basic import to_json, to_markdown, to_text
    from document_intelligence.pipeline.native import parse_native
    from document_intelligence.runtime.isolation import run_isolated

    info = inspect_file(args.file)
    if info.media_type != "application/pdf":
        print("error: only PDF input is supported by the current pipeline (native fast path). "
              "Image input requires an OCR adapter (Milestone 4).", file=sys.stderr)
        return 2
    if args.device == "cuda":
        print("note: the native path runs on CPU; --device cuda has no effect yet.",
              file=sys.stderr)
    langs = args.languages.split(",") if args.languages else None
    doc = run_isolated(parse_native, str(info.path), languages=langs, timeout=args.timeout)
    pending = sorted({x for p in doc.pages for x in p.analysis.get("pending", [])})
    if "vision_pending" in pending:
        print("warning: some pages/regions need OCR/VLM (not configured yet); their image "
              "content is not extracted.", file=sys.stderr)
    if "layout_pending" in pending:
        print("warning: some pages need layout detection (not configured yet); text is from "
              "the native layer but structure (tables, columns) is not reconstructed.",
              file=sys.stderr)
    out = {"json": to_json, "markdown": to_markdown, "text": to_text}[args.format](doc)
    if args.out:
        Path(args.out).write_text(out, encoding="utf-8")
    else:
        sys.stdout.write(out)
    return 0


def _cmd_dataset_build_smoke(args: argparse.Namespace) -> int:
    from document_intelligence.evaluation.datasets import DATA_DIR, build_smoke, save_manifest

    if args.calib:  # EXP-010 calibration-fit set: new seeds, separate dataset
        m = build_smoke(DATA_DIR / "smoke_calib", Path(args.fonts), seeds=[2, 3, 4, 5],
                        name="smoke_calib", split="calibration")
        print(f"{len(m.entries)} documents -> {DATA_DIR / 'smoke_calib'}; manifest "
              f"{save_manifest(m)}")
        return 0
    m = build_smoke(DATA_DIR / "smoke", Path(args.fonts), seeds_per_kind=args.seeds)
    print(f"{len(m.entries)} documents -> {DATA_DIR / 'smoke'}; manifest {save_manifest(m)}")
    return 0


def _cmd_dataset_verify(args: argparse.Namespace) -> int:
    from document_intelligence.evaluation.datasets import DATA_DIR, load_manifest, verify_files

    m = load_manifest(args.name)
    problems = verify_files(m, DATA_DIR / args.name)
    for p in problems:
        print("PROBLEM:", p)
    print(f"{args.name}: {len(m.entries)} entries, {len(problems)} problem(s)")
    return 1 if problems else 0


def _cmd_benchmark_run(args: argparse.Namespace) -> int:
    from document_intelligence.evaluation.benchmark import SYSTEMS, run_benchmark

    names = args.systems.split(",")
    unknown = [n for n in names if n not in SYSTEMS]
    if unknown:
        print(f"error: unknown/unimplemented systems {unknown}; available: {sorted(SYSTEMS)}",
              file=sys.stderr)
        return 2
    out = run_benchmark(args.dataset, names, split=None if args.split == "all" else args.split,
                        repeat=args.repeat, cold_start=not args.no_cold_start)
    print(f"run saved: {out}")
    return 0


def _cmd_benchmark_report(args: argparse.Namespace) -> int:
    from document_intelligence.evaluation.report import render_markdown, resolve_run

    run = resolve_run(args.run)
    md = render_markdown(run)
    target = Path(args.out) if args.out else run.parents[1] / f"{run.name}.md"
    target.write_text(md, encoding="utf-8")
    print(f"report: {target}")
    return 0


def _cmd_regression(args: argparse.Namespace) -> int:
    from document_intelligence.evaluation.report import GateConfig, regression_check, resolve_run

    res = regression_check(resolve_run(args.base), resolve_run(args.head),
                           GateConfig(accuracy_tolerance=args.tolerance))
    print(json.dumps({"passed": res.passed, "problems": res.problems, "notes": res.notes},
                     ensure_ascii=False, indent=2))
    return 0 if res.passed else 1


def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    from document_intelligence.cli import ocr

    ocr.register(sub)
    p = sub.add_parser("parse", help="parse a PDF (current scope: native fast path only)")
    p.add_argument("file")
    p.add_argument("--format", choices=["json", "markdown", "text"], default="json")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--languages", help="comma-separated BCP-47 hints, e.g. ko,en")
    p.add_argument("--out")
    p.add_argument("--timeout", type=float, default=300)
    p.set_defaults(func=_cmd_parse)

    d = sub.add_parser("dataset", help="evaluation datasets")
    dsub = d.add_subparsers(dest="dataset_cmd", required=True)
    b = dsub.add_parser("build-smoke", help="generate the SYNTHETIC smoke dataset")
    b.add_argument("--fonts", default="data/assets/fonts")
    b.add_argument("--seeds", type=int, default=2)
    b.add_argument("--calib", action="store_true",
                   help="EXP-010: build smoke_calib from seeds 2-5 (calibration fit set)")
    b.set_defaults(func=_cmd_dataset_build_smoke)
    v = dsub.add_parser("verify", help="verify dataset files against manifest hashes")
    v.add_argument("name")
    v.set_defaults(func=_cmd_dataset_verify)

    bm = sub.add_parser("benchmark", help="benchmark harness")
    bsub = bm.add_subparsers(dest="bench_cmd", required=True)
    r = bsub.add_parser("run")
    r.add_argument("--dataset", default="smoke")
    r.add_argument("--systems", "--models", dest="systems", default="native")
    r.add_argument("--split", choices=["eval", "tuning", "all"], default="eval")
    r.add_argument("--repeat", type=int, default=3)
    r.add_argument("--no-cold-start", action="store_true")
    r.set_defaults(func=_cmd_benchmark_run)
    rp = bsub.add_parser("report")
    rp.add_argument("--run", default="latest")
    rp.add_argument("--out")
    rp.set_defaults(func=_cmd_benchmark_report)

    rg = sub.add_parser("regression", help="regression gate")
    rgsub = rg.add_subparsers(dest="reg_cmd", required=True)
    c = rgsub.add_parser("check")
    c.add_argument("--base", required=True)
    c.add_argument("--head", default="latest")
    c.add_argument("--tolerance", type=float, default=0.005)
    c.set_defaults(func=_cmd_regression)

    ex = sub.add_parser("exp", help="experiment registry (experiments/registry.yaml, ML env)")
    ex.add_argument("action", choices=["validate", "list"])
    ex.set_defaults(func=_cmd_exp)


def _cmd_exp(args: argparse.Namespace) -> int:
    from document_intelligence.evaluation.experiments import load_registry, table, validate

    reg = load_registry()
    if args.action == "list":
        sys.stdout.write(table(reg))
        return 0
    problems = validate(reg)
    for p in problems:
        print(p)
    print(f"{len(reg.get('experiments', []))} experiments, {len(problems)} problem(s)")
    return 1 if problems else 0

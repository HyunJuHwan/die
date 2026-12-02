"""`docintel ocr ...` — DocOCR v0.1 commands (ML environment).

    docintel ocr run FILE [--device cpu|cuda] [--rec ko|en] [--format text|json|udr]
                          [--debug-dir DIR] [--gt-sample DATASET:ID]
    docintel ocr inspect-models            tensor shapes, opsets, dictionary, decoder type
    docintel ocr dataset build --name smoke|doclaynet_en|kdoc_ko|all
    docintel ocr bench --datasets ... --systems ... [--repeat 3] [--limit N]
    docintel ocr report RUN_DIR [--out FILE]
    docintel ocr profile [--out FILE]
    docintel ocr parity [--out FILE]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from document_intelligence.evaluation.metrics.ocr import GTLineBox


def _cmd_run(args: argparse.Namespace) -> int:
    from document_intelligence.pipeline.dococr import (
        REC_MODELS,
        DocOCRConfig,
        DocOCREngine,
        build_document,
        load_pages,
    )

    cfg = DocOCRConfig(device=args.device, rec_model_id=REC_MODELS[args.rec],
                       decoder=args.decoder, det_limit_type=args.det_limit_type,
                       det_limit_side_len=args.det_limit_side_len)
    eng = DocOCREngine(cfg)
    eng.load()
    path = Path(args.file)
    pages = load_pages(path, dpi=args.dpi)
    results = []
    for i, (img, _) in enumerate(pages):
        res = eng.ocr_image(img, debug=bool(args.debug_dir))
        results.append(res)
        if args.debug_dir:
            from document_intelligence.devtools.ocr_debug import save_debug_bundle

            gt = None
            if args.gt_sample:
                gt = _gt_for(args.gt_sample)
            save_debug_bundle(Path(args.debug_dir) / f"page{i:03d}", img, res, gt)
    if args.format == "text":
        sys.stdout.write("\n\n".join(r.text for r in results) + "\n")
    elif args.format == "json":
        print(json.dumps({"engine": eng.describe(), "pages": [{
            "size": [r.width, r.height], "timings_ms": r.timings_ms,
            "lines": [{"quad": ln.quad.round(1).tolist(), "text": ln.text,
                       "det_score": round(ln.det_score, 4), "rec_score": round(ln.rec_score, 4)}
                      for ln in r.lines]} for r in results]}, ensure_ascii=False, indent=1))
    else:
        from document_intelligence.core.ingest.guard import inspect_file

        info = inspect_file(path)
        doc = build_document(results, sha256=info.sha256, media_type=info.media_type,
                             size_bytes=info.size_bytes, page_sizes_pt=[s for _, s in pages],
                             engine=eng)
        print(doc.model_dump_json(indent=1))
    return 0


def _gt_for(spec: str) -> list[GTLineBox]:
    from document_intelligence.evaluation.ocr_data import load_samples
    from document_intelligence.evaluation.ocr_profiles import assert_not_sealed

    ds, sid = spec.split(":", 1)
    assert_not_sealed(ds, sid)  # the Final Blind Test GT is never shown (review C1)
    s = next(x for x in load_samples(ds) if x.id == sid)
    from document_intelligence.evaluation.metrics.ocr import GTLineBox

    return [GTLineBox(g["quad"], g["text"], g.get("axis_aligned", True)) for g in
            (s.gt_lines or [])]


def _cmd_inspect(args: argparse.Namespace) -> int:
    from document_intelligence.adapters.ocr.ppocr_onnx import PPOCRDetector, PPOCRRecognizer

    out = []
    det = PPOCRDetector(device="cpu")
    det.load()
    out.append({"model": det.model_id, "revision": det.record.revision,
                "io": _io(det.io), "db_params": vars(det.params),
                "normalize": {"mean": det.mean, "std": det.std, "scale": det.scale}})
    for mid in ("ppocr.v5.korean_mobile_rec", "ppocr.v5.en_mobile_rec"):
        rec = PPOCRRecognizer(mid, device="cpu")
        rec.load()
        out.append({"model": mid, "revision": rec.record.revision, "io": _io(rec.io),
                    "info": vars(rec.info) if rec.info else None})
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))
    return 0


def _io(io: object) -> object:
    return {"inputs": [vars(t) for t in io.inputs],  # type: ignore[attr-defined]
            "outputs": [vars(t) for t in io.outputs]}  # type: ignore[attr-defined]


def _cmd_dataset(args: argparse.Namespace) -> int:
    from document_intelligence.evaluation.ocr_data import BUILDERS, dataset_card

    names = list(BUILDERS) if args.name == "all" else [args.name]
    for n in names:
        BUILDERS[n](args.dpi)
        print(json.dumps(dataset_card(n), ensure_ascii=False))
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    from document_intelligence.evaluation.ocr_bench import run_ocr_benchmark

    out = run_ocr_benchmark(args.datasets.split(","), args.systems.split(","),
                            repeat=args.repeat, limit=args.limit,
                            log=lambda m: print(m, file=sys.stderr), profile=args.profile,
                            protocol=args.protocol, use_cache=args.cache,
                            resume=Path(args.resume) if args.resume else None,
                            purpose=args.purpose, unseal_blind=args.unseal_blind,
                            lock=not args.no_lock)
    print(out)
    return 0


def _cmd_profiles(args: argparse.Namespace) -> int:
    from document_intelligence.evaluation import ocr_profiles as op

    if args.action == "build":
        print(json.dumps(op.write_all(), indent=1))
        return 0
    bad = 0
    for name in args.names.split(","):
        try:
            data = op.load_profile(name)
            print(json.dumps({"profile": name, "ok": True,
                              "pages": sum(len(v) for v in data.values())}))
        except (op.ProfileIntegrityError, FileNotFoundError) as e:
            bad += 1
            print(json.dumps({"profile": name, "ok": False, "error": str(e)}))
    sp = json.loads(op.SPLITS_FILE.read_text(encoding="utf-8"))
    rep = op.leakage_report(sp["entries"])
    drift = op.group_drift(sp["entries"])  # committed groups vs current normalisation (M7)
    print(json.dumps({"leakage_violations": rep["violations"], "group_drift": len(drift),
                      "group_drift_examples": drift[:5]}))
    return 1 if bad or rep["violations"] or drift else 0


def _cmd_compare(args: argparse.Namespace) -> int:
    from document_intelligence.evaluation.ocr_compare import compare

    for m in args.metric.split(","):
        print(json.dumps(compare(args.a, args.b, args.dataset, m, args.profile,
                                 unseal_reason=args.unseal_blind,
                                 n_boot=args.n_boot, seed=args.seed), ensure_ascii=False))
    return 0


def _cmd_receval(args: argparse.Namespace) -> int:
    from document_intelligence.evaluation import ocr_profiles as op
    from document_intelligence.evaluation.measure_lock import measurement_lock
    from document_intelligence.evaluation.ocr_recog_eval import evaluate

    if args.profile in op.SEALED_PROFILES:
        raise SystemExit("blind profile is sealed")
    data = op.load_profile(args.profile)
    if args.datasets:
        data = {d: v for d, v in data.items() if d in args.datasets.split(",")}
    if args.profile in op.LOGGED_PROFILES:
        if not args.purpose:
            raise SystemExit("--purpose is required for this profile (access is logged)")
        op.log_heldout_access(args.profile, "receval", args.purpose, ["receval"])
    cfg = None
    if args.config:
        from document_intelligence.evaluation.ocr_bench import load_experiment_config

        cfg = load_experiment_config(args.config)
    with measurement_lock(f"ocr receval {args.profile}"):
        out = evaluate(data, op.profile_groups(args.profile), device=args.device,
                       jitter=args.jitter, rec_batch_size=args.rec_batch,
                       log=lambda m: print(m, file=sys.stderr), config=cfg,
                       config_name=args.config)
    print(out)
    return 0


def _cmd_crop_parity(args: argparse.Namespace) -> int:
    from document_intelligence.evaluation.crop_parity import run_crop_parity, verify_golden
    from document_intelligence.evaluation.measure_lock import measurement_lock

    with measurement_lock("ocr crop-parity"):
        if args.verify:
            res = verify_golden(args.tag)
        else:
            res = run_crop_parity(args.pages, args.tag, log=lambda m: print(m, file=sys.stderr))
    text = json.dumps(res, ensure_ascii=False, indent=1, default=str)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(json.dumps(res, ensure_ascii=True, indent=1, default=str))  # cp949 console
    return 0


def _cmd_lock(args: argparse.Namespace) -> int:
    from document_intelligence.evaluation.measure_lock import status

    print(json.dumps(status(), ensure_ascii=False))
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    from document_intelligence.evaluation.ocr_report import render_report

    md = render_report(*[Path(x) for x in args.run_dir])
    if args.out:
        Path(args.out).write_text(md, encoding="utf-8")
    else:
        sys.stdout.write(md)
    return 0


def _cmd_rescore(args: argparse.Namespace) -> int:
    from document_intelligence.evaluation.ocr_bench import rescore_protocol, rescore_run

    for d in args.run_dir:
        if args.protocol:  # additive: original files are not modified
            print(json.dumps({"run": Path(d).name, "protocol": args.protocol,
                              **rescore_protocol(Path(d), args.protocol,
                                                 allow_mismatch=args.allow_mismatch)}))
        elif args.reason:
            print(json.dumps({"run": Path(d).name, **rescore_run(Path(d), args.reason)}))
        else:
            raise SystemExit("--reason or --protocol is required")
    return 0


def _cmd_profile(args: argparse.Namespace) -> int:
    from document_intelligence.evaluation.measure_lock import measurement_lock
    from document_intelligence.evaluation.ocr_profile import run_profile

    with measurement_lock("ocr profile"):
        res = run_profile(pages=args.pages, log=lambda m: print(m, file=sys.stderr))
    text = json.dumps(res, ensure_ascii=False, indent=1, default=str)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


def _cmd_coldstart(args: argparse.Namespace) -> int:
    from document_intelligence.evaluation.ocr_coldstart import run_coldstart

    res = run_coldstart(Path(args.image), args.systems.split(","), repeat=args.repeat)
    text = json.dumps(res, ensure_ascii=False, indent=1)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


def _cmd_parity(args: argparse.Namespace) -> int:
    from document_intelligence.evaluation.ocr_parity import run_parity

    res = run_parity(pages_per_dataset=args.pages)
    text = json.dumps(res, ensure_ascii=False, indent=1)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    o = sub.add_parser("ocr", help="DocOCR v0.1: ONNX detection + recognition (ML env)")
    osub = o.add_subparsers(dest="ocr_cmd", required=True)

    r = osub.add_parser("run", help="OCR an image or PDF")
    r.add_argument("file")
    r.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    r.add_argument("--rec", choices=["ko", "en"], default="ko")
    r.add_argument("--decoder", choices=["greedy", "beam"], default="greedy")
    r.add_argument("--det-limit-type", choices=["min", "max", "resize_long"], default="min")
    r.add_argument("--det-limit-side-len", type=int, default=64)
    r.add_argument("--dpi", type=float, default=200.0)
    r.add_argument("--format", choices=["text", "json", "udr"], default="text")
    r.add_argument("--debug-dir")
    r.add_argument("--gt-sample", help="DATASET:ID of an OCR eval sample for 08_gt_compare")
    r.set_defaults(func=_cmd_run)

    i = osub.add_parser("inspect-models", help="tensor/dictionary analysis of the models")
    i.set_defaults(func=_cmd_inspect)

    d = osub.add_parser("dataset", help="OCR evaluation sets")
    dsub = d.add_subparsers(dest="ocr_dataset_cmd", required=True)
    b = dsub.add_parser("build")
    b.add_argument("--name", choices=["smoke", "smoke_calib", "doclaynet_en", "kdoc_ko",
                                      "kdoc_ko_v02", "doclaynet_en_v02", "all"], default="all")
    b.add_argument("--dpi", type=float, default=200.0)
    b.set_defaults(func=_cmd_dataset)

    be = osub.add_parser("bench", help="accuracy + latency + resources on OCR eval sets")
    be.add_argument("--datasets", default="smoke,doclaynet_en,kdoc_ko")
    be.add_argument("--systems", default="dococr-cpu,dococr-cuda")
    be.add_argument("--repeat", type=int, default=3)
    be.add_argument("--limit", type=int)
    be.add_argument("--profile", help="fixed page list (evaluation/profiles/<name>.json)")
    be.add_argument("--protocol", choices=["v0.1", "v0.2"], default="v0.2")
    be.add_argument("--cache", action="store_true",
                    help="serve DocOCR pages from the prediction cache (accuracy only)")
    be.add_argument("--resume", help="continue an interrupted run directory")
    be.add_argument("--purpose", help="required for validation/blind (logged)")
    be.add_argument("--unseal-blind", help="reason; only after all defaults are frozen")
    be.add_argument("--no-lock", action="store_true", help="do not take the measurement lock")
    be.set_defaults(func=_cmd_bench)

    pr = osub.add_parser("profiles", help="evaluation profiles and data roles (v0.2)")
    pr.add_argument("action", choices=["build", "check"])
    pr.add_argument("--names", default="legacy_full,dev,smoke,tuning,calibration,validation,"
                                       "blind")
    pr.set_defaults(func=_cmd_profiles)

    cp = osub.add_parser("compare", help="paired document-group bootstrap of two systems")
    cp.add_argument("--a", required=True, help="<run dir>:<system> (baseline)")
    cp.add_argument("--b", required=True, help="<run dir>:<system> (candidate)")
    cp.add_argument("--dataset", required=True)
    cp.add_argument("--metric", required=True, help="comma list, see ocr_compare.METRICS")
    cp.add_argument("--profile", default="legacy_full", help="source of document groups")
    cp.add_argument("--n-boot", type=int, default=10_000)
    cp.add_argument("--seed", type=int, default=20261201)
    cp.add_argument("--unseal-blind", help="reason; include Final Blind rows (final report only)")
    cp.set_defaults(func=_cmd_compare)

    re_ = osub.add_parser("receval", help="recognition-only eval on GT crops (+ jitter)")
    re_.add_argument("--profile", default="legacy_full")
    re_.add_argument("--datasets", help="comma list (default: all with line boxes)")
    re_.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    re_.add_argument("--jitter", type=int, default=0, help="px; 0 = no jitter")
    re_.add_argument("--rec-batch", type=int, default=1)
    re_.add_argument("--purpose")
    re_.add_argument("--config",
                     help="<EXP-id>/<config> from experiments/ (DocOCRConfig overrides)")
    re_.set_defaults(func=_cmd_receval)

    cpp = osub.add_parser("crop-parity",
                          help="EXP-003-A stage-wise crop parity vs PaddleX + Golden Artifacts")
    cpp.add_argument("--pages", type=int, default=3, help="pages per legacy dataset")
    cpp.add_argument("--tag", default="v02-exp003a")
    cpp.add_argument("--verify", action="store_true", help="re-check the stored golden pages")
    cpp.add_argument("--out")
    cpp.set_defaults(func=_cmd_crop_parity)

    lk = osub.add_parser("lock-status", help="measurement lock state")
    lk.set_defaults(func=_cmd_lock)

    rp = osub.add_parser("report", help="markdown report for an `ocr bench` run")
    rp.add_argument("run_dir", nargs="+")
    rp.add_argument("--out")
    rp.set_defaults(func=_cmd_report)

    rs = osub.add_parser("rescore", help="recompute metrics of finished runs (no inference)")
    rs.add_argument("run_dir", nargs="+")
    rs.add_argument("--reason", help="required when correcting a metric (in-place rescore)")
    rs.add_argument("--allow-mismatch", action="store_true",
                    help="write even if stored v0.1 metrics change (mismatches recorded)")
    rs.add_argument("--protocol", choices=["v0.1", "v0.2"],
                    help="score under this protocol into pages/summary.<protocol>.* "
                         "(originals untouched)")
    rs.set_defaults(func=_cmd_rescore)

    pf = osub.add_parser("profile", help="stage / runtime profiling experiments")
    pf.add_argument("--pages", type=int, default=6)
    pf.add_argument("--out")
    pf.set_defaults(func=_cmd_profile)

    cs = osub.add_parser("coldstart", help="fresh-process cold start per system")
    cs.add_argument("--image", required=True)
    cs.add_argument("--systems", default="dococr-cpu,dococr-cuda,paddleocr-ref-cpu")
    cs.add_argument("--repeat", type=int, default=3)
    cs.add_argument("--out")
    cs.set_defaults(func=_cmd_coldstart)

    pa = osub.add_parser("parity", help="component parity vs official PaddleX (.venv-ref)")
    pa.add_argument("--pages", type=int, default=3)
    pa.add_argument("--out")
    pa.set_defaults(func=_cmd_parity)

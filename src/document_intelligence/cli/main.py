"""`docintel` CLI (Phase 0: version, schema, inspect, eval-text)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from document_intelligence import __version__
from document_intelligence.core.ingest.guard import inspect_file
from document_intelligence.evaluation.metrics.text import TextNormalization, cer, wer
from document_intelligence.schemas import SCHEMA_VERSION, Document


def _cmd_version(_: argparse.Namespace) -> int:
    print(json.dumps({"engine": __version__, "udr_schema": SCHEMA_VERSION}))
    return 0


def _cmd_schema(args: argparse.Namespace) -> int:
    schema = json.dumps(Document.model_json_schema(), indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(schema, encoding="utf-8")
    else:
        print(schema)
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    f = inspect_file(args.file)
    print(json.dumps({"media_type": f.media_type, "size_bytes": f.size_bytes, "sha256": f.sha256}))
    return 0


def _cmd_eval_text(args: argparse.Namespace) -> int:
    ref = Path(args.ref).read_text(encoding="utf-8")
    hyp = Path(args.hyp).read_text(encoding="utf-8")
    norm = TextNormalization()
    c, cj, w = cer(ref, hyp, norm), cer(ref, hyp, norm, unit="jamo"), wer(ref, hyp, norm)
    print(json.dumps({
        "normalization": "NFC+collapse_ws",
        "cer": c.rate, "cer_jamo": cj.rate, "wer": w.rate,
        "ref_chars": c.reference_length, "ref_words": w.reference_length,
    }))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="docintel", description="Document Intelligence Engine")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("version", help="print engine and schema versions").set_defaults(
        func=_cmd_version)
    s = sub.add_parser("schema", help="print UDR JSON Schema")
    s.add_argument("--out", help="write to file instead of stdout")
    s.set_defaults(func=_cmd_schema)
    i = sub.add_parser("inspect", help="validate an input file (size, signature, sha256)")
    i.add_argument("file")
    i.set_defaults(func=_cmd_inspect)
    e = sub.add_parser("eval-text", help="CER/WER between two UTF-8 text files")
    e.add_argument("--ref", required=True)
    e.add_argument("--hyp", required=True)
    e.set_defaults(func=_cmd_eval_text)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

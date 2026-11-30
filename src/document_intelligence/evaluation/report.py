"""Markdown report and regression gate over benchmark summaries."""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from document_intelligence.evaluation.datasets import REPO_ROOT

RAW_ROOT = REPO_ROOT / "evaluation" / "reports" / "raw"


def resolve_run(run: str | None, root: Path = RAW_ROOT) -> Path:
    if run and Path(run).is_dir():
        return Path(run)
    runs = sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
    if not runs:
        raise FileNotFoundError("no benchmark runs found")
    if run in (None, "latest"):
        return runs[-1]
    match = [p for p in runs if p.name == run]
    if not match:
        raise FileNotFoundError(f"run {run} not found")
    return match[0]


def _f(v: Any, pct: bool = False, nd: int = 3) -> str:
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v * 100:.1f}%" if pct else f"{v:.{nd}f}"
    return str(v)


def render_markdown(run_dir: Path) -> str:
    meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    summ = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    env = meta["environment"]
    gpu = env.get("gpu", {})
    lines = [f"# Benchmark report `{meta['run_id']}`", ""]
    if meta.get("synthetic"):
        lines += ["> **SYNTHETIC DATASET** — functional smoke test only. These numbers do not "
                  "represent performance on real documents.", ""]
    lines += [
        "## Environment", "",
        f"- dataset: `{meta['dataset']}` v{meta['dataset_version']}, "
        f"split `{meta['split'] or 'all'}`, {meta['n_docs']} docs, repeat={meta['repeat']}",
        f"- engine {env['engine_version']} @ `{(env.get('git_commit') or '?')[:10]}`"
        f"{' (dirty)' if env.get('git_dirty') else ''}",
        f"- Python {env['python']} on {env['platform']}",
        f"- GPU: {gpu.get('gpu', gpu.get('detail', '–'))}, driver {gpu.get('driver', '–')}, "
        f"VRAM free at start {gpu.get('vram_free_mb', '–')} MiB",
        f"- started {meta['started_at']}", "",
        "## Systems", "",
        "| system | tasks | description |", "|---|---|---|",
    ]
    for name, s in meta["systems"].items():
        desc = {k: v for k, v in s.items() if k != "tasks"}
        dj = json.dumps(desc, ensure_ascii=False)
        lines.append(f"| {name} | {', '.join(s['tasks'])} | `{dj}` |")
    lines += ["", "Systems are scored only on the tasks they declare. Do not compare across "
              "different task sets.", ""]
    for name, s in summ["systems"].items():
        p = s["performance"]
        w = p["warm_latency_ms_per_doc"]
        lines += [f"## {name}", "",
                  f"- docs {s['n_docs']}, failed {s['failed']} "
                  f"(failure rate {_f(s['failure_rate'], pct=True)})",
                  f"- pending components (pages needing adapters not configured): "
                  f"{', '.join(s['pending_components']) or 'none'}", "",
                  "| cold start ms | load ms | warm p50 ms | p95 | p99 | pages/s | peak RSS MB |"
                  " peak VRAM Δ MB |",
                  "|---|---|---|---|---|---|---|---|",
                  f"| {_f(p['cold_start_ms'], nd=1)} | {_f(p['model_load_ms'], nd=1)} | "
                  f"{_f(w['p50'], nd=1)} | {_f(w['p95'], nd=1)} | {_f(w['p99'], nd=1)} | "
                  f"{_f(p['pages_per_second'], nd=1)} | {_f(p['peak_rss_mb'], nd=0)} | "
                  f"{_f(p['peak_vram_delta_mb'], nd=0)} ({p.get('vram_method') or 'n/a'}) |", ""]
        if "text" in s:
            t = s["text"]
            lines += ["**Text (CER/WER, micro-averaged, failures counted)**", "",
                      "| group | docs | CER | WER |", "|---|---|---|---|",
                      f"| overall | {int(t['overall']['n_docs'])} | "
                      f"{_f(t['overall']['cer'], pct=True)} | "
                      f"{_f(t['overall']['wer'], pct=True)} |"]
            for k, v in t["by_language"].items():
                lines.append(f"| lang {k} | {int(v['n_docs'])} | {_f(v['cer'], pct=True)} | "
                             f"{_f(v['wer'], pct=True)} |")
            for k, v in t["by_kind"].items():
                lines.append(f"| kind {k} | {int(v['n_docs'])} | {_f(v['cer'], pct=True)} | "
                             f"{_f(v['wer'], pct=True)} |")
            lines.append("")
        if "reading_order" in s:
            r = s["reading_order"]
            lines += [f"**Reading order**: edit score {_f(r['edit_score'])}, Kendall τ "
                      f"{_f(r['kendall_tau'])}, block match rate "
                      f"{_f(r['block_match_rate'], pct=True)}", ""]
        if "layout" in s:
            lo = s["layout"]
            lines += [f"**Layout** ({lo['mapping']}): mAP50 {_f(lo['map50'])}, mAP50:95 "
                      f"{_f(lo['map50_95'])}", ""]
        if "table" in s:
            tb = s["table"]
            lines += [f"**Tables**: TEDS {_f(tb['teds'])}, TEDS-S {_f(tb['teds_s'])}", ""]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------- regression


@dataclass
class GateConfig:
    accuracy_tolerance: float = 0.005  # absolute, on rates/scores in [0,1]
    latency_increase: float = 0.10  # relative, warm p95
    memory_increase: float = 0.10  # relative, peak RSS
    min_latency_ms: float = 5.0  # ignore relative latency changes below this absolute level


@dataclass
class GateResult:
    passed: bool
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _metric_items(s: dict[str, Any]) -> dict[str, tuple[float, bool]]:
    """name -> (value, higher_is_better)"""
    out: dict[str, tuple[float, bool]] = {"failure_rate": (s["failure_rate"], False)}
    if "text" in s:
        out["text.cer"] = (s["text"]["overall"]["cer"], False)
        out["text.wer"] = (s["text"]["overall"]["wer"], False)
        for k, v in s["text"]["by_language"].items():
            out[f"text.cer[{k}]"] = (v["cer"], False)
    if "reading_order" in s:
        out["reading_order.edit_score"] = (s["reading_order"]["edit_score"], True)
    if "layout" in s:
        out["layout.map50"] = (s["layout"]["map50"], True)
        out["layout.map50_95"] = (s["layout"]["map50_95"], True)
    if "table" in s:
        out["table.teds"] = (s["table"]["teds"], True)
    return out


def regression_check(base_dir: Path, head_dir: Path, cfg: GateConfig | None = None) -> GateResult:
    cfg = cfg or GateConfig()
    base = json.loads((base_dir / "summary.json").read_text(encoding="utf-8"))
    head = json.loads((head_dir / "summary.json").read_text(encoding="utf-8"))
    res = GateResult(passed=True)
    if base["dataset"] != head["dataset"]:
        res.problems.append(f"different datasets: {base['dataset']} vs {head['dataset']}")
    for name, bs in base["systems"].items():
        hs = head["systems"].get(name)
        if hs is None:
            res.problems.append(f"system '{name}' missing in head run")
            continue
        bm, hm = _metric_items(bs), _metric_items(hs)
        for k, (bv, higher) in bm.items():
            if k not in hm:
                res.problems.append(f"{name}: metric {k} missing in head")
                continue
            hv = hm[k][0]
            worse = (bv - hv) if higher else (hv - bv)
            if worse > cfg.accuracy_tolerance:
                res.problems.append(f"{name}: {k} regressed {bv:.4f} -> {hv:.4f}")
            elif worse < -cfg.accuracy_tolerance:
                res.notes.append(f"{name}: {k} improved {bv:.4f} -> {hv:.4f}")
        bp, hp = bs["performance"], hs["performance"]
        b95 = bp["warm_latency_ms_per_doc"]["p95"]
        h95 = hp["warm_latency_ms_per_doc"]["p95"]
        if b95 and h95 and h95 > cfg.min_latency_ms and h95 > b95 * (1 + cfg.latency_increase):
            res.problems.append(f"{name}: warm p95 latency {b95:.1f} -> {h95:.1f} ms "
                                f"(> +{cfg.latency_increase:.0%})")
        br, hr = bp.get("peak_rss_mb"), hp.get("peak_rss_mb")
        if br and hr and hr > br * (1 + cfg.memory_increase):
            res.problems.append(f"{name}: peak RSS {br:.0f} -> {hr:.0f} MB "
                                f"(> +{cfg.memory_increase:.0%})")
    from document_intelligence.schemas.compat import (
        check_version_policy,
        compare,
        load_snapshot,
        snapshot_versions,
    )

    vs = snapshot_versions()
    for old, new in itertools.pairwise(vs):
        for p in check_version_policy(old, new, compare(load_snapshot(old), load_snapshot(new))):
            res.problems.append(f"schema {old}->{new}: {p}")
    res.passed = not res.problems
    return res

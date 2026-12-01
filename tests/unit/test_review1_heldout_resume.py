"""Stage A independent review (round 1).

Items: C1 blind seal, H3 resume integrity, H4 compare identity, H5 statistics floor, M7 group
drift, M10 rescore mismatch.

Reproduction tests written before the fixes (they failed on the reviewed code).
Temporary directories, fake systems and monkeypatched module paths only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from document_intelligence.evaluation import measure_lock as ml


class _Fake:
    def __init__(self, name: str, cfg: str = "c1") -> None:
        self.name = name
        self.languages = frozenset({"ko", "en", "mixed"})
        self.calls: list[str] = []
        self.cfg = cfg

    def load(self) -> float:
        return 1.0

    def describe(self) -> dict[str, Any]:
        return {"system": "fake", "config_sha256": self.cfg, "model_files": {"m": "h"},
                "dictionary": {"sha256": "d"}}

    def run_pages(self, samples: list[Any], repeat: int) -> dict[str, Any]:
        from document_intelligence.evaluation.metrics.ocr import PredLineBox
        from document_intelligence.evaluation.ocr_bench import PageRun

        out = {}
        for s in samples:
            self.calls.append(s.id)
            out[s.id] = PageRun([PredLineBox([[0, 0], [10, 0], [10, 5], [0, 5]], "ab")],
                                [5.0] * repeat, {"total": 5.0, "det_infer": 2.0})
        return out


@pytest.fixture
def toy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    from PIL import Image

    from document_intelligence.evaluation import ocr_bench as ob
    from document_intelligence.evaluation import ocr_data as od
    from document_intelligence.evaluation import ocr_profiles as op

    root = tmp_path / "ocr_eval"
    (root / "toy").mkdir(parents=True)
    rows = []
    for i in range(4):
        Image.new("RGB", (8, 8), (i, i, i)).save(root / "toy" / f"p{i}.png")
        rows.append({"id": f"p{i}", "dataset": "toy", "image": f"p{i}.png", "width": 8,
                     "height": 8, "dpi": 200, "language": "ko", "kind": "k", "synthetic": True,
                     "gt_text": "ab"})
    (root / "toy" / "samples.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n",
                                                encoding="utf-8")
    splits = {"entries": [
        {"dataset": "toy", "id": "p0", "role": "tuning"},
        {"dataset": "toy", "id": "p1", "role": "blind"},
        {"dataset": "toy", "id": "p2", "role": "validation"},
        {"dataset": "toy", "id": "p3", "role": "tuning"}]}
    (tmp_path / "splits.json").write_text(json.dumps(splits), encoding="utf-8")
    monkeypatch.setattr(op, "SPLITS_FILE", tmp_path / "splits.json")
    monkeypatch.setattr(op, "HELDOUT_LOG", tmp_path / "heldout_access.jsonl")
    monkeypatch.setattr(od, "OCR_EVAL_DIR", root)
    monkeypatch.setattr(ob, "load_samples", lambda d: od.load_samples(d, root))
    monkeypatch.setattr(ob, "sample_image_path", lambda s: root / s.dataset / s.image)
    monkeypatch.setattr(op, "sample_image_path", lambda s: root / s.dataset / s.image)
    monkeypatch.setattr(ml, "LOCK_DIR", tmp_path / "locks")
    fakes: dict[str, _Fake] = {}
    state = {"cfg": "c1"}

    def make(name: str) -> _Fake:
        fakes[name] = _Fake(name, state["cfg"])
        return fakes[name]

    monkeypatch.setattr(ob, "resolve_system", make)
    monkeypatch.setattr(ob, "system_languages", lambda n: frozenset({"ko", "en", "mixed"}))
    import document_intelligence.evaluation.baseline_meta as bm

    monkeypatch.setattr(bm, "load_snapshot", lambda: {"cpu_percent_1s": None})
    return {"root": tmp_path, "fakes": fakes, "ob": ob, "state": state}


def _rows(out: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in (out / "pages.jsonl").read_text(encoding="utf-8")
            .splitlines() if x.strip()]


def _run(toy: dict[str, Any], **kw: Any) -> Path:
    out: Path = toy["ob"].run_ocr_benchmark(["toy"], ["fake"], repeat=1,
                                            out_root=toy["root"], log=lambda m: None, **kw)
    return out


def test_c1_dataset_path_excludes_sealed_and_logged_roles_by_default(toy: dict[str, Any]
                                                                     ) -> None:
    out = _run(toy)
    assert sorted(r["id"] for r in _rows(out)) == ["p0", "p3"]
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert run["heldout_excluded"]["toy"] == {"blind": 1, "validation": 1}


def test_c1_dataset_path_unseal_and_purpose_include_and_log(toy: dict[str, Any]) -> None:
    out = _run(toy, unseal_blind="final RC evaluation", purpose="EXP-x adoption")
    assert sorted(r["id"] for r in _rows(out)) == ["p0", "p1", "p2", "p3"]
    log = [json.loads(x) for x in (toy["root"] / "heldout_access.jsonl")
           .read_text(encoding="utf-8").splitlines()]
    assert {x["scope"] for x in log} == {"dataset:toy:blind", "dataset:toy:validation"}


def test_c1_analysis_entry_points_drop_blind_rows(toy: dict[str, Any]) -> None:
    from document_intelligence.evaluation import ocr_profiles as op

    rows = [{"dataset": "toy", "id": f"p{i}"} for i in range(4)]
    kept, dropped = op.drop_sealed_rows(rows)
    assert [r["id"] for r in kept] == ["p0", "p2", "p3"] and dropped == 1
    kept, dropped = op.drop_sealed_rows(rows, unseal_reason="final")
    assert len(kept) == 4 and dropped == 0


def test_c1_gt_debug_view_refuses_blind_sample(toy: dict[str, Any],
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    from document_intelligence.cli import ocr as cli_ocr
    from document_intelligence.evaluation import ocr_data as od

    monkeypatch.setattr(od, "load_samples",
                        lambda d, root=None: od.load_samples.__wrapped__(d)  # type: ignore[attr-defined]
                        if False else _toy_samples(toy))
    with pytest.raises(PermissionError):
        cli_ocr._gt_for("toy:p1")
    cli_ocr._gt_for("toy:p0")


def _toy_samples(toy: dict[str, Any]) -> list[Any]:
    from document_intelligence.evaluation.ocr_data import OCRSample

    return [OCRSample(**json.loads(x)) for x in
            (toy["root"] / "ocr_eval" / "toy" / "samples.jsonl").read_text(encoding="utf-8")
            .splitlines() if x]


def test_h3_resume_refuses_changed_protocol_repeat_or_data(toy: dict[str, Any]) -> None:
    out = _run(toy)
    ob = toy["ob"]
    with pytest.raises(ob.ResumeMismatchError, match="protocol"):
        ob.run_ocr_benchmark(["toy"], ["fake"], repeat=1, resume=out, protocol="v0.1",
                             log=lambda m: None)
    with pytest.raises(ob.ResumeMismatchError, match="repeat"):
        ob.run_ocr_benchmark(["toy"], ["fake"], repeat=2, resume=out, log=lambda m: None)
    with pytest.raises(ob.ResumeMismatchError, match="data"):
        ob.run_ocr_benchmark(["toy"], ["fake"], repeat=1, resume=out, limit=1,
                             log=lambda m: None)


def test_h3_resume_refuses_changed_system_config(toy: dict[str, Any]) -> None:
    out = _run(toy)
    toy["state"]["cfg"] = "c2"
    with pytest.raises(toy["ob"].ResumeMismatchError, match="config_sha256"):
        toy["ob"].run_ocr_benchmark(["toy"], ["fake"], repeat=1, resume=out,
                                    log=lambda m: None)


def test_h3_resume_reads_state_inside_the_lock(toy: dict[str, Any],
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    """A row appended by another writer between 'read state' and 'lock acquired' must not be
    run again (state is read under the lock)."""
    from contextlib import contextmanager

    out = _run(toy)
    rows = _rows(out)
    keep, extra = rows[:1], rows[1:]
    (out / "pages.jsonl").write_text("".join(json.dumps(r) + "\n" for r in keep),
                                     encoding="utf-8")
    real = ml.measurement_lock

    @contextmanager
    def racing_lock(*a: Any, **k: Any) -> Any:
        with (out / "pages.jsonl").open("a", encoding="utf-8") as fh:  # the other writer
            for r in extra:
                fh.write(json.dumps(r) + "\n")
        with real(*a, **k) as info:
            yield info

    monkeypatch.setattr(ml, "measurement_lock", racing_lock)
    toy["ob"].run_ocr_benchmark(["toy"], ["fake"], repeat=1, resume=out, log=lambda m: None)
    assert toy["fakes"]["fake"].calls == []
    ids = [r["id"] for r in _rows(out)]
    assert len(ids) == len(set(ids))


def test_h3_resume_keeps_previous_segment_system_metadata(toy: dict[str, Any]) -> None:
    out = _run(toy)
    run0 = json.loads((out / "run.json").read_text(encoding="utf-8"))
    rows = _rows(out)
    (out / "pages.jsonl").write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
    toy["ob"].run_ocr_benchmark(["toy"], ["fake"], repeat=1, resume=out, log=lambda m: None)
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    s0, s = run0["systems"]["fake"], run["systems"]["fake"]
    assert s["resources"]["toy"] == s0["resources"]["toy"]  # segment 0 kept
    assert set(s["resources_by_segment"]) == {"0", "1"}
    assert s["load_resources"] == s0["load_resources"]
    assert set(s["describe_by_segment"]) == {"0", "1"}


def test_h3_summary_does_not_merge_stages_or_throughput_across_environments(
        toy: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    out = _run(toy)
    rows = _rows(out)
    (out / "pages.jsonl").write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
    import document_intelligence.evaluation.baseline_meta as bm

    real = bm.hardware_info
    monkeypatch.setattr(bm, "hardware_info", lambda: {**real(), "cpu": "other"})
    toy["ob"].run_ocr_benchmark(["toy"], ["fake"], repeat=1, resume=out, log=lambda m: None)
    summ = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    a = summ["results"]["fake"]["toy"]["all"]
    assert "note" in a["latency_ms"]
    assert a["stages_ms"] == {} and a["throughput_pages_per_s"] is None
    seg = summ["results"]["fake"]["toy"]["latency_by_segment"]
    assert set(seg) == {"0", "1"} and "stages_ms" in seg["0"]


def test_h3_rescore_protocol_respects_segments(toy: dict[str, Any],
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    out = _run(toy)
    rows = _rows(out)
    (out / "pages.jsonl").write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
    import document_intelligence.evaluation.baseline_meta as bm

    real = bm.hardware_info
    monkeypatch.setattr(bm, "hardware_info", lambda: {**real(), "cpu": "other"})
    ob = toy["ob"]
    ob.run_ocr_benchmark(["toy"], ["fake"], repeat=1, resume=out, log=lambda m: None)
    ob.rescore_protocol(out, "v0.2")
    summ = json.loads((out / "summary.v0.2.json").read_text(encoding="utf-8"))
    assert "note" in summ["results"]["fake"]["toy"]["all"]["latency_ms"]


def _write_run(d: Path, system: str, rows: list[dict[str, Any]], prof_sha: str = "P") -> None:
    d.mkdir(parents=True)
    (d / "run.json").write_text(json.dumps({"baseline_meta": {"profile": {
        "name": "legacy_full", "sha256": prof_sha}}}), encoding="utf-8")
    with (d / "pages.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps({"system": system, **r}) + "\n")


def _prow(i: int, img: str = "I", gt: str = "G") -> dict[str, Any]:
    return {"dataset": "kdoc_ko", "id": f"kdoc{i:03d}", "image_sha256": img,
            "gt_sha256": gt, "metrics": {"presence": {"passed": 1, "total": 2,
                                                      "passed_no_ws": 2}}}


@pytest.mark.parametrize("field", ["image", "gt", "profile"])
def test_h4_compare_refuses_runs_on_different_inputs(tmp_path: Path, field: str,
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    from document_intelligence.evaluation import ocr_compare as oc

    monkeypatch.setattr(oc, "profile_groups",
                        lambda p: {("kdoc_ko", f"kdoc{i:03d}"): f"g{i}" for i in range(6)})
    a = [_prow(i) for i in range(6)]
    b = [_prow(i, img="X" if field == "image" and i == 2 else "I",
               gt="Y" if field == "gt" and i == 3 else "G") for i in range(6)]
    _write_run(tmp_path / "a", "s", a)
    _write_run(tmp_path / "b", "s", b, prof_sha="Q" if field == "profile" else "P")
    with pytest.raises(oc.InputMismatchError):
        oc.compare(f"{tmp_path / 'a'}:s", f"{tmp_path / 'b'}:s", "kdoc_ko", "presence_strict")


def test_h5_bootstrap_with_too_few_groups_reports_insufficient() -> None:
    from document_intelligence.evaluation.stats import (
        MIN_GROUPS,
        group_bootstrap_ratio,
        paired_group_bootstrap,
    )

    g = ["only"] * 10
    r = group_bootstrap_ratio(g, [1] * 10, [2] * 10, n_boot=200)
    assert r["ci"] == [None, None] and r["insufficient_groups"] is True
    p = paired_group_bootstrap(g, [1] * 10, [2] * 10, [2] * 10, [2] * 10, n_boot=200)
    assert p["ci"] == [None, None] and p["mde"] is None and p["insufficient_groups"]
    assert p["diff"] == pytest.approx(0.5)
    few = [f"g{i}" for i in range(MIN_GROUPS - 1)]
    assert group_bootstrap_ratio(few, [1] * len(few), [2] * len(few), n_boot=200)["ci"] \
        == [None, None]


def test_h5_compare_verdict_is_insufficient_for_one_group(tmp_path: Path,
                                                          monkeypatch: pytest.MonkeyPatch
                                                          ) -> None:
    from document_intelligence.evaluation import ocr_compare as oc

    monkeypatch.setattr(oc, "profile_groups",
                        lambda p: {("kdoc_ko", f"kdoc{i:03d}"): "one" for i in range(3)})
    _write_run(tmp_path / "a", "s", [_prow(i) for i in range(3)])
    _write_run(tmp_path / "b", "s", [_prow(i) for i in range(3)])
    r = oc.compare(f"{tmp_path / 'a'}:s", f"{tmp_path / 'b'}:s", "kdoc_ko", "presence_strict")
    assert r["verdict"].startswith("inconclusive: insufficient groups")


def test_m7_profiles_check_detects_group_drift(toy: dict[str, Any],
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    from document_intelligence.evaluation import ocr_profiles as op

    entries = [{"dataset": "toy", "id": "p0", "group": "stale-group-hash"}]
    monkeypatch.setattr(op, "group_of", lambda s, **k: "current-group-hash")
    monkeypatch.setattr(op, "load_samples", lambda d: _toy_samples(toy))
    assert op.group_drift(entries) == [("toy", "p0", "stale-group-hash", "current-group-hash")]


def test_m10_rescore_protocol_refuses_v01_key_mismatch(toy: dict[str, Any]) -> None:
    out = _run(toy)
    rows = _rows(out)
    rows[0]["metrics"]["page_text"]["cer_errors"] += 1  # stored v0.1 number no longer matches
    (out / "pages.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows),
                                     encoding="utf-8")
    ob = toy["ob"]
    with pytest.raises(ob.RescoreMismatchError):
        ob.rescore_protocol(out, "v0.2")
    assert not (out / "pages.v0.2.jsonl").exists()
    info = ob.rescore_protocol(out, "v0.2", allow_mismatch=True)
    assert info["v01_key_mismatches"] == 1 and info["mismatched"] == [["fake", "toy", "p0"]]

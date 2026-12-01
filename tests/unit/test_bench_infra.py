"""A-1 / A-5 / A-6: baseline items, prediction-cache keys, measurement lock (incl. stale and
abnormal termination), resume with segments, sealed/logged profiles, config systems.

The benchmark driver is exercised with a fake in-process system (no model)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from document_intelligence.evaluation import measure_lock as ml
from document_intelligence.evaluation.baseline_meta import missing_baseline_items
from document_intelligence.evaluation.cache import (
    PredictionCache,
    fingerprint_sha256,
    page_key,
    system_fingerprint,
)

# ------------------------------------------------------------------ measurement lock


def test_lock_is_exclusive_and_released(tmp_path: Path) -> None:
    with ml.measurement_lock("a", tmp_path):
        assert ml.status(tmp_path)["locked"]
        with pytest.raises(ml.MeasurementLockError, match="another measurement"), \
                ml.measurement_lock("b", tmp_path):
            pass
    assert not ml.status(tmp_path)["locked"]


def test_lock_released_on_exception(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError), ml.measurement_lock("a", tmp_path):
        raise RuntimeError("boom")
    assert not (tmp_path / ml.LOCK_NAME).exists()


def test_stale_lock_of_dead_process_is_broken_and_recorded(tmp_path: Path) -> None:
    # a child process takes the lock and is killed without releasing it (abnormal exit)
    code = ("import os,sys,time; sys.path[:0]=[{src!r}];"
            "from document_intelligence.evaluation import measure_lock as m;"
            "from pathlib import Path;"
            "cm=m.measurement_lock('child', Path({d!r})); cm.__enter__();"
            "print('locked', flush=True); time.sleep(60)")
    src = str(Path(__file__).resolve().parents[2] / "src")
    p = subprocess.Popen([sys.executable, "-c", code.format(src=src, d=str(tmp_path))],
                         stdout=subprocess.PIPE, text=True)
    assert p.stdout is not None
    assert p.stdout.readline().strip() == "locked"
    with pytest.raises(ml.MeasurementLockError), ml.measurement_lock("parent", tmp_path):
        pass
    # kill the interpreter that holds the lock (on Windows a venv python.exe is a launcher
    # whose child is the real interpreter, so kill the pid recorded in the lock as well)
    held = ml.read_lock(tmp_path) or {}
    import signal

    os.kill(int(held["pid"]), signal.SIGTERM)
    p.kill()
    p.wait(timeout=30)
    import time

    for _ in range(50):
        if ml.status(tmp_path).get("stale"):
            break
        time.sleep(0.1)
    assert ml.status(tmp_path)["stale"] == "owner process is gone"
    with ml.measurement_lock("parent", tmp_path) as info:
        assert info["pid"] == os.getpid()
    hist = (tmp_path / "lock_history.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(hist[-1])["reason"] == "owner process is gone"
    assert json.loads(hist[-1])["lock"]["purpose"] == "child"


def test_old_and_corrupt_locks_are_stale(tmp_path: Path) -> None:
    (tmp_path / ml.LOCK_NAME).write_text(json.dumps(
        {"pid": os.getpid(), "host": "x", "started_ts": 0}), encoding="utf-8")
    assert ml.is_stale(ml.read_lock(tmp_path) or {}) == "older than max age"
    (tmp_path / ml.LOCK_NAME).write_text("{not json", encoding="utf-8")
    assert ml.status(tmp_path)["stale"] is None  # may still be being written (review H6)
    old = time.time() - ml.CORRUPT_GRACE_S - 5
    os.utime(tmp_path / ml.LOCK_NAME, (old, old))
    assert ml.status(tmp_path)["stale"] == "corrupt lock file"
    with ml.measurement_lock("x", tmp_path):
        pass


def test_live_foreign_lock_is_not_broken(tmp_path: Path) -> None:
    import socket
    import time

    (tmp_path / ml.LOCK_NAME).write_text(json.dumps(
        {"pid": os.getpid(), "host": socket.gethostname(), "started_ts": time.time(),
         "purpose": "other"}), encoding="utf-8")
    with pytest.raises(ml.MeasurementLockError), ml.measurement_lock("me", tmp_path):
        pass
    assert ml.read_lock(tmp_path)["purpose"] == "other"  # type: ignore[index]


# ------------------------------------------------------------------ cache keys

DESC = {"model_files": {"det/a.onnx": "1", "rec/b.onnx": "2"},
        "dictionary": {"sha256": "d"}, "det_ep": "CPUExecutionProvider",
        "rec_ep": "CPUExecutionProvider", "precision": "fp32", "config_sha256": "c"}
PKGS = {"onnxruntime-gpu": "1.32.0", "numpy": "2.3", "opencv-python-headless": "5.1",
        "pytest": "8"}
CODE = {"engine_commit": "abc", "engine_diff_sha256": None}


@pytest.mark.parametrize("change", [
    ("model_files", {"det/a.onnx": "X", "rec/b.onnx": "2"}), ("dictionary", {"sha256": "e"}),
    ("rec_ep", "CUDAExecutionProvider"), ("precision", "fp16"), ("config_sha256", "c2")])
def test_cache_key_changes_with_every_input(change: tuple[str, Any]) -> None:
    base = fingerprint_sha256(system_fingerprint(DESC, PKGS, CODE))
    k, v = change
    assert fingerprint_sha256(system_fingerprint({**DESC, k: v}, PKGS, CODE)) != base


def test_cache_key_changes_with_code_runtime_and_image() -> None:
    base = fingerprint_sha256(system_fingerprint(DESC, PKGS, CODE))
    dirty = {**CODE, "engine_diff_sha256": "f00"}
    assert fingerprint_sha256(system_fingerprint(DESC, PKGS, dirty)) != base
    assert fingerprint_sha256(system_fingerprint(DESC, {**PKGS, "numpy": "2.4"}, CODE)) != base
    # unrelated packages do not invalidate the cache
    assert fingerprint_sha256(system_fingerprint(DESC, {**PKGS, "pytest": "9"}, CODE)) == base
    assert page_key(base, "img1") != page_key(base, "img2")


def test_cache_refuses_incomplete_fingerprint() -> None:
    with pytest.raises(ValueError, match="config_sha256"):
        system_fingerprint({**DESC, "config_sha256": None}, PKGS, CODE)


def test_cache_roundtrip_and_key_check(tmp_path: Path) -> None:
    c = PredictionCache(tmp_path)
    assert c.get("ab" * 32) is None
    c.put("ab" * 32, [{"quad": [], "text": "x", "score": 1.0}], {"system": "s"})
    assert c.get("ab" * 32)["pred"][0]["text"] == "x"  # type: ignore[index]
    p = tmp_path / "ab" / f"{'ab' * 32}.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    d["key"] = "other"
    p.write_text(json.dumps(d), encoding="utf-8")
    assert c.get("ab" * 32) is None  # a file under the wrong name is never trusted
    assert (c.hits, c.misses) == (1, 2)


# ------------------------------------------------------------------ baseline items


def test_missing_baseline_items_lists_gaps() -> None:
    run: dict[str, Any] = {"environment": {"packages": {"x": "1"}},
                           "baseline_meta": {"git": {"x": 1}, "datasets": {"d": {}},
                                             "hardware": {"cpu": "c"}, "rng": {"x": 1},
                                             "protocol": {"v": 1}},
                           "systems": {"dococr-cpu": {"system": "DocOCR", "det_revision": "r"}}}
    miss = missing_baseline_items(run)
    assert "systems.dococr-cpu.dictionary" in miss
    assert "systems.dococr-cpu.det_revision" not in miss
    assert not any(m.startswith("baseline_meta") for m in miss)
    assert "baseline_meta.git" in missing_baseline_items({"systems": {}})


# ------------------------------------------------------------------ driver with a fake system


class _FakeSystem:
    def __init__(self, name: str, fail_after: int | None = None) -> None:
        self.name = name
        self.languages = frozenset({"ko", "en", "mixed"})
        self.fail_after = fail_after
        self.calls: list[str] = []

    def load(self) -> float:
        return 1.0

    def describe(self) -> dict[str, Any]:
        # like the subprocess systems: some metadata is only known after running
        return {"system": "fake", **({"child_meta": "seen"} if self.calls else {})}

    def run_pages(self, samples: list[Any], repeat: int) -> dict[str, Any]:
        from document_intelligence.evaluation.metrics.ocr import PredLineBox
        from document_intelligence.evaluation.ocr_bench import PageRun

        out = {}
        for i, s in enumerate(samples):
            if self.fail_after is not None and i >= self.fail_after:
                break
            self.calls.append(s.id)
            out[s.id] = PageRun([PredLineBox([[0, 0], [10, 0], [10, 5], [0, 5]], "ab")],
                                [5.0] * repeat, {"total": 5.0})
        return out


@pytest.fixture
def toy_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    from PIL import Image

    from document_intelligence.evaluation import ocr_bench as ob
    from document_intelligence.evaluation import ocr_data as od

    root = tmp_path / "ocr_eval"
    (root / "toy").mkdir(parents=True)
    rows = []
    for i in range(3):
        Image.new("RGB", (8, 8), (i, i, i)).save(root / "toy" / f"p{i}.png")
        rows.append({"id": f"p{i}", "dataset": "toy", "image": f"p{i}.png", "width": 8,
                     "height": 8, "dpi": 200, "language": "ko", "kind": "k", "synthetic": True,
                     "gt_text": "ab"})
    (root / "toy" / "samples.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n",
                                                encoding="utf-8")
    monkeypatch.setattr(od, "OCR_EVAL_DIR", root)
    monkeypatch.setattr(ob, "load_samples", lambda d: od.load_samples(d, root))
    monkeypatch.setattr(ob, "sample_image_path", lambda s: root / s.dataset / s.image)
    import document_intelligence.evaluation.ocr_profiles as op

    monkeypatch.setattr(op, "sample_image_path", lambda s: root / s.dataset / s.image)
    monkeypatch.setattr(ml, "LOCK_DIR", tmp_path / "locks")
    fake: dict[str, _FakeSystem] = {}

    def make(name: str) -> _FakeSystem:
        fake[name] = _FakeSystem(name, fail_after=fake.get("_cfg_fail_after"))  # type: ignore[arg-type]
        return fake[name]

    monkeypatch.setattr(ob, "resolve_system", make)
    monkeypatch.setattr(ob, "system_languages", lambda n: frozenset({"ko", "en", "mixed"}))
    import document_intelligence.evaluation.baseline_meta as bm

    monkeypatch.setattr(bm, "load_snapshot", lambda: {"cpu_percent_1s": None})
    return {"root": tmp_path, "fake": fake, "ob": ob}


def test_bench_checkpoint_resume_and_segments(toy_env: dict[str, Any]) -> None:
    ob = toy_env["ob"]
    toy_env["fake"]["_cfg_fail_after"] = 2  # type: ignore[assignment]
    out = ob.run_ocr_benchmark(["toy"], ["fake"], repeat=2, out_root=toy_env["root"],
                               log=lambda m: None)
    rows = (out / "pages.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(rows) == 2  # third page "crashed" (missing) — rows so far are on disk
    summ = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summ["results"]["fake"]["toy"]["all"]["missing_ids"] == ["p2"]
    toy_env["fake"]["_cfg_fail_after"] = None  # type: ignore[assignment]
    ob.run_ocr_benchmark(["toy"], ["fake"], repeat=2, resume=out, log=lambda m: None)
    assert toy_env["fake"]["fake"].calls == ["p2"]  # only the missing page re-ran
    rows = [json.loads(x) for x in (out / "pages.jsonl").read_text(encoding="utf-8")
            .splitlines()]
    assert [r["segment"] for r in rows] == [0, 0, 1]
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert [s["status"] for s in run["segments"]] == ["finished", "finished"]
    # per-segment baseline metadata; the top-level block is segment 0's (never overwritten)
    assert all("baseline_meta" in s for s in run["segments"])
    assert run["baseline_meta"] == run["segments"][0]["baseline_meta"]
    assert "baseline_eligible_all_segments" in run
    summ = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    res = summ["results"]["fake"]["toy"]["all"]
    assert res["missing_ids"] == [] and res["pages_processed"] == 3
    assert res["latency_rows"]["segments"] == [0, 1]
    assert run["systems"]["fake"]["child_meta"] == "seen"  # describe() after running


def test_bench_segments_in_different_env_are_not_merged(toy_env: dict[str, Any],
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    ob = toy_env["ob"]
    toy_env["fake"]["_cfg_fail_after"] = 1  # type: ignore[assignment]
    out = ob.run_ocr_benchmark(["toy"], ["fake"], repeat=1, out_root=toy_env["root"],
                               log=lambda m: None)
    toy_env["fake"]["_cfg_fail_after"] = None  # type: ignore[assignment]
    import document_intelligence.evaluation.baseline_meta as bm

    real = bm.hardware_info
    monkeypatch.setattr(bm, "hardware_info", lambda: {**real(), "cpu": "another machine"})
    ob.run_ocr_benchmark(["toy"], ["fake"], repeat=1, resume=out, log=lambda m: None)
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert run["baseline_meta"]["hardware"]["cpu"] != "another machine"
    assert run["segments"][1]["baseline_meta"]["hardware"]["cpu"] == "another machine"
    assert run["latency_comparable_across_segments"] is False
    summ = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    r = summ["results"]["fake"]["toy"]
    assert "note" in r["all"]["latency_ms"]
    assert set(r["latency_by_segment"]) == {"0", "1"}


def test_bench_refuses_while_locked(toy_env: dict[str, Any]) -> None:
    ob = toy_env["ob"]
    with ml.measurement_lock("other", ml.LOCK_DIR), pytest.raises(ml.MeasurementLockError):
        ob.run_ocr_benchmark(["toy"], ["fake"], repeat=1, out_root=toy_env["root"],
                             log=lambda m: None)


def test_sealed_and_logged_profiles(toy_env: dict[str, Any]) -> None:
    ob = toy_env["ob"]
    with pytest.raises(PermissionError, match="sealed"):
        ob.run_ocr_benchmark([], ["fake"], profile="blind", log=lambda m: None)
    with pytest.raises(ValueError, match="purpose"):
        ob.run_ocr_benchmark([], ["fake"], profile="validation", log=lambda m: None)


def test_cached_rows_are_excluded_from_latency() -> None:
    from document_intelligence.evaluation.ocr_bench import summarize_group

    rows = [{"metrics": {}, "latency_ms": [10.0], "stages_ms": {"total": 10.0}},
            {"metrics": {}, "latency_ms": [], "stages_ms": {}, "cached": True}]
    s = summarize_group(rows)
    assert s["latency_ms"]["n"] == 1
    assert s["latency_rows"] == {"timed": 1, "cached_excluded": 1, "segments": [0]}


def test_config_system_resolution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from document_intelligence.evaluation import ocr_bench as ob

    d = tmp_path / "EXP-099-demo" / "configs"
    d.mkdir(parents=True)
    (d / "beam4.json").write_text(json.dumps({"decoder": "beam", "beam_width": 4,
                                              "_comment": "x"}), encoding="utf-8")
    monkeypatch.setattr(ob, "EXPERIMENTS_DIR", tmp_path)
    monkeypatch.setattr(ob, "REPO_ROOT", tmp_path)
    created: dict[str, Any] = {}

    class _D:
        def __init__(self, name: str, device: str, rec: str = "ko", **cfg: Any) -> None:
            created.update(name=name, device=device, rec=rec, cfg=cfg)
            self.languages = frozenset({"ko"})
            self.config_file: str | None = None

    monkeypatch.setattr(ob, "DocOCRSystem", _D)
    s = ob.resolve_system("dococr-cuda@EXP-099/beam4")
    assert created == {"name": "dococr-cuda@EXP-099/beam4", "device": "cuda", "rec": "ko",
                       "cfg": {"decoder": "beam", "beam_width": 4}}
    assert s.config_file == "EXP-099-demo/configs/beam4.json"  # type: ignore[attr-defined]
    with pytest.raises(KeyError):
        ob.resolve_system("dococr-gpu@EXP-099/beam4")
    with pytest.raises(KeyError):
        ob.resolve_system("dococr-cpu@EXP-100/beam4")

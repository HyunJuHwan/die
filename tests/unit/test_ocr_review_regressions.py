"""Regression tests for the independent (Codex) review of DocOCR v0.1, round 1.

Each test reproduces one review finding; it was written before the fix and failed on the
unfixed code (see docs/CHECKPOINT_DOCOCR_V01.md §11).
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

import pytest

np = pytest.importorskip("numpy")

REPO = Path(__file__).resolve().parents[2]


# --------------------------------------------------------------- 1. model verification


def _tiny_model(tmp_path: Path, *, bad_hash: bool = False,
                profiles: str = '["product", "benchmark"]') -> tuple[Path, Path, str]:
    """A 1-node ONNX (Identity) + yml in a temp store and a model card in a temp catalog."""
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper

    mid = "test.identity"
    store = tmp_path / "models"
    (store / mid).mkdir(parents=True)
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, None, None])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3, None, None])
    graph = helper.make_graph([helper.make_node("Identity", ["x"], ["y"])], "g", [x], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(store / mid / "inference.onnx"))
    (store / mid / "inference.yml").write_text("Global:\n  model_name: test\n", encoding="utf-8")
    h_onnx = hashlib.sha256((store / mid / "inference.onnx").read_bytes()).hexdigest()
    h_yml = hashlib.sha256((store / mid / "inference.yml").read_bytes()).hexdigest()
    if bad_hash:
        h_onnx = "0" * 64
    card = (REPO / "configs" / "models" / "ppocr_v5_mobile_det.toml").read_text(encoding="utf-8")
    card = card.replace('model_id = "ppocr.v5.mobile_det"', f'model_id = "{mid}"')
    card = re.sub(r"artifact_hashes = \{[^}]*\}.*",
                  f'artifact_hashes = {{ "inference.onnx" = "{h_onnx}", '
                  f'"inference.yml" = "{h_yml}" }}', card)
    card = card.replace('allowed_profiles = ["product", "benchmark"]',
                        f"allowed_profiles = {profiles}")
    catalog = tmp_path / "catalog"
    catalog.mkdir()
    (catalog / "test.toml").write_text(card, encoding="utf-8")
    return store, catalog, mid


def test_direct_adapter_load_rejects_tampered_weights(tmp_path: Path) -> None:
    from document_intelligence.adapters.ocr.ppocr_onnx import _OnnxModel

    store, catalog, mid = _tiny_model(tmp_path, bad_hash=True)
    m = _OnnxModel(mid, "cpu", models_dir=store, catalog_dir=catalog)
    with pytest.raises(RuntimeError, match="artifact"):
        m.load()
    assert not m.is_loaded


def test_direct_adapter_load_enforces_license_profile(tmp_path: Path) -> None:
    from document_intelligence.adapters.ocr.ppocr_onnx import _OnnxModel
    from document_intelligence.core.interfaces import LicenseGateError

    store, catalog, mid = _tiny_model(tmp_path)  # card: license_verification = partial
    m = _OnnxModel(mid, "cpu", models_dir=store, catalog_dir=catalog, profile="product")
    with pytest.raises(LicenseGateError):
        m.load()
    assert not m.is_loaded


def test_skipping_hash_verification_is_explicit_and_recorded(tmp_path: Path) -> None:
    from document_intelligence.adapters.ocr.ppocr_onnx import _OnnxModel

    store, catalog, mid = _tiny_model(tmp_path, bad_hash=True)
    m = _OnnxModel(mid, "cpu", models_dir=store, catalog_dir=catalog,
                   skip_artifact_verification=True)
    m.load()
    assert m.verification["artifact_hashes"] == "skipped"
    ok, _, _ = _tiny_model(tmp_path / "ok")
    m2 = _OnnxModel(mid, "cpu", models_dir=ok, catalog_dir=tmp_path / "ok" / "catalog")
    m2.load()
    assert m2.verification["artifact_hashes"] == "verified"
    assert m2.verification["profile"] == "benchmark" and m2.verification["gate_allowed"]


def test_failed_post_load_hook_leaves_model_unloaded(tmp_path: Path) -> None:
    from document_intelligence.adapters.ocr.ppocr_onnx import _OnnxModel

    store, catalog, mid = _tiny_model(tmp_path)
    calls = {"n": 0}

    class Flaky(_OnnxModel):
        def _after_load(self, session: Any, io: Any, yml: dict[str, Any]) -> None:
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("hook failed")

    m = Flaky(mid, "cpu", models_dir=store, catalog_dir=catalog)
    with pytest.raises(RuntimeError, match="hook failed"):
        m.load()
    assert not m.is_loaded and m.io is None
    m.load()  # must run the hook again instead of returning early
    assert calls["n"] == 2 and m.is_loaded


# ------------------------------------------------------------ fake benchmark plumbing


class _FakeVram:
    used = 1000 * 2**20


def _fake_env(monkeypatch: pytest.MonkeyPatch, samples: list[Any]) -> None:
    from document_intelligence.evaluation import benchmark, ocr_bench, resources

    monkeypatch.setattr(resources, "_nvml_used", lambda: _FakeVram.used)
    monkeypatch.setattr(benchmark, "environment_metadata", lambda: {"fake": True})
    monkeypatch.setattr(ocr_bench, "load_samples", lambda name: [
        s for s in samples if s.dataset == name])


def _sample(sid: str, dataset: str) -> Any:
    from document_intelligence.evaluation.ocr_data import OCRSample

    return OCRSample(id=sid, dataset=dataset, image=f"{sid}.png", width=10, height=10,
                     dpi=200.0, language="ko", kind="k", synthetic=True, gt_lines=[])


class _FakeSystem:
    languages = frozenset({"ko", "en", "mixed"})

    def __init__(self, name: str, *, fail_on: str | None = None, drop: str | None = None,
                 load_mb: int = 0, run_mb: int = 0) -> None:
        self.name = name
        self.fail_on, self.drop = fail_on, drop
        self.load_mb, self.run_mb = load_mb, run_mb

    def load(self) -> float:
        _FakeVram.used += self.load_mb * 2**20  # e.g. CUDA context + weights
        time.sleep(0.05)
        return 1.0

    def describe(self) -> dict[str, Any]:
        return {"system": "fake"}

    def run_pages(self, samples: list[Any], repeat: int) -> dict[str, Any]:
        from document_intelligence.evaluation.ocr_bench import PageRun

        if self.fail_on and samples[0].dataset == self.fail_on:
            raise RuntimeError("subprocess died")
        _FakeVram.used += self.run_mb * 2**20  # arena growth while running
        time.sleep(0.05)
        return {s.id: PageRun([], [1.0] * repeat, {"total": 1.0}) for s in samples
                if s.id != self.drop}


# --------------------------------------------------------------------- 2. VRAM baseline


def test_vram_peak_includes_model_load_for_in_process_systems(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Subprocess systems load inside the measured window; in-process systems loaded before
    it. Both must be measured from the same pre-load baseline."""
    from document_intelligence.evaluation import ocr_bench

    _FakeVram.used = 1000 * 2**20
    _fake_env(monkeypatch, [_sample("a", "d1")])
    monkeypatch.setitem(ocr_bench.SYSTEMS, "fake-gpu",
                        lambda: _FakeSystem("fake-gpu", load_mb=700, run_mb=100))
    out = ocr_bench.run_ocr_benchmark(["d1"], ["fake-gpu"], repeat=1, out_root=tmp_path,
                                      log=lambda m: None)
    res = json.loads((out / "run.json").read_text(encoding="utf-8"))["systems"]["fake-gpu"]
    vram = res["resources"]["d1"]
    assert vram["peak_vram_delta_mb"] == pytest.approx(800, abs=1)
    assert vram["vram_baseline"] == "device_used_before_system_load"


# ------------------------------------------------------- 3. repeat per row in the report


def test_report_marks_repeat_and_warmup_per_system(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from document_intelligence.evaluation import ocr_bench
    from document_intelligence.evaluation.ocr_report import render_report

    _FakeVram.used = 0
    _fake_env(monkeypatch, [_sample("a", "d1")])
    monkeypatch.setitem(ocr_bench.SYSTEMS, "sys-r1", lambda: _FakeSystem("sys-r1"))
    monkeypatch.setitem(ocr_bench.SYSTEMS, "sys-r3", lambda: _FakeSystem("sys-r3"))
    r1 = ocr_bench.run_ocr_benchmark(["d1"], ["sys-r1"], repeat=1, out_root=tmp_path,
                                     log=lambda m: None)
    r3 = ocr_bench.run_ocr_benchmark(["d1"], ["sys-r3"], repeat=3, out_root=tmp_path,
                                     log=lambda m: None)
    md = render_report(r1, r3)
    lat = [ln for ln in md.splitlines() if ln.startswith("| sys-r")]
    header = next(ln for ln in md.splitlines()
                  if ln.startswith("| system | dataset |") and "P50" in ln)
    cols = [c.strip() for c in header.strip("|").split("|")]
    rep_i = cols.index("repeat")
    rows = {ln.split("|")[1].strip(): [c.strip() for c in ln.strip("|").split("|")]
            for ln in lat if len(ln.strip("|").split("|")) == len(cols)}
    assert rows["sys-r1"][rep_i].startswith("1") and rows["sys-r3"][rep_i].startswith("3")


# ------------------------------------------------- 4. ignore GT must not steal matches


def test_ignored_gt_does_not_steal_match_from_valid_gt() -> None:
    from document_intelligence.evaluation.metrics.ocr import GTLineBox, PredLineBox, score_page

    def box(y1: float) -> list[list[float]]:
        return [[0, 0], [100, 0], [100, y1], [0, y1]]

    valid = GTLineBox(box(20), "abc")
    ignore = GTLineBox(box(24), "", ignore=True)
    pred = [PredLineBox(box(23), "abc")]  # IoU 0.87 with valid, 0.96 with ignore
    s = score_page([valid, ignore], pred)
    assert (s.n_gt, s.n_pred, s.det_tp, s.e2e_tp) == (1, 1, 1, 1)


def test_prediction_only_on_ignored_gt_is_excluded() -> None:
    from document_intelligence.evaluation.metrics.ocr import GTLineBox, PredLineBox, score_page

    def box(x0: float) -> list[list[float]]:
        return [[x0, 0], [x0 + 50, 0], [x0 + 50, 20], [x0, 20]]

    s = score_page([GTLineBox(box(0), "a"), GTLineBox(box(200), "", ignore=True)],
                   [PredLineBox(box(0), "a"), PredLineBox(box(205), "zz")])
    assert (s.n_gt, s.n_pred, s.det_tp) == (1, 1, 1)


# ------------------------------------------------------------- 5. CTC empty input


def test_ctc_decoders_accept_zero_frames() -> None:
    from document_intelligence.ocr.ctc import (
        beam_decode,
        forced_alignment,
        greedy_decode,
        prefix_beam_search,
        sequence_log_prob,
    )

    empty_batch = np.zeros((1, 0, 5), np.float32)
    empty = np.zeros((0, 5), np.float32)
    (h,) = greedy_decode(empty_batch)
    assert h.indices == [] and h.mean_conf == 0.0 and h.char_frames == []
    assert greedy_decode(empty)[0].indices == []
    assert greedy_decode(np.zeros((0, 7, 5), np.float32)) == []
    assert sequence_log_prob(empty, []) == 0.0
    assert sequence_log_prob(empty, [1]) == float("-inf")
    assert prefix_beam_search(empty) == [([], 0.0)]
    assert forced_alignment(empty, []) == []
    assert beam_decode(empty_batch)[0].indices == []


# --------------------------------------------------- 6. failures and sample completeness


def test_benchmark_records_failures_and_continues(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from document_intelligence.evaluation import ocr_bench

    _FakeVram.used = 0
    samples = [_sample("a", "d1"), _sample("b", "d1"), _sample("c", "d2"), _sample("d", "d2")]
    _fake_env(monkeypatch, samples)
    monkeypatch.setitem(ocr_bench.SYSTEMS, "flaky",
                        lambda: _FakeSystem("flaky", fail_on="d1", drop="d"))
    out = ocr_bench.run_ocr_benchmark(["d1", "d2"], ["flaky"], repeat=1, out_root=tmp_path,
                                      log=lambda m: None)
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    summ = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert "subprocess died" in run["systems"]["flaky"]["errors"]["d1"]
    d1 = summ["results"]["flaky"]["d1"]["all"]
    d2 = summ["results"]["flaky"]["d2"]["all"]
    assert (d1["pages_processed"], d1["pages_expected"]) == (0, 2)
    assert (d2["pages_processed"], d2["pages_expected"]) == (1, 2)
    assert d2["missing_ids"] == ["d"]

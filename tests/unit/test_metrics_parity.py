"""Metric correctness: hand-computed cases + parity with reference implementations
(pycocotools for mAP, apted for tree edit distance; both dev-only, permissive licenses)."""

import contextlib
import io
import random

import pytest

from document_intelligence.evaluation.metrics.layout import DetBox, GTBox, evaluate_detections
from document_intelligence.evaluation.metrics.structure import (
    field_scores,
    kendall_tau,
    latency_summary,
    percentile,
    reading_order,
)
from document_intelligence.evaluation.metrics.teds import (
    Node,
    _rename,
    table_tree,
    teds,
    tree_edit_distance,
)

# ------------------------------------------------------------------- mAP


def test_map_perfect_and_empty() -> None:
    g = [GTBox("i1", "text", (0, 0, 10, 10)), GTBox("i1", "table", (20, 20, 40, 40))]
    d = [DetBox("i1", "text", (0, 0, 10, 10), 0.9), DetBox("i1", "table", (20, 20, 40, 40), 0.8)]
    r = evaluate_detections(g, d)
    assert r.map50 == pytest.approx(1.0) and r.map50_95 == pytest.approx(1.0)
    assert evaluate_detections(g, []).map50 == 0.0


def _coco_reference(gts: list[GTBox], dets: list[DetBox]) -> tuple[float, float]:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    imgs = sorted({g.image_id for g in gts} | {d.image_id for d in dets})
    cats = sorted({g.category for g in gts} | {d.category for d in dets})
    iid = {k: i + 1 for i, k in enumerate(imgs)}
    cid = {k: i + 1 for i, k in enumerate(cats)}

    def xywh(b: tuple[float, float, float, float]) -> list[float]:
        return [b[0], b[1], b[2] - b[0], b[3] - b[1]]

    ds = {
        "images": [{"id": iid[k], "width": 1000, "height": 1000} for k in imgs],
        "categories": [{"id": cid[k], "name": k} for k in cats],
        "annotations": [{"id": n + 1, "image_id": iid[g.image_id], "category_id": cid[g.category],
                         "bbox": xywh(g.box), "area": (g.box[2] - g.box[0]) * (g.box[3] - g.box[1]),
                         "iscrowd": 0} for n, g in enumerate(gts)],
    }
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO()
        coco.dataset = ds
        coco.createIndex()
        res = coco.loadRes([{"image_id": iid[d.image_id], "category_id": cid[d.category],
                             "bbox": xywh(d.box), "score": d.score} for d in dets])
        ev = COCOeval(coco, res, "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return float(ev.stats[1]), float(ev.stats[0])


@pytest.mark.parametrize("seed", range(8))
def test_map_parity_with_pycocotools(seed: int) -> None:
    rng = random.Random(seed)
    gts, dets = [], []
    for img in range(4):
        for _ in range(rng.randint(1, 6)):
            x, y = rng.uniform(0, 800), rng.uniform(0, 800)
            w, h = rng.uniform(20, 150), rng.uniform(10, 100)
            cat = rng.choice(["text", "table", "figure"])
            gts.append(GTBox(f"im{img}", cat, (x, y, x + w, y + h)))
            if rng.random() < 0.85:  # jittered detection
                j = lambda v, w=w: v + rng.uniform(-0.15, 0.15) * w  # noqa: E731
                dets.append(DetBox(f"im{img}", cat if rng.random() < 0.9 else "figure",
                                   (j(x), j(y), j(x + w), j(y + h)), round(rng.random(), 3)))
        for _ in range(rng.randint(0, 3)):  # false positives
            x, y = rng.uniform(0, 800), rng.uniform(0, 800)
            dets.append(DetBox(f"im{img}", rng.choice(["text", "table"]),
                               (x, y, x + 50, y + 30), round(rng.random(), 3)))
    ours = evaluate_detections(gts, dets)
    ref50, ref5095 = _coco_reference(gts, dets)
    assert ours.map50 == pytest.approx(ref50, abs=1e-6)
    assert ours.map50_95 == pytest.approx(ref5095, abs=1e-6)


# ------------------------------------------------------------------- TEDS


def test_teds_identical_and_content_vs_structure() -> None:
    a = table_tree(2, [(0, 0, 1, 1, "품목"), (0, 1, 1, 1, "금액"), (1, 0, 1, 1, "토너"),
                       (1, 1, 1, 1, "12,000")])
    assert teds(a, a) == pytest.approx(1.0)
    b = table_tree(2, [(0, 0, 1, 1, "품목"), (0, 1, 1, 1, "금액"), (1, 0, 1, 1, "토나"),
                       (1, 1, 1, 1, "12,000")])
    # one char of a 2-char cell differs: rename cost 0.5 over 7 nodes
    assert teds(a, b) == pytest.approx(1 - 0.5 / 7)
    assert teds(a, b, structure_only=True) == pytest.approx(1.0)


def test_teds_span_mismatch_and_missing_row() -> None:
    a = table_tree(2, [(0, 0, 1, 2, "header"), (1, 0, 1, 1, "x"), (1, 1, 1, 1, "y")])
    b = table_tree(2, [(0, 0, 1, 1, "header"), (0, 1, 1, 1, ""), (1, 0, 1, 1, "x"),
                       (1, 1, 1, 1, "y")])
    # rename td(colspan2)->td(colspan1) = 1, insert extra td = 1; max nodes = 7
    assert teds(a, b, structure_only=True) == pytest.approx(1 - 2 / 7)
    c = table_tree(1, [(0, 0, 1, 2, "header")])
    assert teds(a, c, structure_only=True) == pytest.approx(1 - 3 / 6)


def _random_tree(rng: random.Random, depth: int = 0) -> Node:
    tags = ["table", "tr", "td"]
    n = Node(tags[min(depth, 2)], colspan=rng.choice([1, 1, 2]),
             content=rng.choice(["a", "ab", "abc", "", "xyz"]))
    if depth < 2:
        n.children = [_random_tree(rng, depth + 1) for _ in range(rng.randint(0, 3))]
    return n


@pytest.mark.parametrize("seed", range(15))
def test_tree_edit_distance_parity_with_apted(seed: int) -> None:
    from apted import APTED, Config

    rename = _rename(False)

    class Cfg(Config):  # type: ignore[misc]
        def rename(self, a: Node, b: Node) -> float:
            return rename(a, b)

        def children(self, n: Node) -> list[Node]:
            return n.children

    rng = random.Random(seed)
    a, b = _random_tree(rng), _random_tree(rng)
    ref = APTED(a, b, Cfg()).compute_edit_distance()
    assert tree_edit_distance(a, b, rename) == pytest.approx(ref)


# ------------------------------------------------------------ order / fields / stats


def test_reading_order_metric() -> None:
    gt = [(0, 0, 10, 10), (0, 20, 10, 30), (0, 40, 10, 50)]
    same = reading_order(gt, [0, 1, 2], gt, [0, 1, 2])
    assert same.edit_score == 1.0 and same.kendall_tau == 1.0
    swapped = reading_order(gt, [0, 1, 2], gt, [2, 1, 0])
    assert swapped.kendall_tau == -1.0 and swapped.edit_score < 1.0
    missing = reading_order(gt, [0, 1, 2], gt[:2], [0, 1])
    assert missing.edit_score == pytest.approx(2 / 3) and missing.matched == 2
    assert kendall_tau([1, 3, 2]) == pytest.approx(1 / 3)


def test_field_scores() -> None:
    r = field_scores({"total": "12,000원", "date": "2026-01-02"},
                     {"total": "12,000원", "date": "2026-01-03", "extra": "x"})
    assert r.exact_match == {"total": True, "date": False}
    assert r.precision == pytest.approx(1 / 3) and r.recall == pytest.approx(0.5)


def test_percentiles_match_numpy() -> None:
    import numpy as np

    vals = [12.0, 3.5, 7.25, 100.0, 42.0, 8.0, 9.5]
    for q in (50, 95, 99):
        assert percentile(vals, q) == pytest.approx(float(np.percentile(vals, q)))
    s = latency_summary(vals)
    assert s["n"] == 7 and s["p50"] == pytest.approx(9.5)

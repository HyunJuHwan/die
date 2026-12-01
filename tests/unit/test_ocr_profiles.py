"""A-2: data roles, near-duplicate families, leakage report and profile integrity.

The committed manifests are checked without the (git-ignored) data; the integrity check of
``load_profile`` is exercised on a temporary dataset."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from document_intelligence.evaluation import ocr_profiles as op
from document_intelligence.evaluation.ocr_data import OCRSample, doc_group_key

PROFILES = Path(__file__).resolve().parents[2] / "evaluation" / "profiles"


def _e(role: str, group: str, family: str | None = None, img: str | None = None
       ) -> dict[str, str]:
    return {"role": role, "group": group, "family": family or group,
            "image_sha256": img or f"img-{group}-{role}"}


def test_leakage_report_zero_for_disjoint_roles() -> None:
    es = [_e("tuning", "a"), _e("validation", "b"), _e("blind", "c"), _e("legacy", "d")]
    assert op.leakage_report(es)["violations"] == 0


@pytest.mark.parametrize("field", ["group", "family", "image_sha256"])
def test_leakage_report_counts_shared_group_family_or_image(field: str) -> None:
    a = _e("tuning", "a")
    b = _e("blind", "b")
    b[field] = a[field]
    rep = op.leakage_report([a, b])
    assert rep["pairs"]["tuning|blind"][field] == 1
    assert rep["violations"] >= 1


def test_largest_remainder_sums_and_is_deterministic() -> None:
    q = op._largest_remainder(44, op.KDOC_ROLE_SHARE)
    assert sum(q.values()) == 44
    assert q == op._largest_remainder(44, op.KDOC_ROLE_SHARE)
    assert op._largest_remainder(0, op.KDOC_ROLE_SHARE) == dict.fromkeys(op.KDOC_ROLE_SHARE, 0)


def test_union_find_merges_transitively() -> None:
    uf = op._UnionFind()
    uf.union("a", "b")
    uf.union("c", "b")
    assert uf.find("a") == uf.find("c")
    assert uf.find("d") == "d"


def _s(sid: str, tests: list[str]) -> OCRSample:
    return OCRSample(id=sid, dataset="kdoc_ko_v02", image=f"{sid}.png", width=1, height=1,
                     dpi=200, language="ko", kind="Reports", synthetic=False,
                     presence=[{"text": t, "max_diffs": 0, "case_sensitive": True, "id": t}
                               for t in tests])


def test_presence_links_rules() -> None:
    long_ = "가" * 25
    mid1, mid2 = "나" * 15, "다" * 15
    assert op.presence_links(_s("a", [long_]), _s("b", [long_]))
    assert not op.presence_links(_s("a", [mid1]), _s("b", [mid1]))  # one 15-char string
    assert op.presence_links(_s("a", [mid1, mid2]), _s("b", [mid1, mid2]))
    assert op.presence_links(_s("a", ["가 " * 26]), _s("b", ["가" * 26]))  # whitespace ignored


def test_text_containment_and_hamming() -> None:
    assert op.text_containment(set(), {"a"}) == 0.0
    assert op.text_containment({"a", "b"}, {"a", "b", "c", "d"}) == 1.0
    assert op.hamming_hex("ff", "0f") == 4


def test_group_key_normalises_kdoc_url_and_hides_it() -> None:
    a = doc_group_key("kdoc", "https://www.data.go.kr/data/1/fileData.do#")
    b = doc_group_key("kdoc", "HTTPS://www.data.go.kr/data/1/fileData.do")
    assert a == b and len(a) == 16 and "data" not in a


def test_dhash_detects_identical_and_differs(tmp_path: Path) -> None:
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(0)
    a_px = rng.integers(0, 256, (160, 170, 3), dtype=np.uint8)
    Image.fromarray(a_px).save(tmp_path / "a.png")
    Image.fromarray(a_px).save(tmp_path / "b.png")
    Image.fromarray(rng.integers(0, 256, (160, 170, 3), dtype=np.uint8)).save(tmp_path / "c.png")
    a, b, c = (op.dhash_hex(tmp_path / f"{n}.png") for n in "abc")
    assert len(a) == 64  # 256 bits
    assert op.hamming_hex(a, b) == 0
    assert op.hamming_hex(a, c) > op.DHASH_MAX


# ------------------------------------------------------------- committed manifests


def _load(name: str) -> dict[str, object]:
    return json.loads((PROFILES / f"{name}.json").read_text(encoding="utf-8"))


def test_committed_splits_have_no_leakage() -> None:
    sp = json.loads((PROFILES / "splits_v02.json").read_text(encoding="utf-8"))
    rep = op.leakage_report(sp["entries"])
    assert rep["violations"] == 0
    assert sp["leakage"]["violations"] == 0


def test_committed_legacy_full_is_the_v01_full_set() -> None:
    p = _load("legacy_full")
    assert p["pages"] == 112
    assert p["by_dataset"] == {"doclaynet_en": 40, "kdoc_ko": 48, "smoke": 24}
    assert _load("full")["entries"] == p["entries"]


def test_committed_profiles_respect_roles() -> None:
    allowed = {"dev": {"tuning", "legacy"}, "smoke": {"tuning", "legacy"},
               "tuning": {"tuning", "legacy"}, "calibration": {"calibration"},
               "validation": {"validation"}, "blind": {"blind"}}
    for name, roles in allowed.items():
        p = _load(name)
        got = {e["role"] for e in p["entries"]}  # type: ignore[attr-defined]
        assert got <= roles, (name, got)
        legacy_ids = {e["dataset"] for e in p["entries"]  # type: ignore[attr-defined]
                      if e["role"] == "legacy"}
        assert legacy_ids <= {"smoke"}, name  # only synthetic seed-0 pages come from legacy
    assert _load("blind")["sealed"] is True
    assert _load("validation")["access_logged"] is True
    assert _load("smoke")["pages"] == 10


# ------------------------------------------------------------- profile integrity


def test_load_profile_detects_changed_gt_and_image(tmp_path: Path,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    from PIL import Image

    root = tmp_path / "ocr_eval"
    (root / "toy").mkdir(parents=True)
    Image.new("RGB", (8, 8), "white").save(root / "toy" / "p0.png")
    s = OCRSample(id="p0", dataset="toy", image="p0.png", width=8, height=8, dpi=200,
                  language="en", kind="k", synthetic=True, gt_text="hello")
    (root / "toy" / "samples.jsonl").write_text(json.dumps(s.__dict__) + "\n",
                                                encoding="utf-8")
    prof_dir = tmp_path / "profiles"
    prof_dir.mkdir()
    entry = {"dataset": "toy", "id": "p0", "role": "tuning", "group": "g", "family": "g",
             "language": "en", "kind": "k", "gt_sha256": op.gt_sha256(s),
             "image_sha256": op.file_sha256(root / "toy" / "p0.png")}
    (prof_dir / "x.json").write_text(json.dumps({"entries": [entry]}), encoding="utf-8")
    monkeypatch.setattr(op, "PROFILES_DIR", prof_dir)
    import document_intelligence.evaluation.ocr_data as od

    monkeypatch.setattr(od, "OCR_EVAL_DIR", root)
    monkeypatch.setattr(op, "load_samples", lambda d: od.load_samples(d, root))
    monkeypatch.setattr(op, "sample_image_path", lambda smp: root / smp.dataset / smp.image)
    assert [x.id for x in op.load_profile("x")["toy"]] == ["p0"]
    s.gt_text = "hellO"
    (root / "toy" / "samples.jsonl").write_text(json.dumps(s.__dict__) + "\n",
                                                encoding="utf-8")
    with pytest.raises(op.ProfileIntegrityError, match="gt changed"):
        op.load_profile("x")
    s.gt_text = "hello"
    (root / "toy" / "samples.jsonl").write_text(json.dumps(s.__dict__) + "\n",
                                                encoding="utf-8")
    Image.new("RGB", (8, 8), "black").save(root / "toy" / "p0.png")
    with pytest.raises(op.ProfileIntegrityError, match="image changed"):
        op.load_profile("x")


def test_kdoc_v02_pool_selection_excludes_legacy_groups_one_page_per_group() -> None:
    import importlib.util
    import sys

    path = Path(__file__).resolve().parents[2] / "scripts" / "fetch_kdoc_subset.py"
    spec = importlib.util.spec_from_file_location("fetch_kdoc_subset", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fetch_kdoc_subset"] = mod
    spec.loader.exec_module(mod)
    lic = {f"d{i}.pdf": {"source_url": f"https://x/{i // 2}#"} for i in range(12)}
    lic["legacy.pdf"] = {"source_url": "https://x/0"}  # same group as d0/d1 (after '#' strip)
    cats = {n: ("Reports" if i % 3 else "Notices") for i, n in enumerate(sorted(lic))}
    tested = dict.fromkeys(lic, 1)
    tested["d11.pdf"] = 0  # no verified test -> not eligible
    quota = {"Reports": 10, "Notices": 10}
    pool = mod.select_v02_pool(tested, cats, lic, {"legacy.pdf"}, quota)
    groups = [mod.norm_source_url(lic[p]["source_url"]) for p in pool]
    assert "https://x/0" not in groups  # legacy group excluded entirely
    assert len(groups) == len(set(groups))  # one page per group
    assert "d11.pdf" not in pool
    assert pool == mod.select_v02_pool(tested, cats, lic, {"legacy.pdf"}, quota)

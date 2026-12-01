"""Stage A independent review (round 1).

Items: M7 URL normalisation, M8 downloader hashes, M9 dirty detection.

Reproduction tests written before the fixes (they failed on the reviewed code).
Temporary directories, fake systems and monkeypatched module paths only.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("a,b", [
    ("https://www.data.go.kr/data/1/fileData.do#", "https://www.data.go.kr/data/1/fileData.do"),
    ("https://WWW.data.go.kr/data/1/fileData.do", "https://www.data.go.kr/data/1/filedata.do/"),
    ("http://www.data.go.kr/data/1/fileData.do", "https://www.data.go.kr/data/1/fileData.do"),
    ("https://www.data.go.kr/data/1/fileData.do#tab", "https://www.data.go.kr/data/1/fileData.do"),
    ("https://x.kr/d?b=2&a=1", "https://x.kr/d?a=1&b=2"),
    (" https://x.kr/d ", "https://x.kr/d")])
def test_m7_kdoc_group_key_normalises_url_variants(a: str, b: str) -> None:
    from document_intelligence.evaluation.ocr_data import doc_group_key

    assert doc_group_key("kdoc", a) == doc_group_key("kdoc", b)


def test_m7_distinct_urls_stay_distinct_and_fetch_script_shares_normaliser() -> None:
    import importlib.util

    from document_intelligence.evaluation.ocr_data import doc_group_key, normalize_source_url

    assert doc_group_key("kdoc", "https://x.kr/d?a=1") != doc_group_key("kdoc", "https://x.kr/d?a=2")
    spec = importlib.util.spec_from_file_location("fks_r1",
                                                  ROOT / "scripts" / "fetch_kdoc_subset.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fks_r1"] = mod
    spec.loader.exec_module(mod)
    assert mod.norm_source_url is normalize_source_url


def test_m8_downloader_verifies_expected_sha256(tmp_path: Path,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    import hashlib
    import importlib.util

    spec = importlib.util.spec_from_file_location("fks_r1b",
                                                  ROOT / "scripts" / "fetch_kdoc_subset.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fks_r1b"] = mod
    spec.loader.exec_module(mod)
    dest = tmp_path / "x.pdf"
    good = b"%PDF-good"
    monkeypatch.setattr(mod, "_download", lambda name, rev: b"%PDF-tampered")
    with pytest.raises(mod.HashMismatchError):
        mod.fetch_verified("x.pdf", "rev", dest, hashlib.sha256(good).hexdigest())
    assert not dest.exists()
    dest.write_bytes(b"%PDF-tampered")  # an existing file is verified too
    with pytest.raises(mod.HashMismatchError):
        mod.fetch_verified("x.pdf", "rev", dest, hashlib.sha256(good).hexdigest())
    monkeypatch.setattr(mod, "_download", lambda name, rev: good)
    dest.unlink()
    assert mod.fetch_verified("x.pdf", "rev", dest, hashlib.sha256(good).hexdigest()) == "ok"


def test_m9_git_status_failure_is_not_clean(monkeypatch: pytest.MonkeyPatch) -> None:
    import document_intelligence.evaluation.baseline_meta as bm

    def fake_run(*args: str, timeout: float = 10) -> str | None:
        if args[:2] == ("git", "status"):
            return None  # git failed
        return "abc"

    monkeypatch.setattr(bm, "_run", fake_run)
    g = bm.git_info()
    assert g["dirty"] == "unknown" and g["baseline_eligible"] is False

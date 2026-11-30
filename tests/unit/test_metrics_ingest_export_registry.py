from pathlib import Path

import pytest

from document_intelligence.cli.main import main
from document_intelligence.core.ingest.guard import (
    IngestLimits,
    InputTooLargeError,
    UnsupportedInputError,
    inspect_file,
)
from document_intelligence.core.interfaces import (
    AdapterRegistry,
    CommercialStatus,
    DeploymentProfile,
    LicenseGateError,
    ModelAdapter,
    ModelCard,
)
from document_intelligence.evaluation.metrics.text import (
    RateResult,
    cer,
    corpus_rate,
    exact_match,
    levenshtein,
    wer,
)
from document_intelligence.exporters.basic import table_to_markdown, to_markdown
from document_intelligence.schemas import (
    BoundingBox,
    Document,
    ElementStatus,
    Page,
    Provenance,
    Region,
    RegionType,
    SourceInfo,
    Table,
    TableCell,
    TextContent,
    TextSpan,
)

# ------------------------------------------------------------------ metrics


def test_levenshtein_basic() -> None:
    assert levenshtein("kitten", "sitting") == 3
    assert levenshtein("", "abc") == 3


def test_cer_korean_syllable_vs_jamo() -> None:
    # 한 -> 학 : one syllable substitution, but only one jamo (ㄴ->ㄱ) differs.
    syl = cer("한국어", "학국어")
    jamo = cer("한국어", "학국어", unit="jamo")
    assert syl.errors == 1 and syl.reference_length == 3
    assert jamo.errors == 1 and jamo.reference_length == 8
    assert jamo.rate < syl.rate


def test_cer_normalizes_nfd_input() -> None:
    import unicodedata

    assert cer("한국", unicodedata.normalize("NFD", "한국")).errors == 0


def test_wer_and_exact_match() -> None:
    assert wer("총 금액 12,000원", "총 금액 12,000 원").errors == 2
    assert exact_match("Hello  World", "Hello World")


def test_corpus_rate_counts_failures() -> None:
    ok = RateResult(errors=1, reference_length=100)
    failed = RateResult(errors=50, reference_length=50)  # failed doc = full deletion
    assert corpus_rate([ok, failed]) == pytest.approx(51 / 150)


# ------------------------------------------------------------------ ingest


def test_inspect_file_detects_by_magic(tmp_path: Path) -> None:
    f = tmp_path / "x.txt"  # extension is ignored
    f.write_bytes(b"%PDF-1.7\n%...")
    info = inspect_file(f)
    assert info.media_type == "application/pdf" and len(info.sha256) == 64
    png = tmp_path / "a.pdf"
    png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 10)
    assert inspect_file(png).media_type == "image/png"


def test_inspect_file_rejects(tmp_path: Path) -> None:
    f = tmp_path / "evil.pdf"
    f.write_bytes(b"MZ\x90\x00 not a pdf")
    with pytest.raises(UnsupportedInputError):
        inspect_file(f)
    big = tmp_path / "big.png"
    big.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 100)
    with pytest.raises(InputTooLargeError):
        inspect_file(big, IngestLimits(max_file_bytes=10))


def test_cli_inspect_and_version(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    f = tmp_path / "a.png"
    f.write_bytes(b"\x89PNG\r\n\x1a\n")
    assert main(["inspect", str(f)]) == 0
    assert "image/png" in capsys.readouterr().out
    assert main(["version"]) == 0
    bad = tmp_path / "b.bin"
    bad.write_bytes(b"xx")
    assert main(["inspect", str(bad)]) == 2


# ------------------------------------------------------------------ exporters

P = Provenance(producer="t")


def _r(rid: str, t: RegionType, text: str, order: int, **kw: object) -> Region:
    return Region(id=rid, page_index=0, type=t, reading_order=order,
                  bbox=BoundingBox(x0=0, y0=0, x1=1, y1=0.1), provenance=P,
                  spans=[TextSpan(id=rid + "s", text=TextContent(raw=text), provenance=P)]
                  if text else [], **kw)  # type: ignore[arg-type]


def test_markdown_export_order_tables_and_uncertain() -> None:
    table = Table(id="t1", region_id="r3", page_index=0, n_rows=2, n_cols=2, provenance=P,
                  cells=[TableCell(row=r, col=c, text=TextContent(raw=f"{r}{c}"))
                         for r in range(2) for c in range(2)])
    doc = Document(
        id="d",
        source=SourceInfo(sha256="a" * 64, media_type="application/pdf", size_bytes=1,
                          page_count=1),
        pages=[Page(index=0, width_pt=1, height_pt=1, regions=[
            _r("r2", RegionType.PARAGRAPH, "본문", 1, status=ElementStatus.UNCERTAIN),
            _r("r1", RegionType.TITLE, "제목", 0),
            _r("r3", RegionType.TABLE, "", 2),
            _r("r4", RegionType.FOOTER, "footer", 3),
        ])],
        tables=[table],
    )
    md = to_markdown(doc)
    assert md.index("# 제목") < md.index("본문")
    assert "<!-- status: uncertain -->" in md
    assert "| 00 | 01 |" in md and "footer" not in md


def test_merged_cells_export_as_html() -> None:
    t = Table(id="t", region_id="r", page_index=0, n_rows=1, n_cols=2, provenance=P,
              cells=[TableCell(row=0, col=0, col_span=2, text=TextContent(raw="<a&b>"))])
    out = table_to_markdown(t)
    assert out.startswith("<table>") and 'colspan="2"' in out and "&lt;a&amp;b&gt;" in out


# ------------------------------------------------------------------ license gate


class _Fake:
    def __init__(self, status: CommercialStatus) -> None:
        self.card = ModelCard(model_id="fake", version="0", code_license="MIT",
                              weights_license="X", commercial_status=status)
        self._loaded = False

    def load(self) -> None:
        self._loaded = True

    def unload(self) -> None:
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded


def test_registry_enforces_profiles() -> None:
    bench_only = _Fake(CommercialStatus.BENCHMARK_ONLY)
    assert isinstance(bench_only, ModelAdapter)
    product = AdapterRegistry(DeploymentProfile.PRODUCT)
    with pytest.raises(LicenseGateError):
        product.register("m", bench_only)
    product.register("ok", _Fake(CommercialStatus.ALLOWED))
    bench = AdapterRegistry(DeploymentProfile.BENCHMARK)
    bench.register("m", bench_only)
    with pytest.raises(LicenseGateError):
        bench.register("r", _Fake(CommercialStatus.REVIEW))

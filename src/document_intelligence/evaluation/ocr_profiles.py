"""DocOCR v0.2 evaluation profiles, document-level data roles and leakage checks (A-2).

Roles (owner approval §2, 2026-12-01). Every page belongs to exactly one role:

=====================  =====================================================================
``legacy``             v0.1 Full set (smoke 24 + DocLayNet 40 + KDoc 48 = 112 pages). Direct
                       v0.1 ↔ v0.2 comparison and regression. Already used for error analysis,
                       so **not** a blind set.
``tuning``             new real documents for algorithm / parameter search (Dev profile).
``tuning_synthetic``   smoke seed-0 synthetic pages (same templates as the legacy seed-1 pages,
                       so structurally not independent; functional checks only).
``calibration``        confidence calibration (and quantisation calibration where allowed).
``validation``         adoption decisions of experiment candidates; every opening is logged.
``blind``              final blind test, sealed until all defaults are frozen.
``excluded``           pages dropped by the leakage rules (near-duplicate of a legacy page).
=====================  =====================================================================

Document groups: KDoc = normalised ``source_url``; DocLayNet = ``original_filename``; smoke =
``doc_id`` (only hashes are stored). Groups are further merged into *families* when pages are
near-duplicates: identical image SHA-256, 256-bit dHash distance <= ``DHASH_MAX``, PDF
text-layer 8-gram shingle containment >= ``TEXT_CONTAINMENT_MIN`` (KDoc), or shared verified
test strings (one >= 25 chars or two >= 15 chars, whitespace removed). Splits are by family;
the four independent roles (tuning / calibration / validation / blind) must share no group,
family or image (checked by :func:`leakage_report`).

Profiles (``evaluation/profiles/<name>.json``) are fixed page lists with the image SHA-256 and
a GT SHA-256 per page; :func:`load_profile` refuses to run if any of them changed.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from document_intelligence.evaluation.datasets import DATA_DIR, REPO_ROOT
from document_intelligence.evaluation.ocr_data import (
    OCR_EVAL_DIR,
    OCRSample,
    doc_group_key,
    load_samples,
    sample_image_path,
)

PROFILES_DIR = REPO_ROOT / "evaluation" / "profiles"
SPLITS_FILE = PROFILES_DIR / "splits_v02.json"
HELDOUT_LOG = REPO_ROOT / "experiments" / "heldout_access.jsonl"
LEGACY_DATASETS = ("smoke", "doclaynet_en", "kdoc_ko")
V02_DATASETS = ("kdoc_ko_v02", "doclaynet_en_v02")
INDEPENDENT_ROLES = ("tuning", "calibration", "validation", "blind")
SEALED_PROFILES = {"blind"}
LOGGED_PROFILES = {"validation", "blind"}
DHASH_MAX = 24  # of 256 bits (~9 %); distribution in docs/research/OCR_EVALUATION_PROTOCOL.md
TEXT_CONTAINMENT_MIN = 0.3
KDOC_ROLE_SHARE = {"tuning": 1 / 3, "calibration": 1 / 6, "validation": 1 / 4, "blind": 1 / 4}
SPLIT_VERSION = "v02-1"


# ----------------------------------------------------------------------------- hashing


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def gt_sha256(s: OCRSample) -> str:
    """Hash of everything a metric reads from the sample (lines, text, presence tests)."""
    payload = {"gt_lines": s.gt_lines, "gt_text": s.gt_text, "presence": s.presence}
    return sha256_bytes(json.dumps(payload, ensure_ascii=False, sort_keys=True,
                                   separators=(",", ":")).encode("utf-8"))


def dhash_hex(path: Path, n: int = 16) -> str:
    """Difference hash (n×n bits): grey image box-resized to (n+1)×n, bit = right > left."""
    import numpy as np
    from PIL import Image

    with Image.open(path) as im:
        g = np.asarray(im.convert("L").resize((n + 1, n), Image.Resampling.BOX), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return format(int("".join("1" if b else "0" for b in bits), 2), f"0{n * n // 4}x")


def hamming_hex(a: str, b: str) -> int:
    return bin(int(a, 16) ^ int(b, 16)).count("1")


# ----------------------------------------------------------------------------- groups


def _legacy_kdoc_source_urls() -> list[str]:
    sub = json.loads((DATA_DIR / "kdoc_ocrbench_v2" / "subset.json").read_text(encoding="utf-8"))
    return [str(it["source_url"]) for it in sub["items"]]


def group_of(s: OCRSample, *, _kdoc_urls: list[str] | None = None) -> str:
    if "group" in s.meta:
        return str(s.meta["group"])
    if s.dataset in ("smoke", "smoke_calib"):
        return doc_group_key("smoke", s.id.split("#")[0])
    if s.dataset == "kdoc_ko":
        urls = _kdoc_urls if _kdoc_urls is not None else _legacy_kdoc_source_urls()
        return doc_group_key("kdoc", urls[int(s.id.removeprefix("kdoc"))])
    if s.dataset == "doclaynet_en":
        raw = json.loads((OCR_EVAL_DIR / "doclaynet_en_raw" / f"{s.id}.json").read_text(
            encoding="utf-8"))
        return doc_group_key("doclaynet", raw["metadata"]["original_filename"])
    raise KeyError(f"no group rule for dataset {s.dataset}")


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def _presence_keys(s: OCRSample) -> set[str]:
    return {"".join(str(t["text"]).split()) for t in (s.presence or [])}


def presence_links(a: OCRSample, b: OCRSample) -> bool:
    shared = _presence_keys(a) & _presence_keys(b)
    return any(len(k) >= 25 for k in shared) or sum(len(k) >= 15 for k in shared) >= 2


def _kdoc_text_shingles(pdf_names: dict[str, str]) -> dict[str, set[str]]:
    """8-gram character shingles of the PDF text layer (whitespace removed). Pages without a
    text layer (scans) get an empty set and are covered only by dHash / test strings."""
    from document_intelligence.adapters.native.pdfium_reader import open_pdf

    out: dict[str, set[str]] = {}
    for key, name in pdf_names.items():
        with open_pdf(DATA_DIR / "kdoc_ocrbench_v2" / "pdfs" / name) as pdf:
            tp = pdf[0].get_textpage()
            t = "".join(tp.get_text_range().split())
            tp.close()
        out[key] = {t[i:i + 8] for i in range(len(t) - 7)} if len(t) >= 50 else set()
    return out


def text_containment(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


# ----------------------------------------------------------------------------- splits


def _key(s: OCRSample) -> str:
    return f"{s.dataset}/{s.id}"


def _largest_remainder(n: int, shares: dict[str, float]) -> dict[str, int]:
    raw = {k: n * v for k, v in shares.items()}
    out = {k: int(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: (-(raw[k] - out[k]), k))[: n - sum(out.values())]:
        out[k] += 1
    return out


def build_splits(text_layer: bool = True) -> dict[str, Any]:
    """Assign every page of the legacy and v0.2 sets to one role (deterministic)."""
    samples: list[OCRSample] = [s for d in (*LEGACY_DATASETS, *V02_DATASETS)
                                for s in load_samples(d)]
    kdoc_urls = _legacy_kdoc_source_urls()
    info: dict[str, dict[str, Any]] = {}
    for s in samples:
        img = sample_image_path(s)
        info[_key(s)] = {"dataset": s.dataset, "id": s.id, "language": s.language,
                         "kind": s.kind, "group": group_of(s, _kdoc_urls=kdoc_urls),
                         "image_sha256": file_sha256(img), "gt_sha256": gt_sha256(s),
                         "dhash256": dhash_hex(img)}
    uf = _UnionFind()
    for v in info.values():
        uf.union("g:" + v["group"], "g:" + v["group"])
    links: list[dict[str, Any]] = []

    def link(a: str, b: str, reason: str, value: float) -> None:
        links.append({"a": a, "b": b, "reason": reason, "value": round(value, 3)})
        uf.union("g:" + info[a]["group"], "g:" + info[b]["group"])

    keys = sorted(info)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if info[a]["group"] == info[b]["group"]:
                continue
            if info[a]["image_sha256"] == info[b]["image_sha256"]:
                link(a, b, "image_sha256", 1.0)
                continue
            d = hamming_hex(info[a]["dhash256"], info[b]["dhash256"])
            if d <= DHASH_MAX:
                link(a, b, "dhash256", d)
    by_key = {_key(s): s for s in samples}
    kd = [k for k in keys if info[k]["dataset"] in ("kdoc_ko", "kdoc_ko_v02")]
    for i, a in enumerate(kd):
        for b in kd[i + 1:]:
            if info[a]["group"] != info[b]["group"] and presence_links(by_key[a], by_key[b]):
                link(a, b, "shared_test_strings", 1.0)
    if text_layer:
        names = _kdoc_pdf_names()
        sh = _kdoc_text_shingles({k: names[k] for k in kd})
        for i, a in enumerate(kd):
            for b in kd[i + 1:]:
                c = text_containment(sh[a], sh[b])
                if info[a]["group"] != info[b]["group"] and c >= TEXT_CONTAINMENT_MIN:
                    link(a, b, "text_layer_containment", c)
    for v in info.values():
        v["family"] = uf.find("g:" + v["group"])[2:]
    # roles ---------------------------------------------------------------------------
    legacy_fams = {v["family"] for v in info.values() if v["dataset"] in LEGACY_DATASETS}
    for v in info.values():
        if v["dataset"] in LEGACY_DATASETS:
            v["role"] = "legacy"
        elif v["family"] in legacy_fams:
            v["role"] = "excluded"
            v["excluded_reason"] = "near-duplicate family of a legacy page"
    # smoke seed 0 pages are also the synthetic tuning pool (they stay in the legacy set)
    for s in load_samples("smoke"):
        if s.meta.get("split") == "tuning":
            info[_key(s)]["also"] = "tuning_synthetic"
    # KDoc v0.2: families stratified by category, salted-hash order, largest remainder
    fam_cat: dict[str, str] = {}
    for k in sorted(info):
        v = info[k]
        if v["dataset"] == "kdoc_ko_v02" and "role" not in v:
            fam_cat.setdefault(v["family"], v["kind"])
    fam_role: dict[str, str] = {}
    for cat in sorted(set(fam_cat.values())):
        fams = sorted((f for f, c in fam_cat.items() if c == cat),
                      key=lambda f: sha256_bytes(f"v02-role:{f}".encode()))
        q = _largest_remainder(len(fams), KDOC_ROLE_SHARE)
        i = 0
        for role in INDEPENDENT_ROLES:
            for f in fams[i:i + q[role]]:
                fam_role[f] = role
            i += q[role]
    # DocLayNet v0.2: per source document. Collections of the legacy set: biggest document
    # -> tuning, next -> validation (alternating); a collection absent from the legacy set
    # (japanese_laws) -> blind. No English calibration document is left (limitation).
    legacy_cols = {"manuals", "patents_euv_sensitivity", "patents_ep"}
    dln = [v for v in info.values() if v["dataset"] == "doclaynet_en_v02" and "role" not in v]
    raw_col = {s.id: str(s.meta.get("collection")) for s in load_samples("doclaynet_en_v02")}
    by_col: dict[str, Counter[str]] = defaultdict(Counter)
    for v in dln:
        by_col[raw_col[v["id"]]][v["family"]] += 1
    for col, fams_c in by_col.items():
        order = sorted(fams_c, key=lambda f: (-fams_c[f], f))
        for i, f in enumerate(order):
            fam_role[f] = (("tuning", "validation")[i % 2] if col in legacy_cols else "blind")
    for v in info.values():
        if "role" not in v:
            v["role"] = fam_role[v["family"]]
    entries = [info[k] for k in sorted(info)]
    return {"version": SPLIT_VERSION, "rules": {
        "dhash_max_of_256": DHASH_MAX, "text_containment_min": TEXT_CONTAINMENT_MIN,
        "presence_link": "one shared test string >= 25 chars or two >= 15 (no whitespace)",
        "kdoc_role_share": KDOC_ROLE_SHARE, "kdoc_role_order": "sha256('v02-role:'+family)",
        "doclaynet": "per document; legacy collections: largest -> tuning, next -> validation;"
                     " new collection -> blind"},
        "near_duplicate_links": links, "entries": entries,
        "leakage": leakage_report(entries)}


def _kdoc_pdf_names() -> dict[str, str]:
    ds = DATA_DIR / "kdoc_ocrbench_v2"
    out: dict[str, str] = {}
    for f, d, pre in (("subset.json", "kdoc_ko", "kdoc"), ("pool_v02.json", "kdoc_ko_v02",
                                                          "kdv2-")):
        for k, it in enumerate(json.loads((ds / f).read_text(encoding="utf-8"))["items"]):
            out[f"{d}/{pre}{k:03d}"] = str(it["pdf"])
    return out


def leakage_report(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Overlaps that must be zero between the independent roles (and against legacy)."""
    roles = (*INDEPENDENT_ROLES, "legacy")
    by_role: dict[str, dict[str, set[str]]] = {r: {"group": set(), "family": set(),
                                                    "image_sha256": set()} for r in roles}
    for e in entries:
        if e["role"] in by_role:
            for f in ("group", "family", "image_sha256"):
                by_role[e["role"]][f].add(e[f])
    out: dict[str, Any] = {"pairs": {}}
    total = 0
    for i, a in enumerate(roles):
        for b in roles[i + 1:]:
            ov = {f: len(by_role[a][f] & by_role[b][f]) for f in ("group", "family",
                                                                   "image_sha256")}
            out["pairs"][f"{a}|{b}"] = ov
            total += sum(ov.values())
    imgs = Counter(e["image_sha256"] for e in entries)
    out["image_sha256_duplicates"] = sum(1 for n in imgs.values() if n > 1)
    out["violations"] = total + out["image_sha256_duplicates"]
    return out


# ----------------------------------------------------------------------------- profiles


def _pick(entries: list[dict[str, Any]], n: int, salt: str) -> list[dict[str, Any]]:
    return sorted(entries, key=lambda e: sha256_bytes(f"{salt}:{e['dataset']}/{e['id']}"
                                                      .encode()))[:n]


def _per(entries: Iterable[dict[str, Any]], field: str, cap: int, salt: str
         ) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in entries:
        groups[str(e[field])].append(e)
    return [x for k in sorted(groups) for x in _pick(groups[k], cap, f"{salt}:{k}")]


PROFILE_DOC = {
    "legacy_full": "v0.1 Full = Legacy Regression (112 pages: smoke 24, DocLayNet 40, KDoc 48)",
    "full": "alias of legacy_full (final CPU/GPU comparison, v0.1 vs v0.2)",
    "dev": "Development: KDoc tuning 7/category + DocLayNet tuning <=8/document + smoke "
           "seed-0 12 (synthetic). Algorithm and parameter search, GPU first",
    "smoke": "10 pages taken from dev (ko 4, en 3, mixed 3) for quick regression",
    "tuning": "every tuning-role page (+ smoke seed-0)",
    "calibration": "calibration role (KDoc only; KDoc use for calibration needs license/policy"
                   " confirmation, D1 — do not use until confirmed)",
    "validation": "validation role; every run is logged in experiments/heldout_access.jsonl",
    "blind": "Final Blind Test (KDoc blind + DocLayNet blind <=20 pages); sealed",
}


def build_profiles(splits: dict[str, Any]) -> dict[str, dict[str, Any]]:
    es = splits["entries"]
    legacy = [e for e in es if e["role"] == "legacy"]
    synth = [e for e in es if e.get("also") == "tuning_synthetic"]
    k_t = [e for e in es if e["dataset"] == "kdoc_ko_v02" and e["role"] == "tuning"]
    d_t = [e for e in es if e["dataset"] == "doclaynet_en_v02" and e["role"] == "tuning"]
    dev = _per(k_t, "kind", 7, "dev") + _per(d_t, "family", 8, "dev") + synth
    sm_k = _pick([e for e in dev if e["dataset"] == "kdoc_ko_v02"], 2, "smoke")
    sm_d = _pick([e for e in dev if e["dataset"] == "doclaynet_en_v02"], 2, "smoke")
    sm_s = (_pick([e for e in synth if e["language"] == "ko"], 2, "smoke")
            + _pick([e for e in synth if e["language"] == "en"], 1, "smoke")
            + _pick([e for e in synth if e["language"] == "mixed"], 3, "smoke"))
    role = {r: [e for e in es if e["role"] == r] for r in INDEPENDENT_ROLES}
    blind = ([e for e in role["blind"] if e["dataset"] == "kdoc_ko_v02"]
             + _pick([e for e in role["blind"] if e["dataset"] == "doclaynet_en_v02"], 20,
                     "blind"))
    sets = {"legacy_full": legacy, "full": legacy, "dev": dev, "smoke": sm_k + sm_d + sm_s,
            "tuning": role["tuning"] + synth, "calibration": role["calibration"],
            "validation": role["validation"], "blind": blind}
    out = {}
    for name, ents in sets.items():
        ents = sorted(ents, key=lambda e: (e["dataset"], e["id"]))
        out[name] = {
            "name": name, "split_version": SPLIT_VERSION, "description": PROFILE_DOC[name],
            "sealed": name in SEALED_PROFILES, "access_logged": name in LOGGED_PROFILES,
            "pages": len(ents), "groups": len({e["group"] for e in ents}),
            "families": len({e["family"] for e in ents}),
            "by_dataset": dict(sorted(Counter(e["dataset"] for e in ents).items())),
            "by_language": dict(sorted(Counter(e["language"] for e in ents).items())),
            "by_kind": dict(sorted(Counter(e["kind"] for e in ents).items())),
            "entries": [{k: e[k] for k in ("dataset", "id", "role", "group", "family",
                                           "language", "kind", "image_sha256", "gt_sha256")}
                        for e in ents]}
    return out


def write_all(text_layer: bool = True) -> dict[str, Any]:
    splits = build_splits(text_layer=text_layer)
    PROFILES_DIR.mkdir(parents=True, exist_ok=True)
    _dump(SPLITS_FILE, splits)
    profiles = build_profiles(splits)
    for name, p in profiles.items():
        _dump(PROFILES_DIR / f"{name}.json", p)
    return {"leakage": splits["leakage"], "roles": dict(Counter(e["role"] for e in
                                                               splits["entries"])),
            "profiles": {n: {"pages": p["pages"], "groups": p["groups"]}
                         for n, p in profiles.items()}}


def _dump(path: Path, obj: Any) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(obj, ensure_ascii=False, indent=1) + "\n")


def profile_path(name: str) -> Path:
    return PROFILES_DIR / f"{name}.json"


def profile_sha256(name: str) -> str:
    return file_sha256(profile_path(name))


class ProfileIntegrityError(RuntimeError):
    pass


def load_profile(name: str, *, verify: bool = True) -> dict[str, list[OCRSample]]:
    """Samples of a profile grouped by dataset, in manifest order. With ``verify`` every page's
    image SHA-256 and GT SHA-256 must match the committed manifest."""
    prof = json.loads(profile_path(name).read_text(encoding="utf-8"))
    cache: dict[str, dict[str, OCRSample]] = {}
    out: dict[str, list[OCRSample]] = defaultdict(list)
    bad: list[str] = []
    for e in prof["entries"]:
        ds = e["dataset"]
        if ds not in cache:
            cache[ds] = {s.id: s for s in load_samples(ds)}
        s = cache[ds].get(e["id"])
        if s is None:
            bad.append(f"{ds}/{e['id']}: missing")
            continue
        if verify:
            if gt_sha256(s) != e["gt_sha256"]:
                bad.append(f"{ds}/{e['id']}: gt changed")
            if file_sha256(sample_image_path(s)) != e["image_sha256"]:
                bad.append(f"{ds}/{e['id']}: image changed")
        out[ds].append(s)
    if bad:
        raise ProfileIntegrityError(f"profile {name}: {len(bad)} problem(s): {bad[:5]}")
    return dict(out)


def profile_groups(name: str) -> dict[tuple[str, str], str]:
    """(dataset, id) -> document group (for group bootstrap)."""
    prof = json.loads(profile_path(name).read_text(encoding="utf-8"))
    return {(e["dataset"], e["id"]): e["group"] for e in prof["entries"]}


def log_heldout_access(profile: str, run_id: str, purpose: str, systems: list[str]) -> None:
    _append_access({"scope": f"profile:{profile}", "profile": profile,
                    "profile_sha256": profile_sha256(profile), "run_id": run_id,
                    "purpose": purpose, "systems": systems})


def _append_access(rec: dict[str, Any]) -> None:
    from datetime import UTC, datetime

    HELDOUT_LOG.parent.mkdir(parents=True, exist_ok=True)
    rec = {"at": datetime.now(UTC).isoformat(timespec="seconds"), **rec}
    with HELDOUT_LOG.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ------------------------------------------------------------- held-out guard (review C1)

SEALED_ROLES = {"blind"}  # Final Blind Test: never used unless explicitly unsealed
LOGGED_ROLES = {"validation"}  # adoption decisions: every use needs a purpose and is logged
_ROLE_CACHE: dict[tuple[str, float], dict[tuple[str, str], str]] = {}


def role_index() -> dict[tuple[str, str], str]:
    """(dataset, id) -> role from the committed split file (cached per file mtime)."""
    p = SPLITS_FILE
    try:
        key = (str(p), p.stat().st_mtime)
    except FileNotFoundError:
        return {}
    if key not in _ROLE_CACHE:
        sp = json.loads(p.read_text(encoding="utf-8"))
        _ROLE_CACHE.clear()
        _ROLE_CACHE[key] = {(e["dataset"], e["id"]): e["role"] for e in sp["entries"]}
    return _ROLE_CACHE[key]


def heldout_filter(dataset: str, samples: list[OCRSample], *, unseal_blind: str | None,
                   purpose: str | None) -> tuple[list[OCRSample], dict[str, int], list[str]]:
    """Guard for every path that loads a whole dataset by name (not through a profile).

    Pages whose split role is sealed (``blind``) are dropped unless ``unseal_blind`` gives a
    reason; logged roles (``validation``) are dropped unless a ``purpose`` is given. Returns
    (kept samples, {role: excluded count}, roles that were included and must be logged)."""
    roles = role_index()
    kept: list[OCRSample] = []
    excluded: dict[str, int] = {}
    included: set[str] = set()
    for s in samples:
        role = roles.get((dataset, s.id))
        allowed = ((role not in SEALED_ROLES or bool(unseal_blind))
                   and (role not in LOGGED_ROLES or bool(purpose)))
        if allowed:
            kept.append(s)
            if role in SEALED_ROLES | LOGGED_ROLES:
                included.add(str(role))
        else:
            excluded[str(role)] = excluded.get(str(role), 0) + 1
    return kept, excluded, sorted(included)


def log_dataset_access(dataset: str, roles: list[str], run_id: str, purpose: str,
                       systems: list[str]) -> None:
    for role in roles:
        _append_access({"scope": f"dataset:{dataset}:{role}", "run_id": run_id,
                        "purpose": purpose, "systems": systems,
                        "splits_sha256": file_sha256(SPLITS_FILE)})


def drop_sealed_rows(rows: list[dict[str, Any]], unseal_reason: str | None = None
                     ) -> tuple[list[dict[str, Any]], int]:
    """Analysis entry points (compare, error analysis, rescore views) never read sealed
    (Final Blind) rows unless an unseal reason is given."""
    if unseal_reason:
        return rows, 0
    roles = role_index()
    kept = [r for r in rows if roles.get((r["dataset"], r["id"])) not in SEALED_ROLES]
    return kept, len(rows) - len(kept)


def assert_not_sealed(dataset: str, sample_id: str) -> None:
    if role_index().get((dataset, sample_id)) in SEALED_ROLES:
        raise PermissionError(f"{dataset}/{sample_id} belongs to the sealed Final Blind Test")


def group_drift(entries: list[dict[str, Any]]) -> list[tuple[str, str, str, str]]:
    """Entries whose committed group no longer equals the group recomputed from the data with
    the current normalisation rules (review M7): (dataset, id, committed, current)."""
    by_ds: dict[str, dict[str, OCRSample]] = {}
    out: list[tuple[str, str, str, str]] = []
    for e in entries:
        ds = e["dataset"]
        if ds not in by_ds:
            by_ds[ds] = {s.id: s for s in load_samples(ds)}
        s = by_ds[ds].get(e["id"])
        if s is None:
            continue
        cur = group_of(s)
        if cur != e["group"]:
            out.append((ds, e["id"], e["group"], cur))
    return out


__all__ = ["build_profiles", "build_splits", "leakage_report", "load_profile", "write_all"]

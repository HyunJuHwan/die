"""Debug images for one DocOCR page (no web UI; files on disk).

    01_input.png          original page
    02_det_input.png      detector input after resize (de-normalised tensor)
    03_prob_map.png       DB probability map (colour map) + 03b overlay on the input
    04_binary_kernels.png binarised map (thresh) with fitted kernel rectangles (pre-unclip)
    05_polygons.png       final quads on the original with index and box score
    06_crops.png          rectified crops (as fed to the recogniser) with text + confidence
    07_recognition.png    page with boxes coloured by recognition confidence and text
    08_gt_compare.png     ground truth vs prediction (if GT is given) + mismatch list
    result.json           lines, scores, per-stage timings (no file paths)

Text is drawn with NanumGothic (OFL-1.1, data/assets/fonts) when available so Hangul renders.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from document_intelligence.evaluation.datasets import DATA_DIR

if TYPE_CHECKING:
    from document_intelligence.evaluation.metrics.ocr import GTLineBox
    from document_intelligence.pipeline.dococr import PageOCRResult

FONT = DATA_DIR / "assets" / "fonts" / "NanumGothic-Regular.ttf"


def _font(size: int) -> Any:
    from PIL import ImageFont

    try:
        return ImageFont.truetype(str(FONT), size)
    except OSError:
        return ImageFont.load_default()


def _conf_color(c: float) -> tuple[int, int, int]:
    if c >= 0.9:
        return (0, 160, 0)
    if c >= 0.7:
        return (230, 140, 0)
    return (220, 0, 0)


def _poly(draw: Any, quad: Any, color: tuple[int, int, int], width: int = 2) -> None:
    pts = [(float(x), float(y)) for x, y in quad]
    draw.line([*pts, pts[0]], fill=color, width=width)


def save_debug_bundle(out_dir: Path, image: object, result: PageOCRResult,
                      gt: list[GTLineBox] | None = None) -> list[Path]:
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw

    from document_intelligence.ocr.preprocess import bgr_to_rgb, denormalize_chw, ensure_bgr_u8

    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    bgr = ensure_bgr_u8(image)
    rgb = Image.fromarray(bgr_to_rgb(bgr))
    h, w = bgr.shape[:2]
    fsize = max(12, int(h / 110))
    font = _font(fsize)

    def save(img: Any, name: str) -> None:
        p = out_dir / name
        img.save(p)
        written.append(p)

    save(rgb, "01_input.png")
    dbg = result.debug
    if dbg is not None and dbg.det_input is not None and dbg.prob_map is not None:
        det_in = denormalize_chw(dbg.det_input[0])  # BGR (ImageNet stats applied to BGR)
        save(Image.fromarray(bgr_to_rgb(det_in)), "02_det_input.png")
        prob_u8 = np.clip(dbg.prob_map * 255, 0, 255).astype(np.uint8)
        heat = cv2.applyColorMap(prob_u8, cv2.COLORMAP_JET)
        save(Image.fromarray(bgr_to_rgb(heat)), "03_prob_map.png")
        overlay = cv2.addWeighted(det_in, 0.55, heat, 0.45, 0)
        save(Image.fromarray(bgr_to_rgb(overlay)), "03b_prob_overlay.png")
        binary = Image.fromarray(((dbg.prob_map > 0.3) * 255).astype(np.uint8)).convert("RGB")
        d = ImageDraw.Draw(binary)
        for k in dbg.kernel_quads_model:
            if k is not None:
                _poly(d, k, (255, 0, 0), 1)
        save(binary, "04_binary_kernels.png")

    poly_img = rgb.copy()
    d = ImageDraw.Draw(poly_img)
    for i, ln in enumerate(result.lines):
        _poly(d, ln.quad, (0, 90, 255), 2)
        x, y = ln.quad[0]
        d.text((float(x), float(y) - fsize - 2), f"{i}:{ln.det_score:.2f}", fill=(0, 90, 255),
               font=_font(max(10, fsize - 4)))
    save(poly_img, "05_polygons.png")

    if dbg is not None and dbg.crops:
        tiles = []
        line_by_quad = {tuple(np.round(ln.quad, 3).ravel()): ln for ln in result.lines}
        for c in dbg.crops[:80]:
            crop = Image.fromarray(bgr_to_rgb(c.image))
            scale = 48 / max(1, crop.height)
            crop = crop.resize((max(1, int(crop.width * scale)), 48))
            hit = line_by_quad.get(tuple(np.round(c.quad, 3).ravel()))
            label = f"{hit.text}  [{hit.rec_score:.3f}]" if hit else "(dropped)"
            tw = int(font.getlength(label)) + 10 if hasattr(font, "getlength") else 400
            tile = Image.new("RGB", (max(crop.width, tw) + 8, 48 + fsize + 10), "white")
            tile.paste(crop, (4, 2))
            ImageDraw.Draw(tile).text((4, 52), label, font=font,
                                      fill=_conf_color(hit.rec_score) if hit else (120, 120, 120))
            tiles.append(tile)
        if tiles:
            gw = min(2400, max(t.width for t in tiles))
            grid = Image.new("RGB", (gw, sum(t.height for t in tiles)), (235, 235, 235))
            y = 0
            for t in tiles:
                grid.paste(t.crop((0, 0, min(t.width, gw), t.height)), (0, y))
                y += t.height
            save(grid, "06_crops.png")

    rec_img = rgb.copy()
    d = ImageDraw.Draw(rec_img, "RGBA")
    for ln in result.lines:
        col = _conf_color(ln.rec_score)
        _poly(d, ln.quad, col, 2)
        x0, y0, _, _ = ln.bbox
        d.rectangle([x0, y0 - fsize - 4, x0 + font.getlength(ln.text) + 6, y0],
                    fill=(255, 255, 255, 200))
        d.text((x0 + 3, y0 - fsize - 3), ln.text, fill=col, font=font)
    save(rec_img, "07_recognition.png")

    if gt is not None:
        save(_gt_compare(rgb, result, gt, font, fsize), "08_gt_compare.png")

    (out_dir / "result.json").write_text(json.dumps({
        "size": [w, h], "timings_ms": result.timings_ms,
        "det_stats": vars(result.det_stats), "rec_batches": result.rec_batches,
        "lines": [{"quad": np.round(ln.quad, 2).tolist(), "text": ln.text,
                   "text_raw": ln.text_raw, "det_score": ln.det_score,
                   "rec_score": ln.rec_score, "rec_score_min": ln.rec_score_min,
                   "char_scores": [round(c, 4) for c in ln.char_scores], "flags": ln.flags}
                  for ln in result.lines]}, ensure_ascii=False, indent=1), encoding="utf-8")
    written.append(out_dir / "result.json")
    return written


def _gt_compare(rgb: Any, result: PageOCRResult, gt: list[GTLineBox], font: Any,
                fsize: int) -> Any:
    from PIL import Image, ImageDraw

    from document_intelligence.evaluation.metrics.ocr import PredLineBox, match, norm_text

    pred = [PredLineBox(ln.quad.tolist(), ln.text, ln.rec_score) for ln in result.lines]
    pairs = match(gt, pred)
    mg = {i: j for i, j, _ in pairs}
    mp = {j for _, j, _ in pairs}
    img = rgb.copy()
    d = ImageDraw.Draw(img)
    errors: list[str] = []
    for i, g in enumerate(gt):
        if i in mg:
            ok = norm_text(g.text) == norm_text(pred[mg[i]].text)
            _poly(d, pred[mg[i]].quad, (0, 170, 0) if ok else (240, 140, 0), 3)
            if not ok:
                errors.append(f"[{i}] GT  : {norm_text(g.text)}")
                errors.append(f"     PRED: {norm_text(pred[mg[i]].text)}")
        else:
            _poly(d, g.quad, (200, 0, 200), 3)  # missed
            errors.append(f"[{i}] MISSED: {norm_text(g.text)}")
    for j, p in enumerate(pred):
        if j not in mp:
            _poly(d, p.quad, (230, 0, 0), 3)  # false positive (or granularity mismatch)
            errors.append(f"FP: {norm_text(p.text)}")
    panel_w = int(img.width * 0.8)
    lines = errors[: int(img.height / (fsize + 4)) - 3] or ["(no errors)"]
    canvas = Image.new("RGB", (img.width + panel_w, img.height), "white")
    canvas.paste(img, (0, 0))
    dp = ImageDraw.Draw(canvas)
    dp.text((img.width + 10, 5), "green=correct  orange=text error  magenta=missed  red=FP",
            fill=(0, 0, 0), font=font)
    for k, t in enumerate(lines):
        dp.text((img.width + 10, 10 + (k + 1) * (fsize + 4)), t, fill=(0, 0, 0), font=font)
    return canvas

"""作れなかった窓の撮り足しの依頼（`recorder retake <棟>`。12/2 追加）。

外壁の読み係が数えた窓（data/reports/<棟>/gaiheki_<面>.json の段 rows × 列 columns）と、道具が作った窓
（out/facade/<棟>/<面>/final.json）を面ごとに突き合わせ、作れなかった升（段 1 つ × 列 1 つ）を出す。隣り合う升を
「なぜ作れなかったか」が同じものどうしで四角にまとめ、撮影の依頼（どの面の・どの範囲を・なぜ・どう撮るか）にする。

使うのは道具が自分で持っている記録だけ（正解は使わない）：
  - 読み係の報告：段の高さと見た写真（rows[].photos）、列の位置（columns）、例外（exceptions）、
    分からない所（unknown_areas）、写真ごとの手前の物（not_this_face）、使えないとした写真（photo_alignment の usable: false）
  - 面の画像（out/facade/<棟>/<面>/<写真>.json と _mask.png）：写真ごとに面のどこが使えるか（登録から作った物）と視点
  - 窓の段の記録：detections.json（検出器の箱）・fused.json（写真をまたいだ束）・refined.json と final.json の dropped
  - 窓を作る時の確かめ（facade._verify_candidate_on_view）を、作れなかった升でやり直した結果

「数えた窓」が窓の数と対応しない所（窓の段でない段・例外・段や列の外の広い帯）は依頼にせず「数えられなかった所」に分ける。
「なぜ」は記録から言える事だけを書く（写っている写真の枚数・読み係が書いた手前の物・道具の確かめの結果）。言えなければ
「なぜかは記録から言えない」と書く。依頼の形は棟 JSON の requests（kind・face・what・where・why・status・to）に、
範囲は coverage の依頼と同じ s0・s1・z0・z1（面の m）にそろえる。棟 JSON には書かない（out/<棟>/retake_<棟>.json・.md）。
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from . import facade as FA
from .registry import compass8

MIN_N = 2                 # 窓は 2 枚以上の写真で縁を確かめた物だけ作る（facade.refine の min_n の既定）
CELL_COVER = 0.9          # 升の 9 割以上が面の画像の使える所に入れば「丸ごと写る」（facade._verify_candidate_on_view と同じ）
PART_COVER = 0.2          # 2 割以上なら「一部写る」
OCCLUDE_FRAC = 0.3        # 読み係の書いた手前の物が升の 3 割以上に重なれば、その写真ではこの升が隠れるとみなす
SPAN = 1.5                # 作った窓の幅か高さが升の 1.5 倍＋読みの誤差を超えたら「升にまたがる窓」
# 読み係の not_this_face のうち、手前にあって壁を隠す物（壁の上の影・映り込み・照り返し・背景は隠さない）
OCCLUDER_WORDS = ("木", "ポール", "植え込み", "植栽", "車", "人", "街灯", "電柱", "看板", "柵", "フェンス", "自転車")
NOT_OCCLUDER_WORDS = ("影", "映", "照り返し", "背景")


# ------------------------------------------------------------------ 読み係の数え（段 × 列）

def _col_ranges(cols_doc: dict) -> list[tuple[float, float]]:
    """列の左右の縁（m）。facade._gaiheki_candidates と同じ順（edges_m → centers_read と窓の幅 → 個数・始まり・間隔）。"""
    out: list[tuple[float, float]] = []
    if isinstance(cols_doc.get("edges_m"), list) and cols_doc["edges_m"]:
        for c in cols_doc["edges_m"]:
            if c.get("s0") is not None and c.get("s1") is not None:
                out.append((float(c["s0"]), float(c["s1"])))
    elif isinstance(cols_doc.get("centers_read"), list) and cols_doc["centers_read"]:
        ww = float(cols_doc.get("window_width_m") or (float(cols_doc.get("pitch") or 3.0) * 0.6))
        out = [(float(sc) - ww / 2, float(sc) + ww / 2) for sc in cols_doc["centers_read"]]
    elif cols_doc.get("count") and cols_doc.get("s_first_center") is not None and cols_doc.get("pitch"):
        pitch = float(cols_doc["pitch"])
        ww = float(cols_doc.get("window_width_m") or (pitch * 0.6))
        sc0 = float(cols_doc["s_first_center"])
        out = [(sc0 + i * pitch - ww / 2, sc0 + i * pitch + ww / 2) for i in range(int(cols_doc["count"]))]
    return sorted(out)


def _rect(d: dict) -> dict | None:
    if all(d.get(k) is not None for k in ("s0", "s1", "z0", "z1")):
        return {k: float(d[k]) for k in ("s0", "s1", "z0", "z1")}
    return None


def _inter(a: dict, b: dict) -> float:
    return (max(0.0, min(a["s1"], b["s1"]) - max(a["s0"], b["s0"]))
            * max(0.0, min(a["z1"], b["z1"]) - max(a["z0"], b["z0"])))


def _area(a: dict) -> float:
    return max(0.0, a["s1"] - a["s0"]) * max(0.0, a["z1"] - a["z0"])


def counted_grid(report: dict) -> dict:
    """読み係の報告から、数えた升（段 × 列）と、数えに入らない所を出す。
    升の作り方は facade._gaiheki_candidates（作る側の候補）と同じ：kind が window の段 × 列、例外に半分以上かかる升は外す。"""
    cols = _col_ranges(report.get("columns") or {})
    rows_all = [r for r in (report.get("rows") or []) if isinstance(r, dict)]
    rows = sorted([r for r in rows_all if r.get("kind") == "window" and r.get("z0") is not None and r.get("z1") is not None],
                  key=lambda r: float(r["z0"]))
    excs = [(e, _rect(e)) for e in (report.get("exceptions") or []) if isinstance(e, dict)]
    cells, uncounted = [], []
    for ri, r in enumerate(rows, 1):
        z0, z1 = float(r["z0"]), float(r["z1"])
        for ci, (s0, s1) in enumerate(cols, 1):
            c = {"row": ri, "row_name": r.get("name") or f"段{ri}", "col": ci, "s0": s0, "s1": s1, "z0": z0, "z1": z1,
                 "reader_photos": list(r.get("photos") or []), "reader_how_sure": r.get("how_sure")}
            if z1 - z0 < FA.BOX_LIMITS["h"][0] or s1 - s0 < FA.BOX_LIMITS["w"][0]:
                c["skip"] = "升が小さすぎる（窓の箱の下限より小さい）"
            else:
                ex = next((e for e, er in excs if er and _inter(c, er) > 0.5 * _area(c)), None)
                if ex is not None:
                    c["skip"] = f"読み係の例外「{ex.get('what')}」に半分以上かかる"
            cells.append(c)
    for r in rows_all:
        if r.get("kind") != "window":
            uncounted.append({"what": r.get("name"), "kind": "row", "reader_kind": r.get("kind"),
                              "s0": None, "s1": None, "z0": r.get("z0"), "z1": r.get("z1"),
                              "why": f"読み係はこの段を窓の段として数えていない（kind: {r.get('kind')}）",
                              "reader_note": r.get("note") or ""})
    for e, er in excs:
        n_in = sum(1 for c in cells if c.get("skip", "").startswith(f"読み係の例外「{e.get('what')}」"))
        uncounted.append({"what": e.get("what"), "kind": "exception", **(er or {"s0": None, "s1": None, "z0": None, "z1": None}),
                          "why": "読み係が例外として書いた所（段 × 列の数えに入れない）"
                                 + (f"。数えの升 {n_in} 個をここで外した" if n_in else ""),
                          "reader_note": e.get("note") or ""})
    for u in report.get("unknown_areas") or []:
        if isinstance(u, dict) and _rect(u) is None:      # 範囲の閉じない「分からない所」（例：段 9 より上）は数えの外
            if any(x["kind"] == "row" and x["z0"] == u.get("z0") for x in uncounted):
                continue
            uncounted.append({"what": u.get("what"), "kind": "unknown_area", "s0": u.get("s0"), "s1": u.get("s1"),
                              "z0": u.get("z0"), "z1": u.get("z1"), "why": "読み係が分からない（unknown）とした所",
                              "reader_note": u.get("why") or ""})
    return {"rows": rows, "cols": cols, "cells": cells, "uncounted": uncounted}


def _band_gaps(face_rect: list[float], rows: list[dict], cols: list[tuple[float, float]], uncounted: list[dict]) -> list[dict]:
    """段や列の外に残る広い帯（窓 1 段・1 列分の間隔より広い）。窓が無いのか数えていないのかは記録から分からない。"""
    out = []
    L0, L1, g, top = face_rect
    if len(rows) >= 2:
        pitch_z = float(np.median(np.diff([(float(r["z0"]) + float(r["z1"])) / 2 for r in rows])))
    else:
        pitch_z = None
    if len(cols) >= 2:
        pitch_s = float(np.median(np.diff([(a + b) / 2 for a, b in cols])))
    else:
        pitch_s = None
    covered_z = [(float(x["z0"]), float(x["z1"])) for x in uncounted
                 if x["kind"] in ("row", "unknown_area") and x.get("z0") is not None and x.get("z1") is not None]
    covered_full = [x for x in uncounted if x.get("s0") is not None and x.get("z0") is not None and x.get("z1") is not None]

    def _covered(a, b, spans):
        tot = sum(max(0.0, min(b, y1) - max(a, y0)) for y0, y1 in spans)
        return tot >= 0.5 * (b - a)

    if rows and pitch_z:
        lo, hi = float(rows[0]["z0"]), float(rows[-1]["z1"])
        open_top = any(x["kind"] in ("row", "unknown_area") and x.get("z1") is None and x.get("z0") is not None
                       and float(x["z0"]) >= hi - 0.5 for x in uncounted)
        for a, b, name in ((g, lo, "一番下の段より下"), (hi, top, "一番上の段より上")):
            if b - a > pitch_z and not _covered(a, b, covered_z) and not (name.endswith("上") and open_top):
                out.append({"what": name, "kind": "band", "s0": L0, "s1": L1, "z0": round(a, 2), "z1": round(b, 2),
                            "why": f"読み係の段がここに無い（高さ {b - a:.1f} m、段の間隔 {pitch_z:.1f} m より広い）。"
                                   "窓が無いのか数えていないのかは記録から分からない", "reader_note": ""})
    if cols and pitch_s and rows:
        z_lo, z_hi = float(rows[0]["z0"]), float(rows[-1]["z1"])
        for a, b, name in ((L0, cols[0][0], "一番左の列より左"), (cols[-1][1], L1, "一番右の列より右")):
            if b - a > pitch_s:
                spans = [(float(x["s0"]), float(x["s1"])) for x in covered_full
                         if _inter({"s0": x["s0"], "s1": x["s1"], "z0": x["z0"], "z1": x["z1"]},
                                   {"s0": a, "s1": b, "z0": z_lo, "z1": z_hi}) > 0]
                if not _covered(a, b, spans):
                    out.append({"what": name, "kind": "band", "s0": round(a, 2), "s1": round(b, 2), "z0": round(z_lo, 2),
                                "z1": round(z_hi, 2),
                                "why": f"読み係の列がここに無い（幅 {b - a:.1f} m、列の間隔 {pitch_s:.1f} m より広い）。"
                                       "窓が無いのか数えていないのかは記録から分からない", "reader_note": ""})
    return out


# ------------------------------------------------------------------ 作った窓を升に割り当てる

def assign_made(cells: list[dict], made: list[dict], tol: float) -> dict:
    """作った窓を升に割り当てる。窓の中心が升（読みの誤差 tol だけ広げた）に入り、升より大きすぎない物を、
    中心の近い升に 1 つ。幅か高さが升の SPAN 倍＋tol を超える窓は「升にまたがる窓」とし、中心が入る升に印を付ける。"""
    live = [c for c in cells if not c.get("skip")]
    spanning, outside, doubles = [], [], []
    for w in made:
        ws, wz = w["s1"] - w["s0"], w["z1"] - w["z0"]
        cs, cz = (w["s0"] + w["s1"]) / 2, (w["z0"] + w["z1"]) / 2
        hits = [c for c in live if c["s0"] - tol <= cs <= c["s1"] + tol and c["z0"] - tol <= cz <= c["z1"] + tol]
        inside = [c for c in live if w["s0"] - tol <= (c["s0"] + c["s1"]) / 2 <= w["s1"] + tol
                  and w["z0"] - tol <= (c["z0"] + c["z1"]) / 2 <= w["z1"] + tol]
        c = min(hits, key=lambda c: abs((c["s0"] + c["s1"]) / 2 - cs) + abs((c["z0"] + c["z1"]) / 2 - cz)) if hits else None
        fits = c is not None and ws <= SPAN * (c["s1"] - c["s0"]) + tol and wz <= SPAN * (c["z1"] - c["z0"]) + tol
        if c is None and len(inside) == 1:
            c, fits = inside[0], True
        if not fits:
            if len(inside) >= 2:        # 升の大きさに合わず、いくつもの升にまたがる窓
                for x in inside:
                    x.setdefault("spanned_by", []).append(w["id"])
                spanning.append({"id": w["id"], "s0": w["s0"], "s1": w["s1"], "z0": w["z0"], "z1": w["z1"],
                                 "n_photos": w.get("n_photos"), "cells": [[x["row"], x["col"]] for x in inside]})
                continue
            if c is None:               # 升の無い所の窓（1 階のガラス・扉など）は数えの外
                outside.append({"id": w["id"], "s0": w["s0"], "s1": w["s1"], "z0": w["z0"], "z1": w["z1"],
                                "n_photos": w.get("n_photos")})
                continue
        if c.get("made"):
            doubles.append({"cell": [c["row"], c["col"]], "ids": [c["made"], w["id"]]})
            continue
        c["made"] = w["id"]
        c["made_rect"] = {k: w[k] for k in ("s0", "s1", "z0", "z1")}
    return {"spanning": spanning, "outside": outside, "doubles": doubles}


# ------------------------------------------------------------------ 面の画像（写真ごとに使える所）

def _px_rect(meta: dict, r: dict, shape) -> tuple[int, int, int, int, float]:
    """面の m の四角 → 画像の px の四角（画像の内に切った物）と、切る前の面積（px²）。"""
    ppm = float(meta["px_per_m"])
    x0 = (r["s0"] - meta["origin_m"]["s"]) * ppm
    x1 = (r["s1"] - meta["origin_m"]["s"]) * ppm
    y0 = (meta["origin_m"]["z_top"] - r["z1"]) * ppm
    y1 = (meta["origin_m"]["z_top"] - r["z0"]) * ppm
    full = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    H, W = shape[:2]
    return (max(0, int(round(x0))), max(0, int(round(y0))), min(W, int(round(x1))), min(H, int(round(y1))), full)


def cover_frac(meta: dict, mask: np.ndarray, r: dict) -> float:
    """面の四角 r のうち、その写真の面の画像で使える所（mask）に入る割合。画像の外は使えない所と数える。"""
    x0, y0, x1, y1, full = _px_rect(meta, r, mask.shape)
    if full <= 0 or x1 <= x0 or y1 <= y0:
        return 0.0
    return float(mask[y0:y1, x0:x1].sum()) / full


def cut_side(meta: dict, mask: np.ndarray, r: dict) -> dict:
    """その写真が四角 r を丸ごと写さない時、どちら側が切れているか（写る所の上端・下端・左端・右端、面の m）。"""
    ppm = float(meta["px_per_m"])
    H, W = mask.shape[:2]
    o_s, z_top = meta["origin_m"]["s"], meta["origin_m"]["z_top"]
    xa, xb = max(0, int((r["s0"] - o_s) * ppm)), min(W, int((r["s1"] - o_s) * ppm))
    ya, yb = max(0, int((z_top - r["z1"]) * ppm)), min(H, int((z_top - r["z0"]) * ppm))
    out: dict = {}
    if xb > xa:                                 # r の左右の幅の中で、写る所の上端と下端
        ys = np.nonzero(mask[:, xa:xb].any(axis=1))[0]
        if ys.size:
            out["top_z"] = round(z_top - ys.min() / ppm, 1)
            out["bottom_z"] = round(z_top - (ys.max() + 1) / ppm, 1)
    if yb > ya:                                 # r の上下の幅の中で、写る所の左端と右端
        xs = np.nonzero(mask[ya:yb, :].any(axis=0))[0]
        if xs.size:
            out["left_s"] = round(o_s + xs.min() / ppm, 1)
            out["right_s"] = round(o_s + (xs.max() + 1) / ppm, 1)
    sides = []
    if out.get("top_z") is not None and out["top_z"] < r["z1"] - 0.3:
        sides.append("上")
    if out.get("bottom_z") is not None and out["bottom_z"] > r["z0"] + 0.3:
        sides.append("下")
    if out.get("left_s") is not None and out["left_s"] > r["s0"] + 0.3:
        sides.append("左")
    if out.get("right_s") is not None and out["right_s"] < r["s1"] - 0.3:
        sides.append("右")
    if not out:
        sides.append("全部")
    out["sides"] = sides
    return out


def load_views(fdir: Path, with_images: bool = True) -> list[dict]:
    import cv2

    views = []
    for mj in sorted(fdir.glob("*.json")):
        if mj.name in FA.RESULT_FILES:
            continue
        try:
            meta = json.loads(mj.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if "mask" not in meta or "origin_m" not in meta or not (fdir / meta["mask"]).exists():
            continue
        mask = cv2.imdecode(np.fromfile(str(fdir / meta["mask"]), np.uint8), cv2.IMREAD_GRAYSCALE) > 0
        v = {"photo": meta["photo"], "meta": meta, "mask": mask}
        if with_images and meta.get("image") and (fdir / meta["image"]).exists():
            bgr = cv2.imdecode(np.fromfile(str(fdir / meta["image"]), np.uint8), cv2.IMREAD_COLOR)
            if bgr is not None:
                v["bgr"] = bgr
                v["gray"] = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        views.append(v)
    return views


def recheck_cell(v: dict, c: dict) -> tuple[str | None, dict | None]:
    """窓を作る時の確かめ（facade._verify_candidate_on_view）を、この升でやり直す。
    返り値の 1 つ目："ok"＝窓と認める、"green"＝升の中が緑（facade が木の葉とみなす色）、"no"＝窓の 4 辺の縁か、
    中が周りより暗いことが確かめられない、None＝画像が無い。2 つ目は "ok" の時の縁（面の m）。"""
    import warnings

    if "bgr" not in v:
        return None, None
    with warnings.catch_warnings():         # 灰色（使えない所）だけの列の平均の警告は、確かめの結果に関係しない
        warnings.simplefilter("ignore", RuntimeWarning)
        hit = FA._verify_candidate_on_view(v["gray"], v["bgr"], v["mask"], v["meta"], c)
    if hit is not None:
        return "ok", hit
    x0, y0, x1, y1, _ = _px_rect(v["meta"], c, v["mask"].shape)
    patch = v["bgr"][y0:y1, x0:x1].astype(np.float32)
    if patch.size and float(np.mean(patch[:, :, 1] - np.maximum(patch[:, :, 0], patch[:, :, 2]))) > FA.RECOVER_MAX_GREEN:
        return "green", None
    return "no", None


# ------------------------------------------------------------------ 作れなかった升ごとの事実と訳

def _occluders(report: dict) -> list[dict]:
    out = []
    for x in report.get("not_this_face") or []:
        r = _rect(x) if isinstance(x, dict) else None
        w = str(x.get("what") or "") if isinstance(x, dict) else ""
        if r and any(k in w for k in OCCLUDER_WORDS) and not any(k in w for k in NOT_OCCLUDER_WORDS):
            out.append({"photo": x.get("photo"), "what": w, **r})
    return out


def cell_facts(c: dict, views: list[dict], bad: dict[str, str], occl: list[dict], unknowns: list[dict],
               boxes: list[dict], fused: list[dict], dropped_rects: list[dict]) -> dict:
    """作れなかった升 1 つについて、記録から言える事を集める。"""
    f: dict = {"views_whole": [], "views_part": [], "views_excluded": [], "hidden_by": [], "recheck": {}}
    hits = []
    for v in views:
        fr = cover_frac(v["meta"], v["mask"], c)
        if v["photo"] in bad:
            if fr >= CELL_COVER:
                f["views_excluded"].append({"photo": v["photo"], "why": bad[v["photo"]]})
            continue
        if fr >= CELL_COVER:
            f["views_whole"].append(v["photo"])
            rc, hit = recheck_cell(v, c)
            if rc:
                f["recheck"][v["photo"]] = rc
            if hit:
                hits.append(hit)
        elif fr >= PART_COVER:
            f["views_part"].append({"photo": v["photo"], "frac": round(fr, 2)})
    if len(hits) >= 2:      # facade.recover_windows と同じ：縁の写真どうしのばらつきが大きければ同じ窓とみなさない
        f["recheck_sd_max_m"] = round(max(float(np.std([h[k] for h in hits], ddof=1)) for k in FA.EDGES), 3)
    a = _area(c)
    for o in occl:
        if _inter(c, o) >= OCCLUDE_FRAC * a and (o["photo"] in f["views_whole"] or o["photo"] in ("all", None)):
            f["hidden_by"].append({"photo": o["photo"], "what": o["what"]})
    for u in unknowns:
        if _inter(c, u) >= 0.5 * a:
            f["unknown_area"] = {"what": u.get("what"), "why": u.get("why") or ""}
    det = sorted({b["photo"] for b in boxes if b.get("photo") not in bad and _inter(c, b) >= 0.5 * min(_area(c), _area(b))
                  and _area(b) <= 2.5 * a})
    f["detected_in"] = det
    one = [w["id"] for w in fused if w.get("n_photos") == 1 and FA.iou_m(c, w) >= FA.MATCH_IOU]
    if one:
        f["fused_one_photo"] = one
    dr = [d for d in dropped_rects if FA.iou_m(c, d) >= FA.MATCH_IOU]
    if dr:
        f["dropped"] = [{"id": d["id"], "why": d["why"]} for d in dr]
    return f


def reason_of(c: dict, min_n: int) -> str:
    """作れなかった訳の種類（記録から言える物を、強い順に 1 つ）。
    few_photos：丸ごと写る使える写真が min_n 枚未満／hidden：手前の物か緑で、隠れずに写る写真が min_n 枚未満／
    merged：作った窓がいくつもの升にまたがる／dropped：一度作ったが並びの整えで外した／not_confirmed：写真はあるが確かめられなかった"""
    f = c["facts"]
    whole = f["views_whole"]
    if len(whole) < min_n:
        return "few_photos"
    hid = {h["photo"] for h in f["hidden_by"]}
    if any(h["photo"] in ("all", None) for h in f["hidden_by"]):
        hid = set(whole)
    hid |= {p for p, r in f["recheck"].items() if r == "green"}
    if f.get("unknown_area") or len([p for p in whole if p not in hid]) < min_n:
        return "hidden"
    if c.get("spanned_by"):
        return "merged"
    if f.get("dropped"):
        return "dropped"
    return "not_confirmed"


# ------------------------------------------------------------------ 升を四角にまとめて依頼の文にする

def sub_reason(c: dict, min_n: int) -> str | None:
    """not_confirmed の中身（道具の確かめをやり直した結果から）：none_ok／one_ok（min_n 枚に届かない）／sd（食い違う）／unknown。"""
    if c["reason"] != "not_confirmed":
        return None
    f = c["facts"]
    ok = [p for p, r in f["recheck"].items() if r == "ok"]
    if len(ok) == 0:
        return "none_ok"
    if len(ok) < min_n:
        return "one_ok"
    if (f.get("recheck_sd_max_m") or 0.0) > FA.RECOVER_MAX_SD:
        return "sd"
    return "unknown"


def signature(c: dict) -> tuple:
    """同じ依頼にまとめる升の印：訳が同じで、撮り方が同じになる物。"""
    f = c["facts"]
    r = c["reason"]
    if r == "few_photos":
        return (r, tuple(sorted(f["views_whole"])))
    if r == "hidden":
        return (r, tuple(sorted({h["what"].split("（")[0] for h in f["hidden_by"]})), bool(f.get("unknown_area")))
    if r == "merged":
        return (r, tuple(sorted(c.get("spanned_by") or [])))
    return (r, c.get("sub"))


def group_cells(cells: list[dict]) -> list[list[dict]]:
    """同じ印の升を、段と列の続く四角にまとめる（左下から、右へ伸ばしてから上へ伸ばす）。"""
    key = {(c["row"], c["col"]): c for c in cells}
    left = set(key)
    groups = []
    for rc in sorted(key):
        if rc not in left:
            continue
        r0, c0 = rc
        s = signature(key[rc])
        c1 = c0
        while (r0, c1 + 1) in left and signature(key[(r0, c1 + 1)]) == s:
            c1 += 1
        r1 = r0
        while all((r1 + 1, cc) in left and signature(key[(r1 + 1, cc)]) == s for cc in range(c0, c1 + 1)):
            r1 += 1
        g = [key[(rr, cc)] for rr in range(r0, r1 + 1) for cc in range(c0, c1 + 1)]
        for x in g:
            left.discard((x["row"], x["col"]))
        groups.append(g)
    return groups


def _names(xs) -> str:
    xs = list(xs)
    return "・".join(xs) if xs else "なし"


def _span_names(g: list[dict], key: str, name_key: str | None = None) -> str:
    idx = sorted({c[key] for c in g})
    if name_key:
        nm = {c[key]: c[name_key] for c in g}
        return nm[idx[0]] if len(idx) == 1 else f"{nm[idx[0]]}〜{nm[idx[-1]]}"
    return f"列 {idx[0]}" if len(idx) == 1 else f"列 {idx[0]}〜{idx[-1]}"


def _cam(meta: dict, frame: dict | None) -> dict | None:
    """面の画像の視点（登録から）→ 面からの距離と、面に沿った位置 s（m）。"""
    C = meta.get("camera_xyz")
    if not C or not frame:
        return None
    p0, p1 = np.array(frame["from"], float), np.array(frame["to"], float)
    u = (p1 - p0) / np.linalg.norm(p1 - p0)
    n = np.array([u[1], -u[0]])
    d = np.array(C[:2], float) - p0
    return {"dist_m": round(float(abs(d @ n)), 1), "s_m": round(float(d @ u), 1)}


def _bbox(g: list[dict]) -> dict:
    return {"s0": min(c["s0"] for c in g), "s1": max(c["s1"] for c in g),
            "z0": min(c["z0"] for c in g), "z1": max(c["z1"] for c in g)}


LABELS = {"few_photos": "写真 {n} 枚だけ", "hidden": "手前の物で隠れる", "merged": "窓が分かれない", "dropped": "作ったが外した",
          ("not_confirmed", "none_ok"): "確かめられず", ("not_confirmed", "one_ok"): "窓と認めたのは 1 枚",
          ("not_confirmed", "sd"): "写真どうし食い違う", ("not_confirmed", "unknown"): "訳は記録に無い"}


def rect_sentences(g: list[dict], views_by: dict, bad: dict, ground: float, min_n: int, made_rects: dict,
                   frame: dict | None) -> tuple[list[str], list[str], dict]:
    """1 つの四角（升の組）について、なぜ（記録から言える事）とどう撮るかの文と、絵の札などの付け足し。"""
    rect = _bbox(g)
    c0 = g[0]
    reason, f0 = c0["reason"], c0["facts"]
    whole = sorted(f0["views_whole"])
    reader_ph = sorted({p for c in g for p in c["reader_photos"]})
    why: list[str] = []
    how: list[str] = []
    extra: dict = {}
    excl = sorted({e["photo"] for c in g for e in c["facts"]["views_excluded"]})
    excl_why = {e["photo"]: e["why"] for c in g for e in c["facts"]["views_excluded"]}
    rc_all: dict[str, set] = {}
    for c in g:
        for p, r in c["facts"]["recheck"].items():
            rc_all.setdefault(r, set()).add(p)
    if reason == "few_photos":
        if len(reader_ph) <= 1:
            why.append(f"読み係もこの段を {_names(reader_ph)} の {len(reader_ph)} 枚でしか見ていない")
        why.append(f"道具が使える写真でこの範囲の窓が丸ごと写るのは {len(whole)} 枚（{_names(whole)}）。"
                   f"窓は {min_n} 枚以上の写真で縁を確かめた物だけ作る")
        if whole:
            n_ok = sum(1 for c in g if all(c["facts"]["recheck"].get(p) == "ok" for p in whole))
            n_gr = sum(1 for c in g if any(c["facts"]["recheck"].get(p) == "green" for p in whole))
            why.append(f"{_names(whole)} では、道具の確かめ（窓の 4 辺の縁と、中が周りより暗いこと）で {len(g)} か所のうち "
                       f"{n_ok} か所を窓と認める" + (f"（{n_gr} か所は升の中が緑で、木の葉とみなした）" if n_gr else ""))
        others = [p for p in sorted(views_by) if p not in whole and p not in bad]
        cuts = {p: cut_side(views_by[p]["meta"], views_by[p]["mask"], rect) for p in others}
        tops = sorted(p for p, cu in cuts.items() if "上" in cu["sides"])
        lefts = sorted(p for p, cu in cuts.items() if "左" in cu["sides"])
        rights = sorted(p for p, cu in cuts.items() if "右" in cu["sides"])
        if tops:
            tz = max(cuts[p].get("top_z") or 0.0 for p in tops)
            why.append(f"ほかの写真 {_names(tops)} はこの高さまで写っていない（写る上端は高い物でも {tz - ground:.1f} m）")
        side = ([f"{_names(lefts)} は左側"] if lefts else []) + ([f"{_names(rights)} は右側"] if rights else [])
        if side:
            why.append("ほかの写真のうち " + "、".join(side) + "が写っていない")
        if excl:
            heads = "／".join(f"{p}：{(excl_why[p] or '').split('。')[0][:40]}" for p in excl)
            why.append(f"{_names(excl)} にも写るが、読み係が使えない写真として外した（{heads}）")
        need = max(1, min_n - len(whole))
        how.append(f"この範囲の窓が丸ごと入る写真を、{_names(whole)} と違う位置からもう {need} 枚以上" if whole
                   else f"この範囲の窓が丸ごと入る写真を、位置を変えて {min_n} 枚")
        for p in whole:
            cm = _cam(views_by[p]["meta"], frame) if p in views_by else None
            if cm:
                how.append(f"参考：{p} は面から約 {cm['dist_m']:.0f} m・面に沿って {cm['s_m']:.0f} m の所から撮った")
        if tops:
            how.append("ほかの写真は上が切れているので、上の段まで入るよう面から離れるか見上げて撮る")
        elif lefts and not rights and not tops:
            how.append("ほかの写真は左が切れているので、左の端まで入る位置から撮る")
        elif rights and not lefts and not tops:
            how.append("ほかの写真は右が切れているので、右の端まで入る位置から撮る")
        extra["cut"] = {p: cuts[p]["sides"] for p in others}
        label = LABELS["few_photos"].format(n=len(whole))
    elif reason == "hidden":
        hid = sorted({(h["photo"], h["what"]) for c in g for h in c["facts"]["hidden_by"]})
        green = sorted(rc_all.get("green") or [])
        ua = f0.get("unknown_area")
        if ua:
            why.append(f"読み係の記録：「{ua['what']}」は {ua['why']}".rstrip("。"))
        if hid:
            what_set = sorted({w for _, w in hid})
            why.append(f"読み係の記録では、写真 {_names(sorted({p for p, _ in hid}))} でここに手前の物（{'・'.join(what_set)}）が重なる")
        if green:
            why.append(f"道具の確かめでは、写真 {_names(green)} で升の中が緑（木の葉とみなす色）")
        hidden_ph = {p for p, _ in hid} | set(green)
        if any(p in ("all", None) for p, _ in hid):
            hidden_ph |= set(whole)
        clean = [p for p in whole if p not in hidden_ph]
        why.append(f"丸ごと写る写真は {len(whole)} 枚（{_names(whole)}）、手前の物に隠れずに写るのは {len(clean)} 枚"
                   f"（窓は {min_n} 枚以上で確かめる）")
        words = sorted({w.split("（")[0] for _, w in hid}) or (["木"] if green else ["手前の物"])
        how.append(f"{'・'.join(words)}が重ならない位置から、この範囲が丸ごと入る写真を"
                   + (f"もう {max(1, min_n - len(clean))} 枚以上" if clean else f" {min_n} 枚（位置を変えて）"))
        label = LABELS["hidden"]
    elif reason == "merged":
        ids = sorted({i for c in g for i in c.get("spanned_by") or []})
        dims = [f"{i}（幅 {made_rects[i]['s1'] - made_rects[i]['s0']:.1f} m・高さ {made_rects[i]['z1'] - made_rects[i]['z0']:.1f} m）"
                for i in ids if i in made_rects]
        why.append(f"作った窓 {'・'.join(dims)}が数えた升のいくつにもまたがり、1 つずつの窓に分かれていない")
        why.append(f"丸ごと写る写真は {len(whole)} 枚（{_names(whole)}）")
        how.append(f"この範囲に寄って、窓が 1 つずつ分かれて写る写真を {min_n} 枚（位置を変えて）")
        label = LABELS["merged"]
    elif reason == "dropped":
        ds = sorted({(d["id"], d["why"]) for c in g for d in c["facts"].get("dropped", [])})
        why.append("一度作ったが、並びの整えで外した（" + "／".join(f"{i}：{w}" for i, w in ds) + "）")
        why.append(f"丸ごと写る写真は {len(whole)} 枚（{_names(whole)}）")
        how.append(f"この範囲に寄って、窓の縁がはっきり写る写真を {min_n} 枚（位置を変えて）")
        label = LABELS["dropped"]
    else:
        sub = c0.get("sub")
        ok = sorted(rc_all.get("ok") or [])
        det = sorted({p for c in g for p in c["facts"]["detected_in"]})
        why.append(f"丸ごと写る写真は {len(whole)} 枚（{_names(whole)}）あるが、{min_n} 枚以上で窓を確かめられなかった")
        if sub in ("none_ok", "one_ok"):
            no = sorted(set(whole) - set(ok))
            why.append(f"道具の確かめ（窓の 4 辺の縁と、中が周りより暗いこと）を今この升でやり直すと、窓と認めるのは "
                       f"{len(ok)} 枚（{_names(ok)}）。{_names(no)} では縁か明暗差が足りない")
            extra["tail"] = "なぜ縁や明暗差が出ないのかは記録から言えない"
        elif sub == "sd":
            sd = max(c["facts"].get("recheck_sd_max_m") or 0.0 for c in g)
            why.append(f"確かめでは {_names(ok)} で窓と認めるが、写真どうしで縁のばらつき（標準偏差）が {sd * 100:.1f} cm あり、"
                       f"同じ窓とみなさなかった（{FA.RECOVER_MAX_SD * 100:.0f} cm まで）")
        else:
            why.append(f"確かめを今この升でやり直すと {_names(ok)} で窓と認める。作られなかった訳は記録から言えない")
        why.append(f"検出器が窓の箱を出した写真は {len(det)} 枚（{_names(det)}）" if det else "検出器はどの写真でも窓の箱を出していない")
        how.append(f"この範囲を正面寄りから、今の写真より大きく写るように、位置を変えて {min_n} 枚")
        label = LABELS[("not_confirmed", sub)]
    extra["label"] = label
    return why, how, extra


MARKS = "①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳"


def _merge_text(per: list[list[str]], marks: list[str]) -> str:
    """四角ごとの文を、全部に共通の文と、四角ごとに違う文（①…の印付き）に分けてつなぐ。"""
    common = [s for s in per[0] if all(s in p for p in per[1:])]
    parts = list(common)
    if len(per) > 1:
        for m, p in zip(marks, per):
            ex = [s for s in p if s not in common]
            if ex:
                parts.append(m + "：" + "。".join(ex))
    return "。".join(parts) + "。" if parts else ""


def build_request(fid: str, face_name: str, end_word: str, ground: float, groups: list[list[dict]], views_by: dict,
                  bad: dict, frame: dict | None, min_n: int, made_rects: dict) -> dict:
    """同じ印の四角（1 つ以上）を 1 件の依頼にする。形は棟 JSON の requests ＋ coverage の範囲（s0・s1・z0・z1）。"""
    groups = sorted(groups, key=lambda g: (-len(g), -_bbox(g)["z1"], _bbox(g)["s0"]))
    marks = [MARKS[i] if i < len(MARKS) else f"({i + 1})" for i in range(len(groups))]
    rects, whys, hows, tails = [], [], [], []
    for m, g in zip(marks, groups):
        why, how, extra = rect_sentences(g, views_by, bad, ground, min_n, made_rects, frame)
        r = _bbox(g)
        rects.append({"mark": m if len(groups) > 1 else "", **{k: round(v, 2) for k, v in r.items()},
                      "rows": _span_names(g, "row", "row_name"), "cols": _span_names(g, "col"),
                      "n_rows": len({c["row"] for c in g}), "n_cols": len({c["col"] for c in g}), "n_windows": len(g),
                      "label": extra["label"], "photos_whole": sorted(g[0]["facts"]["views_whole"]),
                      "cells": [{"row": c["row"], "col": c["col"], **{k: round(c[k], 2) for k in ("s0", "s1", "z0", "z1")}}
                                for c in g]})
        whys.append(why)
        hows.append(how)
        tails.append(extra.get("tail"))
    n = sum(r["n_windows"] for r in rects)

    def place(r):
        return (f"{r['rows']} × {r['cols']}（{end_word}端から {r['s0']:.1f}〜{r['s1']:.1f} m・"
                f"高さ {r['z0'] - ground:.1f}〜{r['z1'] - ground:.1f} m、{r['n_windows']} か所）")

    if len(rects) == 1:
        r = rects[0]
        where = (f"{fid} 面（{face_name}）の{end_word}端（from）から {r['s0']:.1f}〜{r['s1']:.1f} m・"
                 f"高さ（地面から）{r['z0'] - ground:.1f}〜{r['z1'] - ground:.1f} m（{r['rows']} × {r['cols']}）")
    else:
        where = f"{fid} 面（{face_name}）の {len(rects)} か所：" + "、".join(r["mark"] + place(r) for r in rects)
    why_txt = f"読み係はここに窓を {n} か所数えたが、道具は作れなかった。" + _merge_text(whys, marks)
    for tl in dict.fromkeys(t for t in tails if t):
        why_txt += tl + "。"
    how_txt = _merge_text(hows, marks)
    bb = _bbox([{k: r[k] for k in ("s0", "s1", "z0", "z1")} for r in rects])
    req = {"id": None, "kind": "photo", "face": fid, "status": "open", "to": "staff", "by": "retake",
           "reason": groups[0][0]["reason"], "sub": groups[0][0].get("sub"), "label": rects[0]["label"],
           "what": f"{fid} 面の作れなかった窓 {n} か所（" + "、".join(f"{r['mark']}{r['rows']} × {r['cols']}" for r in rects)
                   + "）が写る写真",
           "where": where, "why": why_txt, "how": how_txt,
           **{k: round(v, 2) for k, v in bb.items()}, "n_windows": n, "rects": rects,
           "photos_whole": sorted({p for r in rects for p in r["photos_whole"]})}
    req["text"] = f"{where} の窓 {n} か所が作れなかった。{why_txt} → {how_txt}"
    return req


# ------------------------------------------------------------------ 本体

def _jload(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def retake(bid: str, root: Path = Path("."), faces: list[str] | None = None, min_n: int = MIN_N,
           tol: float | None = None, with_images: bool = True) -> dict:
    """棟 bid の面ごとに、数えた窓と作った窓を突き合わせ、作れなかった窓の撮り足しの依頼を返す（書かない）。"""
    root = Path(root)
    b = _jload(root / "data" / "buildings" / f"{bid}.json") or {}
    fmap = {f["id"]: f for f in b.get("faces") or [] if isinstance(f, dict) and f.get("id")}
    vdoc = _jload(root / "out" / "facade" / bid / "views.json") or {}
    vrect = {f["face"]: f.get("rect") for f in vdoc.get("faces") or []}
    res = {"building": bid, "made_by": "retake（recorder）", "made_at": datetime.now().isoformat(timespec="seconds"),
           "rules": {"min_n": min_n, "cell_cover": CELL_COVER, "occlude_frac": OCCLUDE_FRAC, "span": SPAN,
                     "match": "作った窓の中心が、読みの誤差だけ広げた升に入れば、その升の窓（近い升に 1 つ）",
                     "truth_used": False},
           "faces": [], "requests": []}
    fdirs = sorted(p for p in (root / "out" / "facade" / bid).glob("*") if p.is_dir())
    for fdir in fdirs:
        fid = fdir.name
        if faces and fid not in faces:
            continue
        rp = root / "data" / "reports" / bid / f"gaiheki_{fid}.json"
        report = _jload(rp)
        final = _jload(fdir / "final.json")
        if report is None or final is None:
            res["faces"].append({"face": fid, "skipped": "読み係の報告か final.json が無い",
                                 "report": str(rp), "final": str(fdir / "final.json")})
            continue
        t = float(report.get("reading_error_m") or 0.3) if tol is None else float(tol)
        grid = counted_grid(report)
        made = final.get("windows") or []
        asg = assign_made(grid["cells"], made, t)
        bad = {a["photo"]: (a.get("note") or "") for a in report.get("photo_alignment") or []
               if isinstance(a, dict) and a.get("usable") is False}
        views = load_views(fdir, with_images=with_images)
        views_by = {v["photo"]: v for v in views}
        occl = _occluders(report)
        unknowns = [dict(_rect(u), what=u.get("what"), why=u.get("why")) for u in report.get("unknown_areas") or []
                    if isinstance(u, dict) and _rect(u)]
        boxes = (_jload(fdir / "detections.json") or {}).get("boxes") or []
        fused = (_jload(fdir / "fused.json") or {}).get("windows") or []
        refined = {w["id"]: w for w in (_jload(fdir / "refined.json") or {}).get("windows") or []}
        dropped_rects = [{**{k: refined[d["id"]][k] for k in ("s0", "s1", "z0", "z1")}, "id": d["id"], "why": d.get("why", "")}
                         for d in final.get("dropped") or [] if d.get("id") in refined]
        live = [c for c in grid["cells"] if not c.get("skip")]
        # 作った窓 1 つが、ほかに作った窓の無い升だけにまたがる所は「作れなかった」ではなく、読み係と道具の窓の区切りが
        # 違う所（例：読み係は 2 枚と数え、道具は 1 枚の幅広の窓として作った）。どちらが正しいかは記録から言えず、
        # 撮り足しで決まる事でもないので依頼にしない（split_mismatch に分ける）
        cell_rc = {(c["row"], c["col"]): c for c in live}
        split = []
        for sp in asg["spanning"]:
            cs_ = [cell_rc[tuple(rc)] for rc in sp["cells"]]
            sp["whole_span"] = not any(c.get("made") for c in cs_)
            if sp["whole_span"]:
                for c in cs_:
                    c["split_by"] = sp["id"]
                split.append({"id": sp["id"], **{k: sp[k] for k in ("s0", "s1", "z0", "z1")}, "cells": sp["cells"],
                              "why": f"読み係は {len(cs_)} か所と数えたが、道具は 1 つの窓（{sp['id']}、幅 {sp['s1'] - sp['s0']:.1f} m・"
                                     f"高さ {sp['z1'] - sp['z0']:.1f} m）として作った。どちらの区切りが正しいかは記録から言えない"})
        missing = [c for c in live if not c.get("made") and not c.get("split_by")]
        for c in missing:
            c["facts"] = cell_facts(c, views, bad, occl, unknowns, boxes, fused, dropped_rects)
            c["reason"] = reason_of(c, min_n)
            c["sub"] = sub_reason(c, min_n)
        rect = vrect.get(fid) or [0.0, max([c["s1"] for c in live] or [0.0]), 0.0, max([c["z1"] for c in live] or [0.0])]
        ground = float(rect[2])
        f = fmap.get(fid) or {}
        frame = {"from": f["from"], "to": f["to"]} if f.get("from") and f.get("to") else None
        end_word = compass8(*(np.array(f["from"], float) - np.array(f["to"], float))) if frame else "始点"
        made_rects = {w["id"]: w for w in made}
        by_sig: dict[tuple, list[list[dict]]] = {}
        for g in group_cells(missing):
            by_sig.setdefault(signature(g[0]), []).append(g)
        reqs = [build_request(fid, f.get("name") or fid, end_word, ground, gs, views_by, bad, frame, min_n, made_rects)
                for gs in by_sig.values()]
        reqs.sort(key=lambda r: (-r["n_windows"], -r["z1"], r["s0"]))
        cell_by = {(x["row"], x["col"]): x for x in missing}
        for i, rq in enumerate(reqs, 1):
            rq["id"] = f"{fid}-q{i}"
            for r in rq["rects"]:
                for c in r["cells"]:
                    cell_by[(c["row"], c["col"])]["request"] = rq["id"]
        uncounted = grid["uncounted"] + _band_gaps(rect, grid["rows"], grid["cols"], grid["uncounted"])
        for w in asg["outside"]:        # 数えの外で作った窓が、数えられなかった所のどれに入るか
            cs, cz = (w["s0"] + w["s1"]) / 2, (w["z0"] + w["z1"]) / 2
            w["in_uncounted"] = [u["what"] for u in uncounted
                                 if (u.get("s0") is None or float(u["s0"]) <= cs <= float(u["s1"]))
                                 and (u.get("z0") is None or float(u["z0"]) <= cz)
                                 and (u.get("z1") is None or cz <= float(u["z1"]))]
        # 数えと作った窓の合い方（数えが窓の並びに合っているかの目安。正解は使わない）
        made_in = [c for c in live if c.get("made")]
        offs_s = [abs((c["made_rect"]["s0"] + c["made_rect"]["s1"]) / 2 - (c["s0"] + c["s1"]) / 2) for c in made_in]
        offs_z = [abs((c["made_rect"]["z0"] + c["made_rect"]["z1"]) / 2 - (c["z0"] + c["z1"]) / 2) for c in made_in]
        warns = []
        if not grid["cols"]:
            warns.append("読み係の報告に列が無く、段 × 列で数えられない。依頼は出さない")
        if split:
            warns.append(f"読み係と道具で窓の区切りが違う所が {len(split)} か所（升 {sum(len(x['cells']) for x in split)} 個）。"
                         "作れなかった窓として数えず、依頼にもしていない")
        if made and len(made_in) < 0.5 * len(made):
            warns.append(f"作った窓 {len(made)} のうち、数えた升に入るのは {len(made_in)} だけ。数えが窓の並びに合っていない"
                         "おそれがあり、依頼は参考に留める")
        if asg["doubles"]:
            warns.append(f"1 つの升に作った窓が 2 つ入った所が {len(asg['doubles'])} か所（数えより窓が細かい）")
        row = {"face": fid, "name": f.get("name"), "face_rect": rect, "reading_error_m": t,
               "inputs": {"report": str(rp), "report_made_at": report.get("made_at"), "final": str(fdir / "final.json"),
                          "final_made_at": final.get("made_at"), "views": [v["photo"] for v in views],
                          "excluded_photos": sorted(bad)},
               "counted": {"rows": [{"row": i, "name": r.get("name"), "z0": r["z0"], "z1": r["z1"],
                                     "photos": r.get("photos") or [], "how_sure": r.get("how_sure")}
                                    for i, r in enumerate(grid["rows"], 1)],
                           "cols": [{"col": i, "s0": a, "s1": bb} for i, (a, bb) in enumerate(grid["cols"], 1)],
                           "n_rows": len(grid["rows"]), "n_cols": len(grid["cols"]), "n_windows": len(live),
                           "skipped_cells": [{"row": c["row"], "col": c["col"], "why": c["skip"]} for c in grid["cells"] if c.get("skip")]},
               "made": {"n": len(made), "in_cells": len(made_in), "spanning": asg["spanning"], "outside": asg["outside"],
                        "doubles": asg["doubles"],
                        "center_offset_median_m": {"s": round(float(np.median(offs_s)), 3) if offs_s else None,
                                                   "z": round(float(np.median(offs_z)), 3) if offs_z else None}},
               "split_mismatch": split,
               "missing": {"n": len(missing),
                           "by_reason": {k: sum(1 for c in missing if c["reason"] == k)
                                         for k in ("few_photos", "hidden", "merged", "dropped", "not_confirmed")}},
               "cells": [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in c.items() if k not in ("made_rect",)}
                         for c in grid["cells"]],
               "uncounted": uncounted, "warnings": warns, "requests": [r["id"] for r in reqs]}
        res["faces"].append(row)
        res["requests"] += reqs
    return res


def to_markdown(res: dict) -> str:
    L = [f"# 撮り足しの依頼：{res['building']}", "",
         f"道具（`recorder retake`）が {res['made_at']} に出した。外壁の読み係が数えた窓（段 × 列）と、道具が作った窓"
         "（final.json）を突き合わせ、作れなかった窓の撮り足しを頼む。正解は使っていない。", ""]
    for f in res["faces"]:
        if f.get("skipped"):
            L += [f"## {f['face']}：飛ばした（{f['skipped']}）", ""]
            continue
        cn, md, ms = f["counted"], f["made"], f["missing"]
        L += [f"## {f['face']} 面（{f.get('name') or ''}）", "",
              f"- 数えた窓：{cn['n_rows']} 段 × {cn['n_cols']} 列 → {cn['n_windows']} か所"
              + (f"（例外などで外した升 {len(cn['skipped_cells'])}）" if cn["skipped_cells"] else ""),
              f"- 作った窓：{md['n']} 枚（数えた升に入る {md['in_cells']}・升にまたがる {len(md['spanning'])}・数えの外 {len(md['outside'])}）",
              f"- 作れなかった窓：**{ms['n']} か所** → 依頼 {len(f['requests'])} 件"
              f"（写真の枚数が足りない {ms['by_reason']['few_photos']}・手前の物で隠れる {ms['by_reason']['hidden']}・"
              f"窓が分かれない {ms['by_reason']['merged']}・作ったが外した {ms['by_reason']['dropped']}・"
              f"写真はあるが確かめられず {ms['by_reason']['not_confirmed']}）"
              + (f"。ほかに区切りが合わない升 {sum(len(x['cells']) for x in f['split_mismatch'])}（依頼にしない）"
                 if f.get("split_mismatch") else ""), ""]
        for w in f["warnings"]:
            L.append(f"> 注意：{w}")
        if f["warnings"]:
            L.append("")
        for rq in [r for r in res["requests"] if r["face"] == f["face"]]:
            L += [f"### {rq['id']}　{rq['label']}（{rq['n_windows']} か所）", "",
                  f"- どこ：{rq['where']}", f"- なぜ：{rq['why']}", f"- どう撮る：{rq['how']}", ""]
        if f["uncounted"]:
            L += ["### 数えられなかった所（依頼にしていない）", ""]
            for u in f["uncounted"]:
                rng = []
                if u.get("s0") is not None:
                    rng.append(f"s {u['s0']}〜{u['s1']} m")
                if u.get("z0") is not None:
                    rng.append(f"z {u['z0']}〜{u['z1'] if u.get('z1') is not None else '?'} m")
                L.append(f"- {u['what']}（{'・'.join(rng)}）：{u['why']}" + (f"。読み係：{u['reader_note']}" if u.get("reader_note") else ""))
            L.append("")
        if f.get("split_mismatch"):
            L += ["### 読み係と道具で窓の区切りが違う所（依頼にしていない）", ""]
            for x in f["split_mismatch"]:
                L.append(f"- {x['id']}：s {x['s0']:.2f}〜{x['s1']:.2f}・z {x['z0']:.2f}〜{x['z1']:.2f}：{x['why']}")
            L.append("")
        if md["outside"] or md["spanning"]:
            L += ["### 数えた升に入らない作った窓", ""]
            for w in md["outside"]:
                inn = "・".join(w.get("in_uncounted") or [])
                L.append(f"- {w['id']}：s {w['s0']:.2f}〜{w['s1']:.2f}・z {w['z0']:.2f}〜{w['z1']:.2f}（数えの外"
                         + (f"：{inn}" if inn else "") + "）")
            for w in md["spanning"]:
                L.append(f"- {w['id']}：s {w['s0']:.2f}〜{w['s1']:.2f}・z {w['z0']:.2f}〜{w['z1']:.2f}（数えた升 {len(w['cells'])} 個にまたがる）")
            L.append("")
    return "\n".join(L) + "\n"


def write(res: dict, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    jp = out_dir / f"retake_{res['building']}.json"
    mp = out_dir / f"retake_{res['building']}.md"
    jp.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    mp.write_text(to_markdown(res), encoding="utf-8", newline="\n")
    return jp, mp


def add_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("buildings", nargs="+", help="棟 id（out/facade/<棟>/ と data/reports/<棟>/ があること）")
    p.add_argument("--faces", default=None, help="面 id（カンマ区切り。省略で面の画像のある面全部）")
    p.add_argument("--root", default=".", help="データの根（data/ と out/ のある所。既定は今のフォルダ。読むだけ）")
    p.add_argument("--out", default=None, help="書く所（既定 <root>/out/<棟>/）。retake_<棟>.json と .md")
    p.add_argument("--min-n", type=int, default=MIN_N, help="窓を作るのに要る写真の枚数（facade と同じ既定 2）")
    p.add_argument("--tol", type=float, default=None, help="作った窓を升に割り当てる時の読みの誤差（m。既定は読み係の reading_error_m）")
    p.add_argument("--no-images", action="store_true", help="確かめのやり直し（画像を読む）をしない")


def run_cli(a) -> int:
    faces = [x.strip() for x in a.faces.split(",")] if a.faces else None
    root = Path(a.root)
    rc = 0
    for bid in a.buildings:
        res = retake(bid, root, faces, min_n=a.min_n, tol=a.tol, with_images=not a.no_images)
        out = Path(a.out) if a.out else root / "out" / bid
        jp, mp = write(res, out)
        for f in res["faces"]:
            if f.get("skipped"):
                print(f"{bid} {f['face']}: 飛ばした（{f['skipped']}）")
                rc = 1
                continue
            print(f"{bid} {f['face']}: 数えた {f['counted']['n_windows']}（{f['counted']['n_rows']} 段 × {f['counted']['n_cols']} 列）"
                  f"・作った {f['made']['n']}（升に入る {f['made']['in_cells']}）・作れなかった {f['missing']['n']} → 依頼 {len(f['requests'])} 件"
                  f"・数えられなかった所 {len(f['uncounted'])}")
        for r in res["requests"]:
            print(f"  {r['id']} {r['label']}：{r['text']}")
        print(f"→ {jp}\n→ {mp}")
    return rc

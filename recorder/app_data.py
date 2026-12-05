"""アプリ画面（ローカルサーバ・GitHub Pages 静的公開の両方）で使う集計データと答え合わせ計算。

役割：
  1. 棟ごとの進捗・窓の確かさ等級・立体閉じ・撮り足し（retake）・すべり検査（slip）を
     公開安全な軽量 JSON（out/app/*.json）へまとめる。
  2. 実測による答え合わせ（docs/design/答え合わせ_決まり_12-01.md）の項目定義・モデル値抽出・
     z 値および二項分布による判定計算を提供する。
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _jload(p: Path) -> Any:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _rel(p: Path, root: Path) -> str:
    try:
        return p.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def list_campuses(root: Path) -> list[dict]:
    """data/site/ のエリア（敷地 JSON、plateau.json を除く）一覧。"""
    d = root / "data" / "site"
    out: list[dict] = []
    if not d.is_dir():
        return out
    for p in sorted(d.glob("*.json")):
        if p.name == "plateau.json":
            continue
        doc = _jload(p)
        if not isinstance(doc, dict):
            continue
        out.append({
            "campus": p.stem,
            "university": doc.get("university"),
            "campus_name": doc.get("campus_name"),
            "label": " ".join(x for x in (doc.get("university"), doc.get("campus_name")) if x) or p.stem,
            "buildings_in_site": len(doc.get("buildings") or []),
            "built": bool(doc.get("buildings")),
            "targets": list((doc.get("scope") or {}).get("targets") or []),
            "has_bbox": bool(doc.get("bbox_lonlat")),
            "crs_epsg": (doc.get("crs") or {}).get("epsg"),
        })
    return out


def default_campus(root: Path) -> str | None:
    d = root / "data" / "site"
    txt = d / "default_campus.txt"
    if txt.exists():
        v = txt.read_text(encoding="utf-8").strip()
        if v and (d / f"{v}.json").exists():
            return v
    cs = list_campuses(root)
    return cs[0]["campus"] if cs else None


def _grade_stats(raw: dict | None) -> dict:
    raw = raw or {}
    g500 = int(raw.get("500", 0) or 0)
    g1000 = int(raw.get("1000", 0) or 0)
    g2500 = int(raw.get("2500", 0) or 0)
    gout = int(raw.get("2500外", 0) or 0)
    gunk = int(raw.get("不明", 0) or 0)
    total = g500 + g1000 + g2500 + gout + gunk
    return {
        "500": g500,
        "1000": g1000,
        "2500": g2500,
        "2500外": gout,
        "不明": gunk,
        "total": total,
        "pct_500": round(100.0 * g500 / total, 1) if total else 0.0,
        "pct_1000": round(100.0 * (g500 + g1000) / total, 1) if total else 0.0,
        "pct_2500": round(100.0 * (g500 + g1000 + g2500) / total, 1) if total else 0.0,
    }


def _find_gml_files(root: Path) -> dict[str, dict]:
    """書き出し済みの CityGML（LOD3.0/3.1/3.2）の場所とサイズ。"""
    out: dict[str, dict] = {}
    for lod in ("30", "31", "32"):
        d = root / "out" / "lod3" / f"dataset_lod{lod}" / "udx" / "bldg"
        if not d.is_dir():
            continue
        gmls = sorted(d.glob("*.gml"))
        if gmls:
            p = gmls[0]
            out[lod] = {
                "lod": f"3.{lod[1]}",
                "path": _rel(p, root),
                "name": p.name,
                "size_kb": round(p.stat().st_size / 1024, 1),
                "updated_at": datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds"),
            }
    return out


def _slip_summary(doc: Any) -> dict | None:
    if not isinstance(doc, dict) or not isinstance(doc.get("rows"), list):
        return None
    rows = doc["rows"]
    counts: dict[str, int] = {}
    for r in rows:
        st = str(r.get("status") or "unknown")
        counts[st] = counts.get(st, 0) + 1
    issues = sum(counts.get(k, 0) for k in ("slip_suspected", "slip_unfixed", "conflict", "reregister", "unverified"))
    return {
        "checked_at": doc.get("checked_at"),
        "applied": bool(doc.get("applied")),
        "total": len(rows),
        "counts": counts,
        "issues": issues,
        "corrected": counts.get("corrected", 0),
    }


def build_overview(root: Path, campus: str | None = None) -> dict:
    """アプリ全体（入口・作業画面・ビューア共通）の公開安全スナップショットを作る。"""
    root = Path(root).resolve()
    campuses = list_campuses(root)
    sel_campus = campus or default_campus(root)
    sel_meta = next((c for c in campuses if c["campus"] == sel_campus), None)

    idx = _jload(root / "data" / "photos" / "index.json") or {}
    idx_photos = idx.get("photos") if isinstance(idx, dict) else []
    if not isinstance(idx_photos, list):
        idx_photos = []

    reg = _jload(root / "data" / "photos" / "registry.json") or {}
    reg_entries = reg.get("entries") if isinstance(reg, dict) else []
    if not isinstance(reg_entries, list):
        reg_entries = []

    rep30_raw = _jload(root / "out" / "lod3" / "report_lod30.json")
    rep30 = {x["id"]: x for x in rep30_raw if isinstance(x, dict) and x.get("id")} if isinstance(rep30_raw, list) else {}

    # 対象棟の並び（site の targets 順を優先し、data/buildings/*.json も補う）
    bdir = root / "data" / "buildings"
    bfiles = {p.stem: p for p in sorted(bdir.glob("*.json"))} if bdir.is_dir() else {}
    ordered_ids: list[str] = []
    for bid in (sel_meta.get("targets") if sel_meta else []) or []:
        if bid not in ordered_ids:
            ordered_ids.append(bid)
    for bid in bfiles:
        if bid not in ordered_ids:
            ordered_ids.append(bid)

    buildings: list[dict] = []
    win_totals = {"500": 0, "1000": 0, "2500": 0, "2500外": 0, "不明": 0}
    total_retake_windows = 0
    total_retake_requests = 0
    closed_ok = 0

    for bid in ordered_ids:
        bdoc = _jload(bfiles[bid]) if bid in bfiles else None
        r30 = rep30.get(bid) or {}
        name = (bdoc or {}).get("name") or r30.get("name") or bid
        faces = (bdoc or {}).get("faces") or []
        face_ids = [f.get("id") for f in faces if isinstance(f, dict) and f.get("id")]

        # 写真統計（公開安全な件数のみ）
        b_photos = [p for p in idx_photos if p.get("building") == bid]
        b_tape = [p for p in b_photos if p.get("ruler") == "tape_measure"]
        b_reg_ids = {e.get("photo") for e in reg_entries if e.get("building") == bid and e.get("photo")}

        # 外壁の読み係（gaiheki_*.json）と正面化・窓照合（out/facade/<bid>/）
        rep_dir = root / "data" / "reports" / bid
        gaiheki_faces = sorted(
            p.stem.replace("gaiheki_", "")
            for p in (rep_dir.glob("gaiheki_*.json") if rep_dir.is_dir() else [])
            if "_sonnet" not in p.stem
        )
        fdir = root / "out" / "facade" / bid
        facade_views_faces: list[str] = []
        facade_final_faces: list[str] = []
        if fdir.is_dir():
            for fd in sorted(fdir.iterdir()):
                if not fd.is_dir():
                    continue
                if any(fd.glob("*.jpg")):
                    facade_views_faces.append(fd.name)
                if (fd / "final.json").exists():
                    facade_final_faces.append(fd.name)

        # 窓の確かさ
        w_grades = _grade_stats((r30.get("grades") or {}).get("window"))
        for k in win_totals:
            win_totals[k] += w_grades[k]

        closed = r30.get("closed") if isinstance(r30.get("closed"), dict) else None
        is_closed = bool(closed and closed.get("unmatched_edges") == 0)
        if is_closed:
            closed_ok += 1

        # retake サマリー
        retake_doc = _jload(root / "out" / bid / f"retake_{bid}.json")
        retake_sum = None
        if isinstance(retake_doc, dict):
            reqs = retake_doc.get("requests") or []
            miss_n = sum(int(((f.get("missing") or {}).get("n") or 0)) for f in (retake_doc.get("faces") or []))
            retake_sum = {
                "made_at": retake_doc.get("made_at"),
                "missing_windows": miss_n,
                "requests_count": len(reqs),
                "faces_checked": len([f for f in (retake_doc.get("faces") or []) if not f.get("skipped")]),
            }
            total_retake_windows += miss_n
            total_retake_requests += len(reqs)

        # slip-check サマリー
        slip_doc = _jload(root / "out" / bid / "slip_check.json")
        slip_sum = _slip_summary(slip_doc)

        # サムネイル候補（GitHub Pages にも置かれる out/lod3/thumbs/ を優先）
        thumb = None
        thumbs_meta = _jload(root / "out" / "lod3" / "thumbs.json")
        if isinstance(thumbs_meta, dict):
            # 棟に紐づく公開サムネを探す（無ければ最初のサムネ）
            for _k, v in thumbs_meta.items():
                if isinstance(v, dict) and v.get("file"):
                    tp = root / "out" / "lod3" / "thumbs" / str(v["file"])
                    if tp.exists():
                        thumb = _rel(tp, root)
                        break
        if thumb is None:
            cand = root / "out" / "facade_public" / bid
            if cand.is_dir():
                imgs = sorted(cand.glob("*.jpg")) + sorted(cand.glob("*.png"))
                if imgs:
                    thumb = _rel(imgs[0], root)

        # 工程チップ（done / partial / none）
        stages = {
            "photos": "done" if len(b_photos) >= 10 else ("partial" if b_photos else "none"),
            "registered": "done" if len(b_reg_ids) >= 5 else ("partial" if b_reg_ids else "none"),
            "gaiheki": "done" if gaiheki_faces else "none",
            "facade": "done" if facade_final_faces else ("partial" if facade_views_faces else "none"),
            "lod3": "done" if r30 else "none",
            "closed": "done" if is_closed else ("partial" if closed else "none"),
        }

        buildings.append({
            "id": bid,
            "name": name,
            "has_json": bid in bfiles,
            "plateau_gml_id": r30.get("plateau_gml_id") or ((bdoc or {}).get("plateau") or {}).get("gml_id"),
            "faces": face_ids,
            "faces_count": len(face_ids),
            "photos_count": len(b_photos),
            "registered_count": len(b_reg_ids),
            "tape_count": len(b_tape),
            "gaiheki_faces": gaiheki_faces,
            "facade_views_faces": facade_views_faces,
            "facade_final_faces": facade_final_faces,
            "window_grades": w_grades,
            "openings_placed": r30.get("openings_placed"),
            "volume_m3": r30.get("volume_m3"),
            "closed": is_closed,
            "unmatched_edges": closed.get("unmatched_edges") if closed else None,
            "window_source": r30.get("window_source"),
            "retake": retake_sum,
            "slip": slip_sum,
            "stages": stages,
            "thumb": thumb,
        })

    gmls = _find_gml_files(root)
    tiles_ok = (root / "out" / "lod3_converted" / "3dtiles" / "tileset.json").exists()
    flow_ok = (root / "out" / "flow" / "honbu_f6" / "flow.json").exists()

    return {
        "schema": "plateau-recorder/overview/1",
        "generated_at": _now(),
        "campus": sel_campus,
        "campus_label": sel_meta["label"] if sel_meta else (sel_campus or "未選択"),
        "campuses": campuses,
        "totals": {
            "buildings": len(buildings),
            "closed_ok": closed_ok,
            "windows": _grade_stats(win_totals),
            "retake_windows": total_retake_windows,
            "retake_requests": total_retake_requests,
        },
        "outputs": {
            "gml": gmls,
            "tiles_ready": tiles_ok,
            "flow_ready": flow_ok,
        },
        "buildings": buildings,
    }


def build_retake_bundle(root: Path, compute_missing: bool = False) -> dict:
    """全棟の撮り足し依頼（retake_<棟>.json）を 1 つにまとめる。"""
    root = Path(root).resolve()
    bdir = root / "data" / "buildings"
    bids = [p.stem for p in sorted(bdir.glob("*.json"))] if bdir.is_dir() else []
    by_building: dict[str, dict] = {}
    all_requests: list[dict] = []

    for bid in bids:
        jp = root / "out" / bid / f"retake_{bid}.json"
        doc = _jload(jp)
        if doc is None and compute_missing:
            # 読み係の報告と正面化がある棟だけ計算する
            rep_dir = root / "data" / "reports" / bid
            fdir = root / "out" / "facade" / bid
            if rep_dir.is_dir() and any(rep_dir.glob("gaiheki_*.json")) and fdir.is_dir():
                try:
                    from . import retake as RT

                    doc = RT.retake(bid, root=root, with_images=False)
                    RT.write(doc, root / "out" / bid)
                except Exception:  # noqa: BLE001
                    doc = None
        if isinstance(doc, dict):
            bdoc = _jload(bdir / f"{bid}.json") or {}
            clean_faces = []
            for f in doc.get("faces") or []:
                if not isinstance(f, dict):
                    continue
                if f.get("skipped"):
                    clean_faces.append({"face": f.get("face"), "skipped": f.get("skipped")})
                    continue
                cn = f.get("counted") or {}
                md = f.get("made") or {}
                clean_faces.append({
                    "face": f.get("face"),
                    "name": f.get("name"),
                    "face_rect": f.get("face_rect"),
                    "counted": {
                        "n_rows": cn.get("n_rows"),
                        "n_cols": cn.get("n_cols"),
                        "n_windows": cn.get("n_windows"),
                    },
                    "made": {
                        "n": md.get("n"),
                        "in_cells": md.get("in_cells"),
                        "n_spanning": len(md.get("spanning") or []),
                        "n_outside": len(md.get("outside") or []),
                    },
                    "missing": f.get("missing"),
                    "warnings": f.get("warnings") or [],
                    "uncounted_count": len(f.get("uncounted") or []),
                    "requests": f.get("requests") or [],
                })
            doc_summary = {
                "building": bid,
                "name": bdoc.get("name") or bid,
                "made_at": doc.get("made_at"),
                "faces": clean_faces,
                "requests": doc.get("requests") or [],
            }
            by_building[bid] = doc_summary
            for r in doc.get("requests") or []:
                all_requests.append({**r, "building": bid, "building_name": doc_summary["name"]})

    return {
        "schema": "plateau-recorder/retake-bundle/1",
        "generated_at": _now(),
        "buildings": by_building,
        "requests": all_requests,
    }


# ------------------------------------------------------------------ 実測・答え合わせ（12/1 決まり）

def _extract_val(m: Any) -> tuple[float | None, float | None, str, str]:
    if not isinstance(m, dict):
        return None, None, "unknown", ""
    v = m.get("value")
    tol = m.get("tol")
    st = str(m.get("status") or "unknown")
    method = str(m.get("method") or "")
    try:
        vf = float(v) if v is not None else None
    except (TypeError, ValueError):
        vf = None
    try:
        tf = float(tol) if tol is not None else None
    except (TypeError, ValueError):
        tf = None
    return vf, tf, st, method


def _find_part(b: dict, substr: str) -> dict:
    for p in b.get("parts") or []:
        if substr in str(p.get("name") or ""):
            return p
    return {}


def _find_face(b: dict, fid: str) -> dict:
    for f in b.get("faces") or []:
        if f.get("id") == fid:
            return f
    return {}


def _find_block(b: dict, block_id: str) -> dict:
    for bl in b.get("blocks") or []:
        if bl.get("id") == block_id:
            return bl
    return {}


def _find_f4_1f_window(ev: dict | None) -> dict:
    """evidence_lod32.json から面 f4・1 階の窓を 1 つ拾う（答え合わせ W3 用）。"""
    if not isinstance(ev, dict):
        return {}
    for v in ev.values():
        if not isinstance(v, dict) or v.get("kind") != "window":
            continue
        if v.get("face") == "f4" and "1 階" in str(v.get("band") or v.get("name") or ""):
            return v
    return {}


def build_truth_spec(root: Path) -> dict:
    """本部棟 実測 12/1 の 20 項目（詳細サブ項目）と、モデル固定値（honbu.json / evidence_lod32.json）を返す。"""
    root = Path(root).resolve()
    b = _jload(root / "data" / "buildings" / "honbu.json") or {}
    ev = _jload(root / "out" / "lod3" / "evidence_lod32.json") or {}

    f6 = _find_face(b, "f6")
    f8 = _find_face(b, "f8")
    f4 = _find_face(b, "f4")
    nw = _find_block(b, "north_wing")
    sw = _find_block(b, "south_wing")

    p_nokishita = _find_part(b, "正面玄関の軒下")
    p_dan = _find_part(b, "玄関の段")
    p_uekomi1 = _find_part(b, "玄関前の植え込み（2 柱間")
    p_uekomi2 = _find_part(b, "銘板の石")
    if "植え込み" not in str(p_uekomi2.get("name") or ""):
        p_uekomi2 = next((p for p in (b.get("parts") or []) if "植え込み" in str(p.get("name") or "") and "銘板" in str(p.get("name") or "")), {})
    p_meiban = _find_part(b, "石の銘板")
    p_ostairs = _find_part(b, "南東の大階段")
    p_steel = _find_part(b, "鋼の段の板")
    p_nstairs = _find_part(b, "北端の折り返しの外階段")

    w8_0 = (f8.get("windows") or [{}])[0] if isinstance(f8.get("windows"), list) and f8.get("windows") else {}
    w3_ev = _find_f4_1f_window(ev)
    w3_q = (w3_ev.get("quality") or {}) if isinstance(w3_ev, dict) else {}

    def item(code: str, section: str, title: str, priority: str, how: str,
             subitems: list[dict], kind: str = "length") -> dict:
        return {
            "code": code,
            "section": section,
            "title": title,
            "priority": priority,
            "how": how,
            "kind": kind,
            "fields": subitems,
        }

    def fld(key: str, label: str, m: Any, *, val: float | None = None, tol: float | None = None,
            status: str | None = None, method: str | None = None, group: str | None = None) -> dict:
        mv, mt, mst, mm = _extract_val(m)
        if val is not None:
            mv = val
        if tol is not None:
            mt = tol
        if status is not None:
            mst = status
        if method is not None:
            mm = method
        if group is None:
            group = "measured" if mst == "measured" else "estimated"
        return {
            "key": key,
            "label": label,
            "unit": "m",
            "model_value": round(mv, 4) if mv is not None else None,
            "model_tol": round(mt, 4) if mt is not None else None,
            "model_status": mst,
            "source_group": group,
            "model_method": mm[:220],
        }

    w3_w = (float(w3_ev["s1"]) - float(w3_ev["s0"])) if ("s0" in w3_ev and "s1" in w3_ev) else None
    w3_h = (float(w3_ev["z1"]) - float(w3_ev["z0"])) if ("z0" in w3_ev and "z1" in w3_ev) else None
    w3_z0 = float(w3_ev["z0"]) if "z0" in w3_ev else None
    w3_sh = float(w3_q["sigma_h"]) if w3_q.get("sigma_h") is not None else None
    w3_sv = float(w3_q["sigma_v"]) if w3_q.get("sigma_v") is not None else None

    items = [
        item("F1", "1. 正面（南・正面玄関の側）", "正面の柱間", "★",
             "地面まで下りている柱型 2 本の、同じ側の縁から縁を 3 か所測り平均を出します。",
             [fld("F1_pitch", "柱間", (f6.get("bays") or {}).get("pitch"))]),
        item("F2", "1. 正面（南・正面玄関の側）", "正面の柱型の幅", "★",
             "地面の近くで柱型の左右の縁の間を 3 本測ります。",
             [fld("F2_pier", "柱型の幅", (f6.get("bays") or {}).get("pier_width"))]),
        item("F3", "1. 正面（南・正面玄関の側）", "正面玄関の軒下", "★",
             "軒の、面に沿った長さ（端から端）と壁からの出を測ります。",
             [fld("F3_width", "長さ", p_nokishita.get("width")),
              fld("F3_depth", "出（奥行き）", p_nokishita.get("depth"))]),
        item("F4", "1. 正面（南・正面玄関の側）", "玄関の段", "☆",
             "段の横の幅と、段全体の奥行きを測ります。",
             [fld("F4_width", "幅", p_dan.get("width")),
              fld("F4_depth", "奥行き", p_dan.get("depth"))]),
        item("F5", "1. 正面（南・正面玄関の側）", "玄関前の植え込み（2 柱間目）", "☆",
             "長さ・奥行き・地面からの縁の高さを測ります。",
             [fld("F5_width", "長さ", p_uekomi1.get("width")),
              fld("F5_depth", "奥行き", p_uekomi1.get("depth")),
              fld("F5_height", "縁の高さ", p_uekomi1.get("height"))]),
        item("F6", "1. 正面（南・正面玄関の側）", "玄関前の植え込み（銘板の石側）", "☆",
             "長さ・奥行きを測ります。",
             [fld("F6_width", "長さ", p_uekomi2.get("width")),
              fld("F6_depth", "奥行き", p_uekomi2.get("depth"))]),
        item("F7", "1. 正面（南・正面玄関の側）", "銘板「名城大学 本部」の石", "☆",
             "石の幅と高さを測ります。",
             [fld("F7_width", "幅", p_meiban.get("width")),
              fld("F7_height", "高さ", p_meiban.get("height"))]),
        item("F8", "1. 正面（南・正面玄関の側）", "南東の大階段", "☆",
             "横の幅と、手前の段から一番上の段までの奥行きを測ります。",
             [fld("F8_width", "幅", p_ostairs.get("width")),
              fld("F8_depth", "奥行き", p_ostairs.get("depth"))]),
        item("F9", "1. 正面（南・正面玄関の側）", "正面の全長", "☆",
             "地面の線で南西の角から南東の角までをつないで測ります。",
             [fld("F9_length", "全長", f6.get("length"))]),
        item("D1", "2. デッキ（2 階の歩廊・中庭側）", "デッキ側の柱間", "★",
             "柱型 2 本の同じ側の縁から縁を 2 か所測ります。",
             [fld("D1_pitch", "柱間", (f8.get("bays") or {}).get("pitch"))]),
        item("D2", "2. デッキ（2 階の歩廊・中庭側）", "デッキ側の柱型の幅", "★",
             "柱型の左右の縁の間を 2 本測ります。",
             [fld("D2_pier", "柱型の幅", (f8.get("bays") or {}).get("pier_width"))]),
        item("D3", "2. デッキ（2 階の歩廊・中庭側）", "2 階のガラスの幅", "★",
             "柱型と柱型の間のガラスの横幅を 2 か所測ります。",
             [fld("D3_glass", "ガラス幅", w8_0.get("width"))]),
        item("W1", "3. 北の翼の西面（通用口のある側）", "西面の柱間", "★",
             "2 か所測ります（つないだ回数 k も記録）。",
             [fld("W1_pitch", "柱間", (f4.get("bays") or {}).get("pitch"))]),
        item("W2", "3. 北の翼の西面（通用口のある側）", "西面の柱型の幅", "★",
             "2 本測ります。",
             [fld("W2_pier", "柱型の幅", (f4.get("bays") or {}).get("pier_width"))]),
        item("W3", "3. 北の翼の西面（通用口のある側）", "1 階の窓（幅・高さ・下端）", "★",
             "2 つの窓それぞれで幅・高さ・地面から窓下端までの高さを測ります。",
             [fld("W3_width", "窓の幅", None, val=w3_w, tol=w3_sh, status=w3_ev.get("status") or "estimated",
                  method="evidence_lod32.json f4 1階窓の s1-s0"),
              fld("W3_height", "窓の高さ", None, val=w3_h, tol=w3_sv, status=w3_ev.get("status") or "estimated",
                  method="evidence_lod32.json f4 1階窓の z1-z0"),
              fld("W3_z0", "窓下端の高さ", None, val=w3_z0, tol=w3_sv, status=w3_ev.get("status") or "estimated",
                  method="evidence_lod32.json f4 1階窓の z0")]),
        item("W4", "3. 北の翼の西面（通用口のある側）", "通用口の前の鋼の段の板", "☆",
             "幅と奥行きを測ります。",
             [fld("W4_width", "幅", p_steel.get("width")),
              fld("W4_depth", "奥行き", p_steel.get("depth"))]),
        item("W5", "3. 北の翼の西面（通用口のある側）", "西面の全長", "☆",
             "地面の線で角から角までつないで測ります。",
             [fld("W5_length", "全長", f4.get("length"))]),
        item("H1", "4. 北端の外階段・階高", "北の翼の階高（外階段から）", "★",
             "1 階分の段数と、5 段ぶんの段の高さを測ります（段数 × 段高さ）。",
             [fld("H1_floor", "階高", nw.get("floor_pitch"))], kind="stairs"),
        item("S1", "4. 北端の外階段・階高", "北端の外階段の外形", "★",
             "地面で面に沿った長さと、壁からの奥行きを測ります。",
             [fld("S1_width", "長さ", p_nstairs.get("width")),
              fld("S1_depth", "奥行き", p_nstairs.get("depth"))]),
        item("H2", "5. 時間が余ったら", "南の翼の階高（中の階段から）", "☆",
             "H1 と同じ数え方で段数と段の高さを測ります。",
             [fld("H2_floor", "階高", sw.get("floor_pitch"))], kind="stairs"),
    ]

    return {
        "schema": "plateau-recorder/truth-spec/1",
        "building": "honbu",
        "building_name": b.get("name") or "本部棟",
        "rule_doc": "docs/design/答え合わせ_決まり_12-01.md",
        "generated_at": _now(),
        "items": items,
    }


def _binom_sf(k: int, n: int, p: float) -> float:
    """二項分布 P(X >= k)（標準ライブラリ math.comb だけで正確に計算）。"""
    if n <= 0 or k <= 0:
        return 1.0
    if k > n:
        return 0.0
    return sum(math.comb(n, i) * (p ** i) * ((1.0 - p) ** (n - i)) for i in range(k, n + 1))


def tape_sigma(row: dict, kind: str = "length") -> float:
    """答え合わせの決まり（4 章＋追記 2）に従い、巻尺側の ±（m）を計算する。"""
    if kind == "stairs":
        steps = int(row.get("steps") or 24)
        base = steps * 0.002  # 段数 × 0.2 cm
    else:
        k = max(1, int(row.get("k") or 1))
        base = 0.005 if k == 1 else 0.01 * math.sqrt(k)
    r1 = row.get("read1")
    r2 = row.get("read2")
    r3 = row.get("read3")
    reads = [float(x) for x in (r1, r2, r3) if x not in (None, "")]
    if len(reads) >= 2:
        half_diff = (max(reads) - min(reads)) / 2.0
        return max(base, half_diff)
    return base


def evaluate_truth(spec: dict, measurements: dict[str, dict]) -> dict:
    """実測値とモデル値を突き合わせ、z 値と二項分布による判定を返す。"""
    rows: list[dict] = []
    for it in spec.get("items") or []:
        kind = it.get("kind") or "length"
        for f in it.get("fields") or []:
            key = f["key"]
            m = measurements.get(key) or {}
            skipped = bool(m.get("skipped"))
            reads = [float(m[x]) for x in ("read1", "read2", "read3") if m.get(x) not in (None, "")]
            meas_val = float(m["value"]) if m.get("value") not in (None, "") else (
                sum(reads) / len(reads) if reads else None
            )
            mod_val = f.get("model_value")
            mod_tol = f.get("model_tol")
            t_tol = tape_sigma(m, kind=kind) if meas_val is not None else None
            z = None
            band = None
            diff = None
            if (not skipped) and meas_val is not None and mod_val is not None and mod_tol is not None and t_tol is not None:
                comb = math.hypot(float(mod_tol), float(t_tol))
                diff = meas_val - float(mod_val)
                z = abs(diff) / comb if comb > 0 else None
                if z is not None:
                    band = "1sigma" if z <= 1.0 else ("2sigma" if z <= 2.0 else "out2sigma")
            rows.append({
                "code": it["code"],
                "key": key,
                "title": it["title"],
                "label": f["label"],
                "source_group": f.get("source_group") or "estimated",
                "skipped": skipped,
                "skip_reason": m.get("skip_reason") or "",
                "def_mismatch": bool(m.get("def_mismatch")),
                "measured": round(meas_val, 4) if meas_val is not None else None,
                "tape_tol": round(t_tol, 4) if t_tol is not None else None,
                "model_value": mod_val,
                "model_tol": mod_tol,
                "diff": round(diff, 4) if diff is not None else None,
                "z": round(z, 3) if z is not None else None,
                "band": band,
                "note": m.get("note") or "",
            })

    def _summarize(subset: list[dict]) -> dict:
        valid = [r for r in subset if r["z"] is not None]
        n = len(valid)
        in1 = sum(1 for r in valid if r["band"] == "1sigma")
        in2 = sum(1 for r in valid if r["band"] in ("1sigma", "2sigma"))
        out2 = sum(1 for r in valid if r["band"] == "out2sigma")
        p_over = _binom_sf(out2, n, 0.0455) if n else 1.0
        p_under = _binom_sf(in1, n, 0.6827) if n else 1.0
        if n == 0:
            verdict = "まだ実測値がありません"
            code = "empty"
        elif out2 > 0 and p_over < 0.05:
            verdict = "± が小さすぎる（言い過ぎ）"
            code = "too_small"
        elif in1 > 0 and p_under < 0.05:
            verdict = "± が大きすぎる（控えめ）"
            code = "too_large"
        else:
            verdict = "測った範囲では、± は実際の食い違いと合っていた"
            code = "calibrated"
        return {
            "n": n,
            "in_1sigma": in1,
            "in_2sigma": in2,
            "out_2sigma": out2,
            "pct_1sigma": round(100.0 * in1 / n, 1) if n else 0.0,
            "pct_2sigma": round(100.0 * in2 / n, 1) if n else 0.0,
            "p_too_small": round(p_over, 4),
            "p_too_large": round(p_under, 4),
            "verdict_code": code,
            "verdict": verdict,
        }

    return {
        "overall": _summarize(rows),
        "by_group": {
            "measured": _summarize([r for r in rows if r["source_group"] == "measured"]),
            "estimated": _summarize([r for r in rows if r["source_group"] != "measured"]),
        },
        "excluding_def_mismatch": _summarize([r for r in rows if not r["def_mismatch"]]),
        "rows": rows,
    }


def write_snapshots(root: Path, compute_retake: bool = False) -> dict[str, Path]:
    """GitHub Pages 等の静的公開やアプリ初期表示に使う JSON を out/app/ へ書き出す。"""
    root = Path(root).resolve()
    app_dir = root / "out" / "app"
    app_dir.mkdir(parents=True, exist_ok=True)

    retake_bundle = build_retake_bundle(root, compute_missing=compute_retake)
    overview = build_overview(root)
    truth_spec = build_truth_spec(root)

    # すべり検査まとめ
    slips: dict[str, Any] = {}
    for b in overview["buildings"]:
        sd = _jload(root / "out" / b["id"] / "slip_check.json")
        if isinstance(sd, dict):
            slips[b["id"]] = sd

    written: dict[str, Path] = {}
    for name, payload in (
        ("overview.json", overview),
        ("retake.json", retake_bundle),
        ("truth_spec.json", truth_spec),
        ("slip.json", {"generated_at": _now(), "buildings": slips}),
    ):
        p = app_dir / name
        p.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
        written[name] = p
    return written

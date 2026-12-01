"""すべりの確かめ：登録した写真が、面の「何本目の柱」を見ているかを、写真の中身で確かめる（12/1 実験 C）。

なぜ要るか（2026-12-01、実験 C）
  柱割りがくり返す壁では、鎖の登録（SIFT → PnP）が別の柱の窓どうしを対応させ、写真の位置を柱割り何本分も
  ずらしたまま「再投影 2 px」で通ってしまう。模擬の街では、15 枚中 9 枚が柱割り 5 つ分（15 m）すべった。
  周期の面の原点の確かめ（registry.anchor_check）は「周期でない面も視野に入る」で通してしまい、止められなかった
  （視野に入るかを、すべった位置から計算しているため）。見抜いたのは外壁の読み係（AI）だけだった。

確かめ（写真の画素だけを見る。正解・人の読みは使わない）
  端の確かめ（写真 1 枚で決まる）
     写真を面の外まで広げて（EXT_M）正面化し、2 m 幅の帯ごとに「縦の明るさの並び」を取る。窓の段は面の
     どこでも同じ高さに並ぶので、面の帯どうしはよく似る。空・隣の物の帯は似ない。
     写真の中で「面らしい所」が途切れて二度と戻らない所＝見えている窓の並びの端。これは棟 JSON の面の端と、
     柱割りから出す窓の並びの端（端に窓の無い壁の余白がある面）の間に来るはず。その幅から外れれば、写真が
     その差だけすべっている。差 d だけカメラを面に沿って動かせば直る（d も幅で持つ）。
     許す食い違い：END_TOL_M と面の長さの ±（σ）を二乗和で足し、その END_K 倍。
     直す量は、柱間（bays.pitch）の整数倍に近ければ整数倍に合わせる（くり返しのすべりは柱間の倍数だから）。
     直した後にもう一度端を確かめ、合った時だけ使う。
  端が写らない写真は確かめられない。鎖の相手がみな確かめ済みの時だけ、位置を受け継いだ物として使い、
  check.slip.status に "inherited" と残す（外壁の読み係の photo_alignment が 2 つ目の確かめになる）。

試して外した物（12/1）：写真どうしを面の格子に正面化して、横にずらしながら比べる方法（マスク付き NCC、
  同じ画素の上での二乗誤差の比べ）。CG の一様な窓では、ガラスの映り込みが見る向きで変わり、木の影・幹も
  あって、正しい写真どうしを「柱 3〜4 本分すべり」と言う誤りが消えなかった。当てにならないので使わない。
"""

from __future__ import annotations

import os

import numpy as np

from . import coverage as CV
from . import registry as R_

ENV = "RECORDER_SLIP_CHECK"   # "0" で切る（試しの時だけ）

# 端の確かめ
EXT_M = 16.0              # 面の外へ広げて正面化する幅（m）
END_PPM = 10.0            # 端の確かめの格子（px/m）
BAND_M = 2.0              # 帯の幅（m）。窓と窓の間の柱（壁だけ）に乗っても窓が入るように、柱割りより少し狭いくらい
STEP_M = 0.25             # 帯をずらす刻み（m）
MIN_BAND_COVER = 0.3      # 帯の高さのうち写っている割合がこれ未満の帯は使わない
LAG_M = 0.8               # 縦の並びを比べる時に許す上下のずれ（写真の傾き）
FACADE_R = 0.6            # 帯の似かたがこれ以上＝面
OTHER_R = 0.45            # これ未満＝面でない
MIN_RUN_M = 2.0           # 端と言うには、面でない側がこの幅以上続き、写る所の外まで戻らないこと
MIN_FACADE_RUN_M = 3.0    # 端の内側に、面が続く幅（写る所がこれ以上あること）
FACADE_WIN_M = 6.0        # 端の内側のこの幅の中で
FACADE_FRAC = 0.6         # 面らしい帯がこの割合以上
END_TOL_M = 0.5           # 見えている端の読みの幅（帯の幅の半分ほど）
END_K = 2.0               # 許す食い違い＝END_K × √(END_TOL_M² + 面の長さの σ²)
MAX_ANGLE_DEG = 75.0      # これより斜めに見る所は使わない
MIN_DENS_RATIO = 0.3      # 画素の細かさが写真の中央値のこの割合未満の所は使わない
VEG_EXG = 0.08            # 緑の葉（2G−R−B を明るさで割った値がこれ以上）は使わない（木は面の上に無い）

SNAP_FRAC = 0.25          # 直す量が柱間の整数倍からこの割合以内なら、整数倍に合わせる（くり返しのすべりは柱間の倍数）
FIX_OTHER_MAX = 0.3       # 自動で直すのは、端の外側の帯の似かたの平均がこれ未満（はっきり面でない）の時だけ

def enabled() -> bool:
    return os.environ.get(ENV, "1") != "0"


# --- 共通 ------------------------------------------------------------------------------------

def vegetation(bgr: np.ndarray) -> np.ndarray:
    """緑の葉のマスク（少し太らせる）。"""
    import cv2
    w = bgr.astype(np.float32)
    B, G, R = w[..., 0], w[..., 1], w[..., 2]
    exg = (2 * G - R - B) / np.maximum(R + G + B, 1.0)
    v = (exg > VEG_EXG).astype(np.uint8)
    return cv2.dilate(v, np.ones((5, 5), np.uint8)) > 0


class PatchCache:
    """写真の読み込みの使い回し。"""

    def __init__(self):
        self.imgs: dict[str, np.ndarray | None] = {}

    def image(self, e: dict) -> np.ndarray | None:
        k = e["photo"]
        if k not in self.imgs:
            self.imgs[k] = CV._load_photo(e)
        return self.imgs[k]


def _face_entries(e: dict, b: dict) -> dict[str, dict]:
    return {x["face"]: x for x in R_.expand_entries([e], b)}


def _face_len_sigma(f: dict) -> float:
    m = f.get("length")
    if isinstance(m, dict) and m.get("tol") is not None:
        try:
            return float(m["tol"])
        except (TypeError, ValueError):
            pass
    return 0.0


def _extended(f: dict, ext: float) -> dict:
    p0, u, _, _ = R_.face_frame(f)
    return {**f, "from": [float(v) for v in np.asarray(f["from"], float) - u * ext],
            "to": [float(v) for v in np.asarray(f["to"], float) + u * ext]}


# --- 1. 端の確かめ ------------------------------------------------------------------------------

def _corr_lag(a: np.ndarray, r: np.ndarray, maxlag: int, min_n: int = 30) -> float:
    best = np.nan
    for lag in range(-maxlag, maxlag + 1):
        if lag >= 0:
            x, y = a[lag:], r[:len(r) - lag]
        else:
            x, y = a[:lag], r[-lag:]
        m = np.isfinite(x) & np.isfinite(y)
        if m.sum() < min_n:
            continue
        x = x[m] - x[m].mean()
        y = y[m] - y[m].mean()
        d = np.sqrt((x * x).sum() * (y * y).sum())
        if d > 0:
            v = float((x * y).sum() / d)
            best = v if not np.isfinite(best) else max(best, v)
    return best


def band_profile(gray: np.ndarray, usable: np.ndarray, s_of_col: np.ndarray, ppm: float, L: float,
                 band_m: float = BAND_M, step_m: float = STEP_M) -> dict:
    """帯（band_m 幅、step_m 刻み）ごとの縦の並びと、面の中の帯の中央の並びとの似かた。
    返り値 {"s": 帯の中心の s, "r": 似かた（写っていない帯は nan）, "cover": 帯の写る割合}。"""
    bw = max(1, int(round(band_m * ppm)))
    st = max(1, int(round(step_m * ppm)))
    starts = np.arange(0, gray.shape[1] - bw + 1, st)
    prof, cover, sc = [], [], []
    for x0 in starts:
        m = usable[:, x0:x0 + bw]
        v = gray[:, x0:x0 + bw]
        cnt = m.sum(1)
        cover.append(float((cnt >= bw / 2).mean()))
        prof.append(np.where(cnt >= bw / 2, (v * m).sum(1) / np.maximum(cnt, 1), np.nan))
        sc.append(float(s_of_col[x0:x0 + bw].mean()))
    prof, cover, sc = np.array(prof), np.array(cover), np.array(sc)
    inface = (sc > 1.0) & (sc < L - 1.0) & (cover > 0.5)
    if inface.sum() < 3:
        return {"s": sc, "r": np.full(len(sc), np.nan), "cover": cover}
    import warnings
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # 写っていない行（全部 nan）の中央値
        ref = np.nanmedian(prof[inface], axis=0)
    lag = max(1, int(round(LAG_M * ppm)))
    r = np.array([_corr_lag(prof[k], ref, lag) if cover[k] >= MIN_BAND_COVER else np.nan for k in range(len(sc))])
    return {"s": sc, "r": r, "cover": cover}


def observed_ends(s: np.ndarray, r: np.ndarray, min_run: float = MIN_RUN_M, min_facade: float = MIN_FACADE_RUN_M) -> dict:
    """帯の似かたの並びから、写真の中で面が途切れる所（左・右）。
    端＝写る所の縁から内へ「面でない」が min_run 以上あり、その内側の FACADE_WIN_M の中で「面」が FACADE_FRAC 以上の所。
    返り値 {"left": {"s", "width"} | None, "right": ...}。s は最後の「面でない」帯と最初の「面」の帯の間で、
    似かたが中ほど（FACADE_R と OTHER_R の間）を横切る所。"""
    ok = np.isfinite(r)
    out = {"left": None, "right": None}
    if ok.sum() < 4:
        return out
    mid = (FACADE_R + OTHER_R) / 2

    def scan(order):
        seq = [k for k in order if ok[k]]
        k = next((i for i, q in enumerate(seq) if r[q] >= FACADE_R), None)
        if k is None or k == 0:
            return None
        others = [q for q in seq[:k] if r[q] < OTHER_R]
        if not others or abs(s[seq[0]] - s[seq[k]]) < min_run:
            return None
        span_other = abs(s[others[0]] - s[others[-1]]) + (float(np.median(np.abs(np.diff(s)))) if len(s) > 1 else 0.0)
        if span_other < min_run:
            return None
        inner = [q for q in seq[k:] if abs(s[q] - s[seq[k]]) <= FACADE_WIN_M]
        if not inner or abs(s[inner[-1]] - s[seq[k]]) < min_facade:
            return None
        if np.mean([r[q] >= FACADE_R for q in inner]) < FACADE_FRAC:
            return None
        last_other, first_fac = others[-1], seq[k]
        a, c = s[last_other], s[first_fac]
        ra, rc = r[last_other], r[first_fac]
        t = float(np.clip((mid - ra) / (rc - ra), 0, 1)) if rc != ra else 0.5
        return {"s": round(float(a + t * (c - a)), 2), "width": round(float(abs(c - a)), 2),
                "other_mean": round(float(np.mean([r[q] for q in seq[:k]])), 3)}

    out["left"] = scan(list(range(len(s))))
    out["right"] = scan(list(range(len(s) - 1, -1, -1)))
    return out


def _primary_face(e: dict, fe: dict[str, dict]) -> str | None:
    """写真の主な面：鎖の対応点が一番多い面 → 登録の face → 写る所が一番広い面。"""
    pbf = (e.get("check") or {}).get("points_by_face") if isinstance(e.get("check"), dict) else None
    if pbf:
        cnt: dict[str, int] = {}
        for k, n in pbf.items():
            fid = k.split(":", 1)[-1]
            cnt[fid] = cnt.get(fid, 0) + int(n)
        for fid in sorted(cnt, key=lambda x: -cnt[x]):
            if fid in fe:
                return fid
    if e.get("face") in fe:
        return e["face"]
    if not fe:
        return None
    return max(fe, key=lambda fid: float((fe[fid].get("cover") or {}).get("area_m2") or 0))


def _bay_pitch(f: dict) -> float | None:
    bays = f.get("bays")
    if not isinstance(bays, dict):
        return None
    p = bays.get("pitch")
    v = R_._mval(p) if p is not None else None
    if v:
        return float(v)
    n = R_._mval(bays.get("count"))
    if n and n >= 2:
        return float(R_.face_frame(f)[3] / n)
    return None


def snap_to_pitch(d: float, pitch: float | None) -> tuple[float, int | None]:
    """d が柱間の整数倍（0 でない）に SNAP_FRAC×柱間 以内で近ければ、その整数倍と倍数を返す。"""
    if not pitch or pitch <= 0:
        return d, None
    k = int(round(d / pitch))
    if k != 0 and abs(d - k * pitch) <= SNAP_FRAC * pitch:
        return k * pitch, k
    return d, None


def snap_in_range(rng: list[float], pitch: float | None) -> tuple[float, int | None]:
    """すべりの量の幅 [lo, hi] の中か、その外 SNAP_FRAC×柱間 以内にある、0 でない柱間の整数倍。ちょうど 1 つの時だけ
    (その倍数の量, 倍数)。無いか 2 つ以上なら (真ん中, None)（どの倍数か決まらないので自動では直さない）。"""
    lo, hi = float(min(rng)), float(max(rng))
    mid = (lo + hi) / 2
    if not pitch or pitch <= 0:
        return mid, None
    cands = [k for k in range(int(np.floor((lo - SNAP_FRAC * pitch) / pitch)), int(np.ceil((hi + SNAP_FRAC * pitch) / pitch)) + 1)
             if k != 0 and lo - SNAP_FRAC * pitch <= k * pitch <= hi + SNAP_FRAC * pitch]
    if len(cands) != 1:
        return mid, None          # 候補が無いか、2 つ以上（端に窓の無い余白が広く、どの倍数か決まらない）→ 自動では直さない
    return cands[0] * pitch, cands[0]


def end_check(e: dict, b: dict, face_id: str | None = None, cache: PatchCache | None = None) -> dict:
    """写真 1 枚の端の確かめ。面（face_id か、写真の主な面 _primary_face）について
    {"status": "ok"|"slip"|"conflict"|"no_end"|"no_face", "face", "d_m", "ends": {...}, "tol_m"}。"""
    import cv2
    cache = cache or PatchCache()
    fe = _face_entries(e, b)
    fmap = {f["id"]: f for f in b.get("faces", []) if f.get("from") and f.get("to")}
    fe = {k: v for k, v in fe.items() if k in fmap}
    fid = face_id if face_id is not None else _primary_face(e, fe)
    if fid is None or fid not in fe:
        return {"status": "no_face", "reason": "確かめる面が写っていない"}
    f = fmap[fid]
    img = cache.image(e)
    if img is None:
        return {"status": "no_image", "face": fid, "reason": "写真が読めない"}
    _, _, _, L = R_.face_frame(f)
    top = R_.face_top(b, f)
    fx = _extended(f, EXT_M)
    rect = (0.0, L + 2 * EXT_M, 0.0, top)
    S, Z = CV.pixel_grid(rect, END_PPM)
    pf = CV.photo_fields(fe[fid], fx, S, Z)
    us = pf["in_frame"] & (pf["angle"] < MAX_ANGLE_DEG)
    if us.sum() < 50:
        return {"status": "no_end", "face": fid, "reason": "面がほとんど写らない"}
    us &= pf["dens"] >= MIN_DENS_RATIO * float(np.median(pf["dens"][us]))     # 斜めで粗い所（ぼやけて面らしさが落ちる）は使わない
    if us.sum() < 50:
        return {"status": "no_end", "face": fid, "reason": "面がほとんど写らない"}
    warped = CV.warp_to_face(img, fe[fid], fx, rect, END_PPM, float(np.median(pf["dens"][us])))
    us &= ~vegetation(warped)
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY).astype(np.float32)
    prof = band_profile(gray, us, S[0] - EXT_M, END_PPM, L, BAND_M, STEP_M)
    ends = observed_ends(prof["s"], prof["r"])
    # 見えている端（窓の段が並ぶ所の端）は、面の端と「柱割りから出す窓の並びの端」の間に来る（端に窓の無い壁の余白がある面。
    # 12/1 実験 C の建物 A・B）。その幅 [lo, hi] を持たせて比べ、すべりの量 d も幅で持つ
    refs = {"left": sorted([0.0, _window_region(f, L)[0]]), "right": sorted([_window_region(f, L)[1], L])}
    tol = END_K * float(np.hypot(END_TOL_M, _face_len_sigma(f)))
    ds = []
    for side in ("left", "right"):
        if ends[side] is None:
            continue
        lo, hi = refs[side]
        s_obs = ends[side]["s"]
        if lo - tol <= s_obs <= hi + tol:
            ds.append((side, 0.0, 0.0, 0.0))
        else:
            dlo, dhi = lo - s_obs, hi - s_obs
            ds.append((side, (dlo + dhi) / 2, dlo, dhi))
    res = {"face": fid, "ends": ends, "tol_m": round(tol, 2), "L_m": round(L, 3),
           "ref_m": {k: [round(v, 2) for v in refs[k]] for k in refs},
           "d_by_end": {k: round(v, 2) for k, v, _, _ in ds}}
    if not ds:
        return {**res, "status": "no_end"}
    bad = [x for x in ds if x[1] != 0.0]
    if not bad:
        return {**res, "status": "ok", "d_m": 0.0}
    if len(ds) == 2 and (len(bad) == 1 or max(bad[0][2], bad[1][2]) - tol > min(bad[0][3], bad[1][3]) + tol):
        return {**res, "status": "conflict",
                "reason": f"左右の端の食い違いが合わない（{ds[0][0]} {ds[0][1]:+.2f} m、{ds[1][0]} {ds[1][1]:+.2f} m）"}
    dlo = max(x[2] for x in bad)
    dhi = min(x[3] for x in bad)
    if dlo > dhi:
        dlo, dhi = min(x[2] for x in bad), max(x[3] for x in bad)
    return {**res, "status": "slip", "d_m": round((dlo + dhi) / 2, 2), "d_range_m": [round(dlo, 2), round(dhi, 2)]}


def _window_region(f: dict, L: float) -> tuple[float, float]:
    """柱割り（bays）から出す窓の並びの範囲 [最初の窓の左, 最後の窓の右]（面の s、m）。分からなければ [0, L]。"""
    bays = f.get("bays") if isinstance(f.get("bays"), dict) else {}
    mf, p, n = R_._mval(bays.get("margin_from")), R_._mval(bays.get("pitch")), R_._mval(bays.get("count"))
    pw = R_._mval(bays.get("pier_width")) or 0.0
    if mf is None or p is None or n is None:
        return 0.0, L
    lo, hi = mf + pw / 2, mf + n * p - pw / 2
    if not (0.0 <= lo < hi <= L + 1.0):
        return 0.0, L
    return float(lo), float(min(hi, L))


# --- 直す・まとめ -------------------------------------------------------------------------------

def shift_entry(e: dict, b: dict, face_id: str, ds: float, dz: float = 0.0) -> dict:
    """カメラを面 face_id に沿って ds（面の向き）・dz（上）だけ動かした登録を返す（向き・焦点はそのまま）。"""
    f = next(x for x in b["faces"] if x["id"] == face_id)
    _, u, _, _ = R_.face_frame(f)
    cam = e["camera"]
    R = np.array(cam["R_cv"], float)
    C = -R.T @ np.array(cam["t_cv"], float).reshape(3)
    C2 = C + np.array([u[0] * ds, u[1] * ds, dz])
    t2 = -R @ C2
    w, h = e.get("image_size") or cam.get("image_size")
    ground = float(C[2]) - float(cam["camera_height_m"]) if cam.get("camera_height_m") is not None else None
    cam2 = R_.camera_dict(R, t2, float(cam["focal_px"]), int(w), int(h), ground)
    out = {**e, "camera": cam2, "visible_faces": R_.visible_faces(b, cam2)}
    chk = dict(e.get("check") or {})
    chk.pop("inlier_s_by_face", None)          # 対応の位置は、すべった時の物で意味が無い
    chk.pop("anchor", None)
    chk["camera_height_m"] = cam2.get("camera_height_m")
    out["check"] = chk
    prev = list(e.get("slip_corrections") or [])
    prev.append({"camera_xyz_before": cam.get("camera_xyz"), "face": face_id, "shift_m": [round(ds, 2), round(dz, 2)]})
    out["slip_corrections"] = prev
    return out


def verify(e: dict, b: dict, refs_verified: bool = True, cache: PatchCache | None = None) -> tuple[dict | None, dict]:
    """登録 e を確かめ、使える登録（直した物か、そのまま）と記録を返す。使えなければ (None, 記録)。
      端が見えて合う → そのまま（"ok_end"）
      端が見えて食い違う → d（柱間の倍数に合わせる）だけ動かし、端を確かめ直して合えば直した登録（"corrected"）
      端が見えない → 鎖の相手がみな確かめ済み（refs_verified）ならそのまま（"inherited"）、でなければ使わない
    """
    cache = cache or PatchCache()
    rec: dict = {}
    fe = {k: v for k, v in _face_entries(e, b).items()}
    pf = _primary_face(e, fe)
    per = R_.periodic_faces(b)
    if pf is None or pf not in per:
        rec["status"] = "not_periodic"
        rec["note"] = f"写真の主な面（{pf}）は柱割りがくり返す面でないので、すべりの確かめはしない"
        return e, rec
    ec = end_check(e, b, face_id=pf, cache=cache)
    rec["end"] = _brief(ec)
    if ec["status"] == "ok":
        rec["status"] = "ok_end"
        return e, rec
    if ec["status"] == "slip":
        f = next(x for x in b["faces"] if x["id"] == ec["face"])
        d, k = snap_in_range(ec.get("d_range_m") or [ec["d_m"], ec["d_m"]], _bay_pitch(f))
        others = [v.get("other_mean") for v in (ec.get("ends") or {}).values() if v]
        strong = k is not None and others and max(others) < FIX_OTHER_MAX
        if not strong:
            rec["status"] = "slip_suspected"
            rec["reason"] = (f"見えている面の端が棟 JSON の端と {ec['d_m']:+.2f} m 食い違う（面 {ec['face']}）。"
                             + ("柱間の何本分か一つに決まらない（端に窓の無い余白があると、見えている端が角か窓の始まりか分からない）"
                                if k is None else "端の外側がはっきり面でないとは言えない")
                             + "ので、自動では直さない。写真の位置を確かめる（目印で登録し直す・外す）")
            return None, rec
        e2 = shift_entry(e, b, ec["face"], d, 0.0)
        ec2 = end_check(e2, b, face_id=ec["face"], cache=cache)
        rec["end_after_fix"] = _brief(ec2)
        if ec2["status"] == "ok":
            rec.update({"status": "corrected", "shift_m": round(d, 3), "bays": k,
                        "how": ("柱間の整数倍に合わせた" if k else "見えている端との差のまま")})
            return e2, rec
        rec["status"] = "slip_unfixed"
        rec["reason"] = (f"見えている面の端が棟 JSON の端と {ec['d_m']:+.2f} m 食い違う（面 {ec['face']}）。"
                         f"{d:+.2f} m 動かして確かめ直しても合わない（{ec2['status']}）")
        return None, rec
    if ec["status"] == "conflict":
        rec["status"] = "conflict"
        rec["reason"] = f"見えている面の両端が棟 JSON と合わない：{ec.get('reason')}"
        return None, rec
    if ec["status"] in ("no_end", "no_face") and refs_verified:
        rec["status"] = "inherited"
        rec["note"] = "面の端が写らないので、位置は鎖の相手（確かめ済み）から受け継いだ物。柱割りの何本目かは確かめていない"
        return e, rec
    rec["status"] = "unverified"
    rec["reason"] = (f"面の端が写らず（{ec['status']}）、鎖の相手も確かめ済みでない。柱割りの何本目か確かめられない")
    return None, rec


def _brief(d: dict) -> dict:
    keep = ("status", "face", "d_m", "ends", "tol_m", "d_by_end", "L_m", "reason")
    return {k: v for k, v in d.items() if k in keep}


# --- 台帳を後から確かめる（photos slip-check）----------------------------------------------------

def check_registry(reg: dict, b: dict, photos: list[str] | None = None, apply: bool = False, log=print) -> list[dict]:
    """棟の登録を、種（鎖でない登録）→ 鎖の登録（登録した順）の順に確かめる。
    鎖の登録で端が写らない写真は、鎖の相手（via）がみなこの確かめで「そのまま使える」だった時だけ受け継ぐ。
    相手が直された・外された写真なら "reregister"（すべった相手から位置を受け継いだ疑い。外して鎖の登録をやり直す）。
    apply=True なら台帳を書き換える：直した登録に置き換え、使えない登録は外して not_registered に理由を書く。"""
    ents = [e for e in R_.entries_for(reg, b["id"]) if not photos or any(e["photo"].startswith(p) for p in photos)]
    ents.sort(key=lambda e: (1 if e.get("via") else 0, e.get("registered_at") or ""))
    cache = PatchCache()
    state: dict[str, str] = {}
    out = []
    for e in ents:
        via = list(e.get("via") or [])
        bad_via = [v for v in via if state.get(v) not in (None, "ok_end", "inherited", "not_periodic")]
        e2, rec = verify(e, b, refs_verified=not bad_via, cache=cache)
        if e2 is None and rec["status"] == "unverified" and bad_via:
            rec["status"] = "reregister"
            rec["reason"] = (f"面の端が写らず、鎖の相手 {bad_via} が直された・外された写真。すべった相手から位置を受け継いだ疑いが"
                             "あるので外す（鎖の登録をやり直す）")
        state[e["photo"]] = rec["status"]
        row = {"photo": e["photo"], "face": e.get("face"), "status": rec["status"], "shift_m": rec.get("shift_m"),
               "bays": rec.get("bays"), "reason": rec.get("reason") or rec.get("note"), "end": rec.get("end")}
        out.append(row)
        log(f"  {e['photo'][:40]:<40} {rec['status']:<15}"
            + (f" {rec['shift_m']:+.2f} m（柱 {rec.get('bays')} 本分）" if rec.get("shift_m") is not None else "")
            + (f"  {row['reason'][:80]}" if row["reason"] and rec["status"] not in ("ok_end", "not_periodic", "inherited") else ""))
        if not apply:
            continue
        if e2 is not None:
            e2 = dict(e2)
            e2.setdefault("check", {})
            if isinstance(e2["check"], dict):
                e2["check"]["slip"] = rec
            reg["entries"] = [x for x in reg["entries"] if not (x["building"] == e["building"] and x["photo"] == e["photo"]
                                                              and x.get("face") == e.get("face"))]
            reg["entries"].append(e2)
        else:
            reg["entries"] = [x for x in reg["entries"] if not (x["building"] == e["building"] and x["photo"] == e["photo"]
                                                              and x.get("face") == e.get("face"))]
            R_._note_refused(reg, e, rec.get("reason") or rec["status"], rec["status"], "slip")
    return out

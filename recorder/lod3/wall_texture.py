"""壁・窓・扉に貼る写真の質感（テクスチャ）を、公開版の写真から面ごとに作る（11/19）。

先行の方法（`D:\\PLATEAU\\lod3\\research\\texture_prior_art.md`）から取り入れたこと：
- 面ごとに合成する。写真は足切りしてから使う（使える所の面積、位置合わせの誤差、外壁の読み係が「ずれ」とした写真）。
  国交省の技術資料 No.139 は 1 面に 1 枚の写真を射影変換するだけで、複数の写真の合成・遮蔽の除去・色合わせは課題として残していた。
- 3 枚以上の写真が重なる画素は、画素ごとの中央値で合成する（木・人・他の棟の遮蔽を消す。Ortin & Remondino）。
- 1〜2 枚しか無い画素は、点数の高い写真を 1 枚選ぶ（写真ごとに大きな領域で貼り、継ぎ目を減らす。Waechter ほか 2014 の考え）。
- 写真ごとの明るさ・色の差は、重なる所で基準と比べた 3 色の倍率で合わせる（Waechter ほかの全体の色合わせを簡単にした物）。
- どの写真にも写っていない所は無理に埋めず、その面の写った所の色の中央値で塗る（未観測として記録する）。
- 出力は PLATEAU 標準製品仕様書のテクスチャの決まり：JPEG、1 辺は 2 の累乗で 2048 px が基本・大規模建築物は 4096 px まで、
  余白は灰色 (90,90,90)、app:ParameterizedTexture・theme rgbTexture、見た目の出典のコード 4（手持ちカメラで撮った写真）。
  面の画像は 80 px/m（1.25 cm/px）で作り、1 つの CityGML の分を 4096 px の画像（アトラス）に詰める（recorder/lod3/atlas.py）。
  1 辺が 4096 px に収まらない面（タワー75 の高さ 72 m の面など）だけ、収まるまで解像度を下げる。
- 面ごとに、使った写真の枚数・実効の解像度（px/m）・写った割合・位置合わせの誤差を数値で残す。

使う写真は公開版（掲示物・人名・顔・ナンバーを灰色の箱で塗った版）だけ。使える所のマスクは寸法用の面の画像
（out/facade/<棟>/<面>/<写真>_mask.png、形だけで写真の中身は無い）から取る。
合成は見た目だけに使う。寸法の根拠にはしない（CLAUDE.md の決まり 3）。
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np

PPM = 80.0                  # 質感の画像の解像度（1.25 cm/px）。公開版の面の画像（recorder facade public）も既定で 80 px/m
MAX_VIEWS = 12              # 1 面に使う写真の上限（点数の高い順）
MAX_RMS_PX = 8.0            # 位置合わせの誤差（再投影の RMS、元の写真の px）がこれを超える写真は使わない
MIN_USABLE_M2 = 4.0
MEDIAN_MIN = 3              # この枚数以上が重なる画素は中央値
ERODE_PX = 2                # マスクの縁を削る（縁の引き伸ばされた画素を避ける）
REDACT_DILATE_PX = 3        # 個人情報の塗りつぶし箱の縁をわずかに広げ、灰枠の残骸を避ける（80 px/m 換算）
GAIN_CLIP = (0.6, 1.6)
MAX_SIDE = 4096             # 標準製品仕様書：1 辺 2048 px が基本、大規模建築物は 4096 px まで
PAD_RGB = (90, 90, 90)      # 標準製品仕様書：アトラスの背景は黒か灰色 (90,90,90)
MIN_FACE_COVERAGE = 0.25    # 面の写った割合がこれ未満なら無理に貼らず、素材色へフォールバックする
MIN_REPEAT_COVERAGE = 0.50  # 柱間リピート補完は面の半分以上が写っている時だけ行う（端切れの反復を防ぐ）
REPEAT_Z_MIN_M = 5.0        # 1 階・地上付近（階段・植え込み・歩道など非反復帯）は柱間リピートしない
INPAINT_MAX_DIST_PX = 24    # cv2.inpaint は境界からこの距離以内の小穴だけに限り、巨大な未観測領域を引き伸ばさない
VEG_EXG = 0.08              # 緑の葉（2G−R−B の正規化値）は柱間リピートのコピー元や壁の代表色に使わない
FACADE = Path("out") / "facade"
PUBLIC = Path("out") / "facade_public"
RESULT_FILES = ("detections.json", "fused.json", "refined.json", "final.json", "compare.json")


PUBLIC_LONG = 1600          # 公開版の写真の長辺（px）
_IDX: dict = {}


def _public_ratio(photo: str, root: Path, public_long: int | None = None) -> float:
    """公開版の写真の縮小の比（公開版の長辺 ÷ 元の写真の長辺）。public_long は面の画像を作った時の公開版の長辺
    （元の解像度の公開版なら比は 1）。分からなければ 1600 px として計算する。"""
    key = str(Path(root).resolve())
    if key not in _IDX:
        try:
            d = json.loads((Path(root) / "data" / "photos" / "index.json").read_text(encoding="utf-8"))
            d = d["photos"] if isinstance(d, dict) else d
            _IDX[key] = {p["id"]: p for p in d if isinstance(p, dict)}
        except (OSError, ValueError):
            _IDX[key] = {}
    p = _IDX[key].get(photo) or {}
    long = max(int(p.get("width") or 0), int(p.get("height") or 0))
    return min(1.0, (public_long or PUBLIC_LONG) / long) if long else 1.0


def _rms(meta: dict) -> float | None:
    reg = meta.get("registration") or {}
    for k in ("reproj_rms_px", "pose_holdout_px", "reproj_median_px"):
        v = reg.get(k)
        if isinstance(v, (int, float)):
            return float(v)
    return None


def _vegetation_mask(bgr: np.ndarray) -> np.ndarray:
    """緑の葉（木・植え込み）のマスク。柱間コピー元や壁の代表色から外す。"""
    w = bgr.astype(np.float32)
    B, G, R = w[..., 0], w[..., 1], w[..., 2]
    exg = (2.0 * G - R - B) / np.maximum(R + G + B, 1.0)
    return exg > VEG_EXG


def _wall_fill_color(out: np.ndarray, seen: np.ndarray) -> np.ndarray:
    """未観測領域を単色で塗る時の壁の代表色（BGR）。暗い窓・影・青空・緑の葉を除いた中央値。"""
    px = out[seen]
    if len(px) == 0:
        return np.array(PAD_RGB[::-1], np.float32)
    b, g, r = px[:, 0], px[:, 1], px[:, 2]
    lum = 0.114 * b + 0.587 * g + 0.299 * r
    exg = (2.0 * g - r - b) / np.maximum(r + g + b, 1.0)
    sky = (b > r + 25.0) & (b > 140.0)
    wall = (lum >= 55.0) & (lum <= 230.0) & (exg <= VEG_EXG) & (~sky)
    if wall.sum() >= max(200, int(0.05 * len(px))):
        return np.median(px[wall], axis=0)
    return np.median(px, axis=0)


def _window_template(rect: tuple[float, float, float, float], win_rects: list[dict], ppm: float = 10.0) -> tuple[np.ndarray, int, int] | None:
    """3D の窓の配置から、横ずれ検証用のテンプレート（壁=+1, 窓=-1）と照合する行範囲を作る。"""
    s0, s1, z0, z1 = rect
    W = max(1, int(round((s1 - s0) * ppm)))
    H = max(1, int(round((z1 - z0) * ppm)))
    if not win_rects or len(win_rects) < 3 or W < 40 or H < 40:
        return None
    tmpl = np.ones((H, W), np.float32)
    for w in win_rects:
        xa = max(0, int(round((float(w["s0"]) - s0) * ppm)))
        xb = min(W, int(round((float(w["s1"]) - s0) * ppm)))
        ya = max(0, int(round((z1 - float(w["z1"])) * ppm)))
        yb = min(H, int(round((z1 - float(w["z0"])) * ppm)))
        if xb > xa and yb > ya:
            tmpl[ya:yb, xa:xb] = -1.0
    # 1 階は階段・植え込み・ピロティが多いため、上層に 3 個以上窓があれば上層帯で照合する
    upper = [w for w in win_rects if float(w["z0"]) >= 9.0]
    band = upper if len(upper) >= 3 else win_rects
    wz0 = max(z0, min(float(w["z0"]) for w in band) - 0.5)
    wz1 = min(z1, max(float(w["z1"]) for w in band) + 0.5)
    ry0 = max(0, int(round((z1 - wz1) * ppm)))
    ry1 = min(H, int(round((z1 - wz0) * ppm)))
    if ry1 - ry0 < 20 or tmpl[ry0:ry1].std() < 0.1:
        return None
    return tmpl, ry0, ry1


def _corr_at_shift(img_s: np.ndarray, msk_s: np.ndarray, tmpl: np.ndarray, ry0: int, ry1: int,
                   ox0: float, oy0: int, ds_m: float, ppm: float) -> float | None:
    H, W = tmpl.shape
    ox = int(round(ox0 + ds_m * ppm))
    xa, ya = max(0, ox), max(ry0, oy0)
    xb, yb = min(W, ox + img_s.shape[1]), min(ry1, oy0 + img_s.shape[0])
    if xb - xa < 30 or yb - ya < 20:
        return None
    sub_m = msk_s[ya - oy0:yb - oy0, xa - ox:xb - ox]
    if sub_m.sum() < max(400, int(0.15 * (xb - xa) * (yb - ya))):
        return None
    sub_i = img_s[ya - oy0:yb - oy0, xa - ox:xb - ox][sub_m]
    sub_t = tmpl[ya:yb, xa:xb][sub_m]
    if sub_i.std() < 1.0 or sub_t.std() < 0.1:
        return None
    return float(np.corrcoef(sub_i, sub_t)[0, 1])


def _scan_shifts(v: dict, rect: tuple[float, float, float, float], tmpl: np.ndarray, ry0: int, ry1: int,
                 lo: float, hi: float, step: float, ppm: float = 10.0) -> list[tuple[float, float]]:
    import cv2

    s0, _, _, z1 = rect
    r = ppm / float(v["ppm"])
    gray = cv2.cvtColor(v["img"], cv2.COLOR_BGR2GRAY)
    size = (max(1, int(round(gray.shape[1] * r))), max(1, int(round(gray.shape[0] * r))))
    img_s = cv2.resize(gray, size, interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR).astype(np.float32)
    msk_s = cv2.resize(v["mask"].astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    ox0 = (float(v["meta"]["origin_m"]["s"]) - s0) * ppm
    oy0 = int(round((z1 - float(v["meta"]["origin_m"]["z_top"])) * ppm))
    pts = []
    for ds_m in np.arange(lo, hi + 1e-6, step):
        c = _corr_at_shift(img_s, msk_s, tmpl, ry0, ry1, ox0, oy0, float(ds_m), ppm)
        if c is not None:
            pts.append((float(ds_m), c))
    return pts


def _realign_slipped_views(cands: list[dict], ga_map: dict[str, dict], rect: tuple[float, float, float, float],
                           win_rects: list[dict]) -> tuple[list[dict], list[dict]] | None:
    """gaiheki の基準群自体が 3D の窓の並びに対して大きく横すべりしているか検証し、
    すべっていた場合のみ、3D 窓テンプレート＋写真間の重なり照合（NCC）で正しい位置へ再整合する。
    基準群が合っていれば None を返し、従来どおりの選別を使う。"""
    import cv2

    built = _window_template(rect, win_rects, ppm=10.0)
    if built is None:
        return None
    tmpl, ry0, ry1 = built
    refs = [v for v in cands if (ga_map.get(v["photo"]) or {}).get("usable", True)
            and abs((ga_map.get(v["photo"]) or {}).get("shift_m") or 0.0) <= 0.5]
    if not refs:
        return None

    # Step 1: 基準群自体が大きくすべっているかチェック
    corr0s, slipped_ds = [], []
    for v in refs:
        pts = _scan_shifts(v, rect, tmpl, ry0, ry1, -30.0, 30.0, 0.25, ppm=10.0)
        if not pts:
            continue
        c0 = min(pts, key=lambda x: abs(x[0]))
        c0_val = c0[1] if abs(c0[0]) <= 0.3 else None
        best_ds, best_c = max(pts, key=lambda x: x[1])
        if c0_val is not None:
            corr0s.append(c0_val)
            if c0_val < 0.25 and best_c >= 0.45 and (best_c - c0_val) >= 0.25 and abs(best_ds) > 1.5:
                slipped_ds.append(best_ds)
    if not corr0s or len(slipped_ds) * 2 < len(corr0s) or float(np.median(corr0s)) >= 0.20:
        return None

    delta_a = float(np.median(slipped_ds))
    # Step 2: 予測シフト（shift_m + delta_a）付近で高い相関が出る確定アンカー群を作る
    anchors, rest_cands, skipped = [], [], []
    for v in cands:
        ga = ga_map.get(v["photo"])
        if ga is None:
            skipped.append({"photo": v["photo"], "why": "外壁の読み係の位置合わせ記録が無い"})
            continue
        sh = ga.get("shift_m")
        if sh is None or (not ga.get("usable", True) and abs(float(sh)) <= 0.5):
            skipped.append({"photo": v["photo"], "why": f"外壁の読み係が横ずれ以外の不備で除外（{ga.get('note', '')[:30]}）"})
            continue
        pred = float(sh) + delta_a
        pts = _scan_shifts(v, rect, tmpl, ry0, ry1, pred - 2.5, pred + 2.5, 0.1, ppm=10.0)
        best_pred = max(pts, key=lambda x: x[1]) if pts else None
        if best_pred is not None and best_pred[1] >= 0.45:
            anchors.append((v, best_pred[0], best_pred[1]))
        else:
            rest_cands.append((v, pred))

    if not anchors:
        return None

    # 確定アンカー群のグレースケール合成（20 px/m）を作り、残り候補の周期曖昧性を画像 NCC で解く
    s0, s1, z0, z1 = rect
    appm = 20.0
    W = max(1, int(round((s1 - s0) * appm)))
    H = max(1, int(round((z1 - z0) * appm)))
    stack = np.full((len(anchors), H, W), np.nan, np.float32)
    for i, (v, ds, _) in enumerate(anchors):
        r = appm / float(v["ppm"])
        gray = cv2.cvtColor(v["img"], cv2.COLOR_BGR2GRAY)
        size = (max(1, int(round(gray.shape[1] * r))), max(1, int(round(gray.shape[0] * r))))
        gs = cv2.resize(gray, size, interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR).astype(np.float32)
        ms = cv2.resize(v["mask"].astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
        ox = int(round((float(v["meta"]["origin_m"]["s"]) + ds - s0) * appm))
        oy = int(round((z1 - float(v["meta"]["origin_m"]["z_top"])) * appm))
        xa, ya = max(0, ox), max(0, oy)
        xb, yb = min(W, ox + gs.shape[1]), min(H, oy + gs.shape[0])
        if xb > xa and yb > ya:
            sub_m = ms[ya - oy:yb - oy, xa - ox:xb - ox]
            layer = np.full((yb - ya, xb - xa), np.nan, np.float32)
            layer[sub_m] = gs[ya - oy:yb - oy, xa - ox:xb - ox][sub_m]
            stack[i, ya:yb, xa:xb] = layer
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        anchor_img = np.nanmedian(stack, axis=0)
    anchor_valid = np.isfinite(anchor_img)
    ay0 = max(0, int(round(ry0 * (appm / 10.0))))
    ay1 = min(H, int(round(ry1 * (appm / 10.0))))

    def ncc_with_anchor(v: dict, ds_center: float) -> tuple[float, float] | None:
        r = appm / float(v["ppm"])
        gray = cv2.cvtColor(v["img"], cv2.COLOR_BGR2GRAY)
        size = (max(1, int(round(gray.shape[1] * r))), max(1, int(round(gray.shape[0] * r))))
        gs = cv2.resize(gray, size, interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR).astype(np.float32)
        ms = cv2.resize(v["mask"].astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
        oy = int(round((z1 - float(v["meta"]["origin_m"]["z_top"])) * appm))
        best = None
        for d in np.arange(ds_center - 0.5, ds_center + 0.51, 0.1):
            ox = int(round((float(v["meta"]["origin_m"]["s"]) + float(d) - s0) * appm))
            xa, ya = max(0, ox), max(ay0, oy)
            xb, yb = min(W, ox + gs.shape[1]), min(ay1, oy + gs.shape[0])
            if xb - xa < 60 or yb - ya < 40:
                continue
            ov = anchor_valid[ya:yb, xa:xb] & ms[ya - oy:yb - oy, xa - ox:xb - ox]
            if ov.sum() < 4000:
                continue
            a = anchor_img[ya:yb, xa:xb][ov]
            b_ = gs[ya - oy:yb - oy, xa - ox:xb - ox][ov]
            if a.std() < 1.0 or b_.std() < 1.0:
                continue
            c = float(np.corrcoef(a, b_)[0, 1])
            if best is None or c > best[0]:
                best = (c, float(d))
        return best

    selected = list(anchors)
    for v, pred in rest_cands:
        pts = _scan_shifts(v, rect, tmpl, ry0, ry1, -30.0, 30.0, 0.2, ppm=10.0)
        # 局所極大の候補＋予測位置を集める
        cand_ds = []
        for idx in range(len(pts)):
            c = pts[idx][1]
            if c < 0.25:
                continue
            l_ok = idx == 0 or c >= pts[idx - 1][1]
            r_ok = idx == len(pts) - 1 or c >= pts[idx + 1][1]
            if l_ok and r_ok:
                cand_ds.append(pts[idx])
        cand_ds.sort(key=lambda x: -x[1])
        picks = []
        for d, c in cand_ds:
            if all(abs(d - pd) >= 2.0 for pd, _ in picks):
                picks.append((d, c))
            if len(picks) >= 6:
                break
        if all(abs(pred - pd) >= 1.0 for pd, _ in picks):
            picks.append((pred, 0.3))
        best_match = None
        for d, cw in picks:
            res = ncc_with_anchor(v, d)
            if res is None:
                continue
            ncc, d_ref = res
            if ncc >= 0.50 and (best_match is None or ncc > best_match[0]):
                best_match = (ncc, d_ref, cw)
        if best_match is not None:
            selected.append((v, best_match[1], best_match[0]))
        else:
            skipped.append({"photo": v["photo"], "why": "3D 窓・基準写真との照合が合わない（歪み・ずれ）"})

    out = []
    for v, ds, _ in selected:
        meta2 = json.loads(json.dumps(v["meta"]))
        meta2["origin_m"]["s"] = float(meta2["origin_m"]["s"]) + ds
        out.append({**v, "meta": meta2, "auto_shift_m": round(ds, 2)})
    return out, skipped


def face_views(bid: str, fid: str, gaiheki: dict | None = None, root: Path = Path("."),
               rect: tuple[float, float, float, float] | None = None,
               win_rects: list[dict] | None = None) -> tuple[list[dict], list[dict]]:
    """面の公開版の画像を集め、足切りする。戻り値 (使う物, 外した物と理由)。"""
    import cv2

    pub_dir, fac_dir = root / PUBLIC / bid / fid, root / FACADE / bid / fid
    ga_map = {a["photo"]: a for a in (gaiheki or {}).get("photo_alignment") or [] if isinstance(a, dict) and a.get("photo")}
    bad = {}
    for ph, a in ga_map.items():
        if not a.get("usable", True) or abs(a.get("shift_m") or 0) > 0.5:
            bad[ph] = f"外壁の読み係が位置合わせのずれを見つけた（{a.get('shift_m')} m）"

    can_realign = bool(ga_map and rect is not None and win_rects and len(win_rects) >= 3)
    cands, skipped = [], []
    for mj in sorted(pub_dir.glob("*.json")) if pub_dir.exists() else []:
        if mj.name in RESULT_FILES:
            continue
        meta = json.loads(mj.read_text(encoding="utf-8"))
        ph = meta.get("photo")
        why = None
        rms = _rms(meta)
        if ph in bad and not can_realign:
            why = bad[ph]
        elif (meta.get("usable_m2") or 0) < MIN_USABLE_M2:
            why = f"使える所が {meta.get('usable_m2')} m² と小さい"
        elif rms is not None and rms > MAX_RMS_PX:
            why = f"位置合わせの誤差 {rms:.1f} px が {MAX_RMS_PX:g} px を超える"
        img_p = pub_dir / meta.get("image", "")
        mask_p = pub_dir / meta.get("mask", "")                 # 公開版と同じ解像度のマスク（recorder facade public）
        if not mask_p.is_file():
            mask_p = fac_dir / meta.get("mask", "")             # 無ければ窓の検出用（40 px/m）を拡大して使う
        if why is None and not (img_p.is_file() and mask_p.is_file()):
            why = "画像かマスクが無い"
        if why:
            skipped.append({"photo": ph, "why": why})
            continue
        img = cv2.imdecode(np.fromfile(str(img_p), np.uint8), cv2.IMREAD_COLOR)
        mask = cv2.imdecode(np.fromfile(str(mask_p), np.uint8), cv2.IMREAD_GRAYSCALE)
        if img is not None and mask is not None and img.shape[:2] != mask.shape[:2]:
            r = img.shape[1] / mask.shape[1]
            if abs(img.shape[0] / mask.shape[0] - r) < 0.02:     # 解像度だけ違う（同じ範囲）なら最近傍で拡大
                mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        if img is None or mask is None or img.shape[:2] != mask.shape[:2]:
            skipped.append({"photo": ph, "why": "画像とマスクの大きさが合わない"})
            continue
        vppm = float(meta.get("px_per_m") or 40.0)
        valid = mask > 0
        red_p = pub_dir / (meta.get("redact_mask") or "")
        n_red = 0
        if meta.get("redact_mask") and red_p.is_file():          # 個人情報を塗った箱は「写っていない」扱い
            red = cv2.imdecode(np.fromfile(str(red_p), np.uint8), cv2.IMREAD_GRAYSCALE)
            if red is not None and red.shape == valid.shape:
                rm = red > 0
                n_red = int((valid & rm).sum())
                d_px = max(1, int(round(REDACT_DILATE_PX * vppm / 80.0)))
                rm_d = cv2.dilate(rm.astype(np.uint8), np.ones((2 * d_px + 1, 2 * d_px + 1), np.uint8)) > 0
                valid &= ~rm_d
        # 公開版の写真は縮小してある（長辺 1600 px）ので、面の上の実効の解像度は元の写真の値 × 縮小の比
        dens = float(meta.get("median_photo_px_per_m") or 0) * _public_ratio(ph, root, meta.get("public_long"))
        score = dens / (1.0 + (rms or 0.0) / 4.0)      # 解像度が高く、位置合わせの誤差が小さい写真ほど上
        cands.append({"photo": ph, "meta": meta, "img": img, "mask": valid, "rms": rms, "dens": dens, "score": score,
                      "ppm": vppm, "redacted_m2": round(n_red / (vppm * vppm), 2)})

    use = []
    if can_realign:
        realigned = _realign_slipped_views(cands, ga_map, rect, win_rects)
        if realigned is not None:
            use, skip2 = realigned
            skipped.extend(skip2)
        else:
            for v in cands:
                if v["photo"] in bad:
                    skipped.append({"photo": v["photo"], "why": bad[v["photo"]]})
                else:
                    use.append(v)
    else:
        use = cands

    use.sort(key=lambda v: -v["score"])
    for v in use[MAX_VIEWS:]:
        skipped.append({"photo": v["photo"], "why": f"点数が上位 {MAX_VIEWS} 枚に入らない"})
    return use[:MAX_VIEWS], skipped


def _fill_unseen_core(out: np.ndarray, seen: np.ndarray, pitch_px: float | None,
                      z_range: tuple[float, float] | None = None,
                      wall_bgr: np.ndarray | None = None) -> tuple[np.ndarray, dict, np.ndarray]:
    """未観測画素の補完本体。戻り値 (BGR 画像, 記録, 実写＋局所補完された画素マスク)。"""
    import cv2

    H, W = seen.shape
    filled = seen.copy()
    n_rep = 0
    # 1. 柱間リピート補完：面の半分以上が写っている時の局所欠損（垂れ幕など）に限る。
    #    1 階（z < REPEAT_Z_MIN_M）の非反復帯や緑の葉（木）はコピーしない。
    if pitch_px and pitch_px > 8 and float(seen.mean()) >= MIN_REPEAT_COVERAGE:
        eligible = ~seen
        if z_range is not None:
            z0, z1 = z_range
            if z1 > z0:
                y_cut = int(round((z1 - REPEAT_Z_MIN_M) / (z1 - z0) * H))
                y_cut = max(0, min(H, y_cut))
                eligible[y_cut:, :] = False
        # 幅が大きすぎる巨大な未観測帯はリピートしない（局所欠損 2.5 柱間幅以内だけ）
        n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(eligible.astype(np.uint8), connectivity=8)
        max_w = max(int(round(2.5 * pitch_px)), 1)
        keep_cc = np.zeros(n_cc, bool)
        if n_cc > 1:
            keep_cc[1:] = stats[1:, cv2.CC_STAT_WIDTH] <= max_w
        local_need = keep_cc[labels]
        good_src = seen & (~_vegetation_mask(out))
        if not good_src.any():
            good_src = seen
        for k in (1, -1, 2, -2, 3, -3):
            dx = int(round(k * pitch_px))
            if abs(dx) >= W:
                continue
            need = local_need & (~filled)
            if not need.any():
                break
            src = np.zeros_like(seen)
            if dx > 0:
                src[:, :-dx] = good_src[:, dx:]
            else:
                src[:, -dx:] = good_src[:, :dx]
            take = need & src
            ys, xs = np.nonzero(take)
            out[ys, xs] = out[ys, np.clip(xs + dx, 0, W - 1)]
            filled |= take
            n_rep += int(take.sum())

    # 2. 小さな穴・細い隙間だけ cv2.inpaint で埋め、巨大な未観測領域は穏やかな壁の単色にする
    rest = ~filled
    n_inp = 0
    n_flat = 0
    if rest.any():
        dist = cv2.distanceTransform(rest.astype(np.uint8), cv2.DIST_L2, 5)
        n_cc, labels = cv2.connectedComponents(rest.astype(np.uint8), connectivity=8)
        max_d = np.zeros(n_cc, np.float32)
        np.maximum.at(max_d, labels.ravel(), dist.ravel())
        is_small = np.zeros(n_cc, bool)
        if n_cc > 1:
            is_small[1:] = max_d[1:] <= INPAINT_MAX_DIST_PX
        small = is_small[labels]
        n_inp = int(small.sum())
        if n_inp:
            out = cv2.inpaint(out, small.astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA)
            filled |= small
        large = ~filled
        n_flat = int(large.sum())
        if n_flat:
            fill_c = wall_bgr if wall_bgr is not None else _wall_fill_color(out.astype(np.float32), seen)
            flat_img = np.empty_like(out)
            flat_img[:] = np.clip(np.round(fill_c), 0, 255).astype(np.uint8)
            # 境界 4 px だけなめらかに繋ぎ、不自然なエッジを避ける
            d_edge = cv2.distanceTransform(large.astype(np.uint8), cv2.DIST_L2, 5)
            alpha = np.clip(d_edge / 5.0, 0.0, 1.0)[..., None]
            # 境界外側の色を少しぼかして繋ぐため、未観測に fill_c を入れたうえで境界だけブレンド
            out_f = out.astype(np.float32)
            out_f[large] = fill_c
            seam = large & (d_edge <= 6.0)
            if seam.any():
                blur = cv2.GaussianBlur(out_f, (9, 9), 0)
                out_f[seam] = (alpha[seam] * fill_c + (1.0 - alpha[seam]) * blur[seam])
            out = np.clip(np.round(out_f), 0, 255).astype(np.uint8)

    total = H * W
    return out, {
        "filled_by_repeat": round(n_rep / total, 3),
        "filled_by_inpaint": round(n_inp / total, 3),
        "filled_by_flat": round(n_flat / total, 3),
    }, filled


def fill_unseen(out: np.ndarray, seen: np.ndarray, pitch_px: float | None,
                z_range: tuple[float, float] | None = None,
                wall_bgr: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """どの写真にも写っていない画素を埋める（見た目だけ。報告に「推定で埋めた割合」を残す）。
    1. 面の半分以上が写っており柱間のくり返しがあれば、上層の局所欠損（垂れ幕など）をとなりの柱間から写す。
    2. 境界から近い小さな穴だけ周りからなめらかに埋める（cv2.inpaint、Telea）。
    3. 巨大な未観測領域は引き伸ばさず、その面の壁の代表色（単色）で塗る。"""
    out8, info, _ = _fill_unseen_core(out, seen, pitch_px, z_range=z_range, wall_bgr=wall_bgr)
    return out8, info


def compose(rect: tuple[float, float, float, float], views: list[dict], ppm: float = PPM,
            pitch_m: float | None = None, min_coverage: float = 0.0,
            valid_out: dict | None = None) -> tuple[np.ndarray | None, dict]:
    """面の範囲（s0, s1, z0, z1、m）の画像を ppm px/m で合成する。戻り値 (BGR 画像か None, 記録)。
    写真ごとの面の画像の解像度（meta の px_per_m）が ppm と違えば合わせてから重ねる。
    pitch_m（柱間）があれば、局所的に写っていない所をとなりの柱間から写して埋める。"""
    import cv2

    s0, s1, z0, z1 = rect
    W, H = max(1, int(round((s1 - s0) * ppm))), max(1, int(round((z1 - z0) * ppm)))
    info = {"size_px": [W, H], "px_per_m": round(ppm, 2), "views": len(views)}
    if not views:
        return None, {**info, "why": "使える写真が無い"}
    n = len(views)
    S = np.zeros((n, H, W, 3), np.uint8)                # 写真ごとの層（uint8 で持ち、帯ごとに小数にする）
    V = np.zeros((n, H, W), bool)
    for i, v in enumerate(views):
        img, m = v["img"], v["mask"].astype(np.uint8)
        r = ppm / float(v.get("ppm") or ppm)
        if abs(r - 1.0) > 1e-6:
            size = (max(1, int(round(img.shape[1] * r))), max(1, int(round(img.shape[0] * r))))
            img = cv2.resize(img, size, interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR)
            m = cv2.resize(m, size, interpolation=cv2.INTER_NEAREST)
        e = max(1, int(round(ERODE_PX * ppm / 40.0)))   # マスクの縁を削る幅は 40 px/m で 2 px（＝5 cm）
        m = cv2.erode(m, np.ones((2 * e + 1, 2 * e + 1), np.uint8)) > 0
        ox = int(round((float(v["meta"]["origin_m"]["s"]) - s0) * ppm))
        oy = int(round((z1 - float(v["meta"]["origin_m"]["z_top"])) * ppm))
        h, w = img.shape[:2]
        xa, ya, xb, yb = max(0, ox), max(0, oy), min(W, ox + w), min(H, oy + h)
        if xb > xa and yb > ya:
            S[i, ya:yb, xa:xb] = img[ya - oy:yb - oy, xa - ox:xb - ox]
            V[i, ya:yb, xa:xb] = m[ya - oy:yb - oy, xa - ox:xb - ox]
    n_valid = V.sum(0)
    if not n_valid.any():
        return None, {**info, "why": "面の範囲に写っていない"}
    seen = n_valid > 0
    cov = float(seen.mean())
    if min_coverage > 0.0 and cov < min_coverage:
        return None, {**info, "coverage": round(cov, 3),
                      "why": f"写った割合が {cov * 100:.1f}% と小さく、面の大部分が未観測のため貼らない"}
    best = np.full((H, W), -1)
    for i in range(n):                                  # 点数の高い順に、まだ埋まっていない所へ
        best[V[i] & (best < 0)] = i
    many = n_valid >= MEDIAN_MIN

    def merge(gains: np.ndarray) -> np.ndarray:
        out = np.zeros((H, W, 3), np.float32)
        for r0 in range(0, H, 128):                     # 行の帯ごと（メモリを抑える）
            r1 = min(H, r0 + 128)
            Sb = np.clip(S[:, r0:r1].astype(np.float32) * gains[:, None, None, :], 0, 255)
            bb = best[r0:r1]
            ys, xs = np.nonzero(bb >= 0)
            ob = out[r0:r1]
            ob[ys, xs] = Sb[bb[ys, xs], ys, xs]
            sel = many[r0:r1]
            if sel.any():
                Sm = np.where(V[:, r0:r1, :, None], Sb, np.nan)
                with np.errstate(all="ignore"), warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)       # 写っていない画素の全 NaN（使わない）
                    med = np.nanmedian(Sm, axis=0)
                ob[sel] = med[sel]
        return out

    ref = merge(np.ones((n, 3), np.float32))
    gains = []
    for i in range(n):                                  # 写真ごとの 3 色の倍率（重なる所で基準に合わせる）
        m = V[i] & (n_valid >= 2)
        if m.sum() < 200:
            gains.append([1.0, 1.0, 1.0])
            continue
        g = np.median(ref[m], axis=0) / np.maximum(np.median(S[i][m], axis=0), 1.0)
        gains.append(list(np.clip(g, *GAIN_CLIP)))
    out = merge(np.array(gains, np.float32))
    del ref
    fill = _wall_fill_color(out, seen)
    out[~seen] = fill
    out8, fill_info, filled_mask = _fill_unseen_core(
        out.astype(np.uint8), seen, pitch_m * ppm if pitch_m else None,
        z_range=(z0, z1), wall_bgr=fill,
    )
    if valid_out is not None:
        valid_out["filled"] = filled_mask
    info.update(fill_info)
    info.update({
        "coverage": round(cov, 3),                              # どれかの写真に写った割合
        "coverage_median": round(float(many.mean()), 3),        # 3 枚以上が重なり、中央値で合成した割合
        "fill_bgr": [int(x) for x in fill],
        "used": [{
            "photo": v["photo"], "rms_px": v["rms"], "public_px_per_m": round(v["dens"], 1),
            "redacted_m2": v.get("redacted_m2", 0), "gain_bgr": [round(float(x), 3) for x in g],
            **({"auto_shift_m": v["auto_shift_m"]} if "auto_shift_m" in v else {}),
        } for v, g in zip(views, gains)],
        "effective_px_per_m": round(float(np.median([v["dens"] for v in views])), 1),
    })
    return out8, info


def face_ppm(rect, ppm: float = PPM, max_side: int = MAX_SIDE, margin: int = 2) -> float:
    """面を ppm px/m で作った時に 1 辺（＋アトラスの余白）が max_side を超えるなら、収まる解像度に下げる。"""
    s0, s1, z0, z1 = rect
    longest = max(s1 - s0, z1 - z0, 1e-6)
    return min(ppm, (max_side - 2 * margin) / longest * 0.999)

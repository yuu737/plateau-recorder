"""写真の位置合わせの確かさ（登録の σ）：最初の登録（目印の PnP）の視点の不確かさを、面の上の位置の不確かさに直す。

なぜ要るか（12/1 実験 C）
  鎖の登録は、最初の 1 枚（種）が面の上に戻した点を受け継いで、次の写真の視点を解く。だから種の視点の誤差は、
  鎖でつながった全部の写真に同じように乗る。写真どうしの食い違い（facade fuse の σ）では、全部に共通の誤差は見えない。
  開発用の建物（名城の条件）では、窓が横に約 −0.1 m・縦に −0.2〜−0.3 m そろってずれ、付けた ± が「言い過ぎ」になった。

やり方
  1. 種（目印で登録した写真）の目印の対応（台帳の source.picks のうち解くのに使った点）と、棟 JSON の目印の 3D から、
     視点（回転 3・位置 3・焦点の対数 1 の 7 個）を動かした時の再投影のヤコビアン J を数値で出す。
  2. 指し方のずれ σ_px ＝ √(残差の二乗和 ÷ (2N − 7))（目印の残差から。模型のずれも入る）。視点の共分散 Σ ＝ σ_px² (JᵀJ)⁻¹。
  3. 面の上の点 (s, z) を種の視点で写真に写し、視点を少し動かして面に戻した時の (s, z) の動き（ヤコビアン）で Σ を写す。
     σ_s・σ_z ＝ その対角の平方根。窓の左右の縁は σ_s、上下の縁は σ_z を使い、写真どうしの食い違い・縮尺の幅と二乗和で足す。
  4. 鎖の写真は、via をたどった元の種の物を使う。棟の種が複数なら、点ごとに大きい方（控えめ）。
  目印でない種（正面化・SfM など）は、この方法では出せないので None（「見積もっていない」と書く）。
"""

from __future__ import annotations

import numpy as np

from . import registry as R_


def _landmark_seeds(reg: dict, b: dict) -> list[dict]:
    return [e for e in R_.entries_for(reg, b["id"])
            if not e.get("via") and (e.get("source") or {}).get("kind") == "landmarks" and (e.get("camera") or {}).get("R_cv")]


FOCAL_LOG_SIGMA = 0.075   # landmarks.solve の焦点探索範囲（EXIF の 0.85〜1.15 倍 ＝ ±15% ≒ ±2σ）に対応する log(f) の事前 1σ


def _model_pose_cov(b: dict, keys: list[tuple[str, str]], P0: np.ndarray, th0: np.ndarray,
                    pinv_J: np.ndarray, proj) -> np.ndarray:
    """目印の 3D 座標が持つ模型の不確かさ（面の長さ・柱割り・上端の高さの 1σ）が
    種写真の PnP 解 θ に与える一次誤差伝播による共分散 Σ_model。
    面の長さ（PLATEAU の箱）などの系統誤差は画素残差のランダムノイズだけでは過小評価されるため。
    ※ catalog の id（f1-01 等）は摂動で端の柱型が出入りすると連番がずれるため、(face, name) で対応付ける。"""
    import copy

    from .landmarks import catalog
    from .lod3 import quality as Q

    cov_m = np.zeros((7, 7), float)
    r_base = proj(th0, P0).ravel()

    def add_perturbation(b2: dict) -> None:
        cat2 = {(m["face"], m["name"]): m for m in catalog(b2)}
        if not all(k in cat2 for k in keys):
            return
        P2 = np.array([cat2[k]["xyz"] for k in keys], float)
        dr = proj(th0, P2).ravel() - r_base
        if np.linalg.norm(dr) > 1e-6:
            dth = -pinv_J @ dr
            cov_m[:] += np.outer(dth, dth)

    for fi, f in enumerate(b.get("faces") or []):
        # 1) 面の長さ（PLATEAU の箱の誤差：面の端 L の目印が動く）
        sL = Q.sigma_of(f.get("length"))
        if sL and f.get("from") and f.get("to"):
            b2 = copy.deepcopy(b)
            f2 = b2["faces"][fi]
            A, B = np.array(f2["from"], float), np.array(f2["to"], float)
            u = (B - A) / (np.linalg.norm(B - A) or 1.0)
            f2["to"] = (B + u * sL).tolist()
            if isinstance(f2.get("length"), dict) and f2["length"].get("value") is not None:
                f2["length"]["value"] = float(f2["length"]["value"]) + sL
            add_perturbation(b2)
        # 2) 柱割り（margin_from・pitch・pier_width）
        bays = f.get("bays") or {}
        for bk in ("margin_from", "pitch", "pier_width"):
            sb = Q.sigma_of(bays.get(bk))
            if sb and isinstance(bays.get(bk), dict) and bays[bk].get("value") is not None:
                b2 = copy.deepcopy(b)
                b2["faces"][fi]["bays"][bk]["value"] = float(bays[bk]["value"]) + sb
                add_perturbation(b2)
        # 3) 面の上端の高さ（top_z）
        sz = Q.sigma_of(f.get("top_z"))
        if sz and isinstance(f.get("top_z"), dict) and f["top_z"].get("value") is not None:
            b2 = copy.deepcopy(b)
            b2["faces"][fi]["top_z"]["value"] = float(f["top_z"]["value"]) + sz
            add_perturbation(b2)
    return cov_m


def seed_pose_cov(e: dict, b: dict) -> dict | None:
    """種の視点の共分散。返り値 {"theta": 7, "cov": 7×7, "sigma_px", "n_points", "w", "h"} か None。"""
    import cv2

    from .landmarks import catalog
    cat = {m["id"]: m for m in catalog(b)}
    picks = [p for p in (e.get("source") or {}).get("picks") or [] if p.get("inlier", True) and p.get("id") in cat
             and p.get("u") is not None and p.get("v") is not None]
    if len(picks) < 4:
        return None
    ids = [p["id"] for p in picks]
    keys = [(cat[i]["face"], cat[i]["name"]) for i in ids]
    P = np.array([cat[i]["xyz"] for i in ids], float)
    uv = np.array([[p["u"], p["v"]] for p in picks], float)
    cam = e["camera"]
    w, h = cam.get("image_size") or e.get("image_size")
    R = np.array(cam["R_cv"], float)
    t = np.array(cam["t_cv"], float).reshape(3)
    th0 = np.r_[cv2.Rodrigues(R)[0].ravel(), t, np.log(float(cam["focal_px"]))]

    def proj(th, X):
        Rm = cv2.Rodrigues(th[:3])[0]
        Xc = X @ Rm.T + th[3:6]
        f = np.exp(th[6])
        return np.c_[f * Xc[:, 0] / Xc[:, 2] + w / 2, f * Xc[:, 1] / Xc[:, 2] + h / 2]

    r0 = (proj(th0, P) - uv).ravel()
    eps = np.r_[[1e-4] * 3, [1e-3] * 3, 1e-4]
    J = np.zeros((r0.size, 7))
    for k in range(7):
        d = np.zeros(7)
        d[k] = eps[k]
        J[:, k] = ((proj(th0 + d, P) - uv).ravel() - r0) / eps[k]
    # 4〜5 点（四隅のみ等）は残差の自由度が小さいため、標準の指し方誤差（画像幅の 0.35% ≒ 15 px）を
    # 事前分散として混ぜて過小評価を防ぐ。点数が多い（6 点以上）時は実残差のまま。
    n_free = 6 if len(picks) < 6 else 7
    dof = max(1, r0.size - n_free)
    if len(picks) < 6:
        prior_px = 0.0035 * float(max(w, h))
        sigma_px = float(np.sqrt(((r0 ** 2).sum() + 6.0 * prior_px ** 2) / (dof + 6.0)))
    else:
        sigma_px = float(np.sqrt((r0 ** 2).sum() / dof))
    # 焦点距離の EXIF 探索範囲（±15%）を事前情報として組み込んだ MAP ヘシアンで共分散を出す
    prior = np.zeros((7, 7), float)
    prior[6, 6] = 1.0 / (FOCAL_LOG_SIGMA ** 2)
    sig2 = max(sigma_px ** 2, 1e-6)
    H_inv = np.linalg.pinv((J.T @ J) / sig2 + prior)
    cov_px = H_inv
    pinv_map = H_inv @ J.T / sig2
    cov_model = _model_pose_cov(b, keys, P, th0, pinv_map, proj)
    cov = cov_px + cov_model
    return {"theta": th0, "cov": cov, "cov_px": cov_px, "cov_model": cov_model,
            "sigma_px": sigma_px, "n_points": len(picks), "w": int(w), "h": int(h), "photo": e["photo"]}


def face_point_sigma(pc: dict, f: dict, s: float, z: float) -> tuple[float, float]:
    """種の視点の共分散 pc を、面 f の点 (s, z) の位置の σ（σ_s, σ_z、m）に写す。"""
    import cv2
    p0, u, nv, _ = R_.face_frame(f)
    w, h = pc["w"], pc["h"]
    th0 = pc["theta"]

    def proj1(th, X):
        Rm = cv2.Rodrigues(th[:3])[0]
        Xc = Rm @ X + th[3:6]
        f_ = np.exp(th[6])
        return np.array([f_ * Xc[0] / Xc[2] + w / 2, f_ * Xc[1] / Xc[2] + h / 2])

    def back(th, q):
        Rm = cv2.Rodrigues(th[:3])[0]
        C = -Rm.T @ th[3:6]
        f_ = np.exp(th[6])
        d = Rm.T @ np.array([(q[0] - w / 2) / f_, (q[1] - h / 2) / f_, 1.0])
        n3 = np.array([nv[0], nv[1], 0.0])
        P0 = np.array([p0[0], p0[1], 0.0])
        den = d @ n3
        if abs(den) < 1e-9:
            return None
        X = C + ((P0 - C) @ n3) / den * d
        return np.array([(X[:2] - p0) @ u, X[2]])

    X = np.array([p0[0] + u[0] * s, p0[1] + u[1] * s, z])
    q = proj1(th0, X)
    b0 = back(th0, q)
    if b0 is None:
        return float("nan"), float("nan")
    eps = np.r_[[1e-4] * 3, [1e-3] * 3, 1e-4]
    Jm = np.zeros((2, 7))
    for k in range(7):
        d = np.zeros(7)
        d[k] = eps[k]
        bk = back(th0 + d, q)
        if bk is None:
            return float("nan"), float("nan")
        Jm[:, k] = (bk - b0) / eps[k]
    S = Jm @ pc["cov"] @ Jm.T
    return float(np.sqrt(max(S[0, 0], 0.0))), float(np.sqrt(max(S[1, 1], 0.0)))


class FaceRegSigma:
    """面 1 つの登録の σ。棟の目印の種または SfM 壁平面合わせから点 (s, z) の σ を出して大きい方を返す。"""

    def __init__(self, reg: dict, b: dict, f: dict):
        self.f = f
        self.seeds = []
        self.sfm_sigmas = []
        self.note = None
        entries = R_.entries_for(reg, b["id"])
        others = [e for e in entries if not e.get("via")
                  and (e.get("source") or {}).get("kind") not in ("landmarks", "sfm_lite")]
        lm = _landmark_seeds(reg, b)
        for e in lm:
            if f["id"] not in {x["face"] for x in R_.expand_entries([e], b)}:
                continue                    # この面を写していない種の視点からは、この面の点の幅を出さない
            pc = seed_pose_cov(e, b)
            if pc is not None:
                self.seeds.append(pc)
        seen_sfm = set()
        for e in entries:
            src = e.get("source") or {}
            if src.get("kind") == "sfm_lite":
                asig = src.get("align_sigma") or {}
                if asig.get("face") == f["id"] and "cov4" in asig:
                    key = (asig.get("mode"), asig.get("rms_m"), tuple(asig.get("theta0", [])))
                    if key not in seen_sfm:
                        seen_sfm.add(key)
                        self.sfm_sigmas.append(asig)
        if not self.seeds and not self.sfm_sigmas:
            self.note = ("目印で登録した種が無いので、登録の σ は見積もっていない" if not lm
                         else "目印で登録した種がこの面を写していないので、登録の σ は見積もっていない")
        elif others:
            self.note = f"目印でない種 {len(others)} 枚の登録の σ は見積もっていない"

    @property
    def available(self) -> bool:
        return bool(self.seeds or self.sfm_sigmas)

    def at(self, s: float, z: float) -> tuple[float, float] | None:
        if not self.available:
            return None
        vals = [face_point_sigma(pc, self.f, s, z) for pc in self.seeds]
        if self.sfm_sigmas:
            from .sfm_lite import sfm_point_sigma
            for asig in self.sfm_sigmas:
                v = sfm_point_sigma(asig, s, z)
                if v is not None:
                    vals.append(v)
        vals = [v for v in vals if np.isfinite(v[0]) and np.isfinite(v[1])]
        if not vals:
            return None
        return max(v[0] for v in vals), max(v[1] for v in vals)

    def window(self, w: dict) -> tuple[float, float] | None:
        """窓の縁ごとの σ のうち大きい方（左右の縁は σ_s、上下の縁は σ_z）。窓の 4 つの角で出して大きい方。"""
        pts = [(w["s0"], w["z0"]), (w["s0"], w["z1"]), (w["s1"], w["z0"]), (w["s1"], w["z1"])]
        vs = [self.at(s, z) for s, z in pts]
        vs = [v for v in vs if v is not None]
        if not vs:
            return None
        return max(v[0] for v in vs), max(v[1] for v in vs)

    def describe(self) -> str:
        parts = []
        if self.seeds:
            parts.append("種 " + "・".join(f"{pc['photo']}（目印 {pc['n_points']} 点、指し方のずれ {pc['sigma_px']:.1f} px）" for pc in self.seeds))
        if self.sfm_sigmas:
            parts.append("SfM壁平面合わせ " + "・".join(
                f"（{'巻尺' if a.get('mode') == 'tape' else '四隅'} {a.get('n_picks')} 点、残差 {a.get('rms_m', 0)*100:.1f} cm）"
                for a in self.sfm_sigmas))
        return "／".join(parts) if parts else (self.note or "登録の σ なし")

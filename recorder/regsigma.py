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


def seed_pose_cov(e: dict, b: dict) -> dict | None:
    """種の視点の共分散。返り値 {"theta": 7, "cov": 7×7, "sigma_px", "n_points", "w", "h"} か None。"""
    import cv2

    from .landmarks import catalog
    cat = {m["id"]: m for m in catalog(b)}
    picks = [p for p in (e.get("source") or {}).get("picks") or [] if p.get("inlier", True) and p.get("id") in cat
             and p.get("u") is not None and p.get("v") is not None]
    if len(picks) < 5:
        return None
    P = np.array([cat[p["id"]]["xyz"] for p in picks], float)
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
    dof = max(1, r0.size - 7)
    sigma_px = float(np.sqrt((r0 ** 2).sum() / dof))
    cov = sigma_px ** 2 * np.linalg.pinv(J.T @ J)
    return {"theta": th0, "cov": cov, "sigma_px": sigma_px, "n_points": len(picks), "w": int(w), "h": int(h), "photo": e["photo"]}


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
    """面 1 つの登録の σ。棟の目印の種のうち、どれでも点 (s, z) の σ を出して大きい方を返す。"""

    def __init__(self, reg: dict, b: dict, f: dict):
        self.f = f
        self.seeds = []
        self.note = None
        others = [e for e in R_.entries_for(reg, b["id"]) if not e.get("via") and (e.get("source") or {}).get("kind") != "landmarks"]
        lm = _landmark_seeds(reg, b)
        for e in lm:
            if f["id"] not in {x["face"] for x in R_.expand_entries([e], b)}:
                continue                    # この面を写していない種の視点からは、この面の点の幅を出さない
            pc = seed_pose_cov(e, b)
            if pc is not None:
                self.seeds.append(pc)
        if not self.seeds:
            self.note = ("目印で登録した種が無いので、登録の σ は見積もっていない" if not lm
                         else "目印で登録した種がこの面を写していないので、登録の σ は見積もっていない")
        elif others:
            self.note = f"目印でない種 {len(others)} 枚の登録の σ は見積もっていない"

    @property
    def available(self) -> bool:
        return bool(self.seeds)

    def at(self, s: float, z: float) -> tuple[float, float] | None:
        if not self.seeds:
            return None
        vals = [face_point_sigma(pc, self.f, s, z) for pc in self.seeds]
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
        if not self.seeds:
            return self.note or "登録の σ なし"
        return "種 " + "・".join(f"{pc['photo']}（目印 {pc['n_points']} 点、指し方のずれ {pc['sigma_px']:.1f} px）" for pc in self.seeds)

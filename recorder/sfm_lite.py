"""純 Python の増分 SfM（pycolmap 不要）＋壁平面＆四隅／巻尺合わせ。

目的
  等間隔の柱型が無い建物（窓や柱が不規則・ランダムな壁）でも、複数写真から建物全体の
  相対 3D 構造と全カメラ姿勢をまとめて復元（増分 SfM ＋ 疎バンドル調整）し、
  復元点群の壁平面と「面の四隅（または巻尺 1 か所＋足元）」だけで世界座標へ合わせる。
  これにより：
    1. 等間隔の柱割り（bays）に一切依存しない。
    2. 最初の 1 枚の PnP 誤差を鎖で引きずる弱点を減らせる（全カメラの相対姿勢は
       多視点バンドル調整で剛体的に決まり、最後に壁平面と四隅／巻尺で世界座標へ貼る）。
    3. 位置合わせの不確かさ（四隅の指し方誤差＋模型誤差／巻尺誤差）を壁面上の ± (σ_s, σ_z)
       へ一次誤差伝播できる（regsigma 連携）。
"""

from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path

import numpy as np

from . import registry as R_
from .chain import FeatureCache
from .landmarks import focal_px_from_exif, pick_to_px, catalog
from .photos import INDEX_PATH, load_index
from .schema import load_building

MATCH_RATIO = 0.78           # 広角度差のペアを繋ぎつつ繰り返し誤対応を抑制
MIN_PAIR_MATCHES = 18
MIN_E_INLIERS = 15
INIT_MIN_INLIERS = 25
INIT_MIN_PARALLAX_DEG = 8.0
INIT_MAX_PARALLAX_DEG = 70.0
TRI_MIN_PARALLAX_DEG = 1.5
TRI_MAX_REPROJ_PX = 4.0
PNP_MIN_CORR = 10
PNP_MIN_INLIERS = 8
PNP_MAX_RMS_PX = 6.0
BA_OUTLIER_PX = 3.5
MAX_FINAL_RMS_PX = 3.5
FOCAL_LOG_SIGMA = 0.075      # EXIF 焦点距離の事前 1σ（±7.5%）
MAX_UP_DIFF_DEG = 55.0       # 既登録カメラ群の上方向との許容差（裏返し・天地逆さま解を弾く）
MIN_CAM_HEIGHT = 0.3
MAX_CAM_HEIGHT = 12.0


def _match_strict(da: np.ndarray, db: np.ndarray, ratio: float = MATCH_RATIO) -> np.ndarray:
    """双方向 Lowe ratio test（建物の繰り返し模様による隣の窓への誤対応を抑制）。"""
    import cv2

    if len(da) < 2 or len(db) < 2:
        return np.zeros((0, 2), np.int32)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    ab = bf.knnMatch(da, db, k=2)
    fwd = {}
    for pair in ab:
        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
            fwd[pair[0].queryIdx] = pair[0].trainIdx
    if not fwd:
        return np.zeros((0, 2), np.int32)
    ba = bf.knnMatch(db, da, k=2)
    out = []
    for pair in ba:
        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
            qi, ti = pair[0].trainIdx, pair[0].queryIdx
            if fwd.get(qi) == ti:
                out.append((qi, ti))
    return np.asarray(out, np.int32) if out else np.zeros((0, 2), np.int32)


# --- 基本の投影・三角測量 ---------------------------------------------------------------------

def _rodrigues_batch(rvecs: np.ndarray) -> np.ndarray:
    """(M, 3) の回転ベクトル → (M, 3, 3) の回転行列（ベクトル化）。"""
    theta = np.linalg.norm(rvecs, axis=1, keepdims=True)
    small = theta[:, 0] < 1e-8
    safe_t = np.where(theta < 1e-8, 1.0, theta)
    k = rvecs / safe_t
    kx, ky, kz = k[:, 0], k[:, 1], k[:, 2]
    z = np.zeros_like(kx)
    K = np.stack([
        np.stack([z, -kz, ky], axis=-1),
        np.stack([kz, z, -kx], axis=-1),
        np.stack([-ky, kx, z], axis=-1),
    ], axis=-2)
    c = np.cos(theta)[..., None]
    s = np.sin(theta)[..., None]
    I = np.broadcast_to(np.eye(3), (len(rvecs), 3, 3)).copy()
    R = I + s * K + (1.0 - c) * (K @ K)
    if np.any(small):
        rx, ry, rz = rvecs[small, 0], rvecs[small, 1], rvecs[small, 2]
        zs = np.zeros_like(rx)
        Ks = np.stack([
            np.stack([zs, -rz, ry], axis=-1),
            np.stack([rz, zs, -rx], axis=-1),
            np.stack([-ry, rx, zs], axis=-1),
        ], axis=-2)
        R[small] = np.eye(3) + Ks
    return R


def _triangulate_pair(R1: np.ndarray, t1: np.ndarray, f1: float, cx1: float, cy1: float,
                      R2: np.ndarray, t2: np.ndarray, f2: float, cx2: float, cy2: float,
                      uv1: np.ndarray, uv2: np.ndarray,
                      min_parallax_deg: float = TRI_MIN_PARALLAX_DEG,
                      max_reproj_px: float = TRI_MAX_REPROJ_PX) -> tuple[np.ndarray, np.ndarray]:
    """2 枚のカメラから 2D 対応点群を三角測量し、有効な (X3d, ok_mask) を返す。"""
    import cv2

    n = len(uv1)
    if n == 0:
        return np.zeros((0, 3), float), np.zeros(0, dtype=bool)
    p1n = np.column_stack([(uv1[:, 0] - cx1) / f1, (uv1[:, 1] - cy1) / f1])
    p2n = np.column_stack([(uv2[:, 0] - cx2) / f2, (uv2[:, 1] - cy2) / f2])
    P1 = np.hstack([R1, t1.reshape(3, 1)])
    P2 = np.hstack([R2, t2.reshape(3, 1)])
    Xh = cv2.triangulatePoints(P1, P2, p1n.T, p2n.T)
    w = Xh[3]
    valid_w = np.abs(w) > 1e-10
    X = np.zeros((n, 3), float)
    X[valid_w] = (Xh[:3, valid_w] / w[valid_w]).T

    X1 = X @ R1.T + t1.reshape(1, 3)
    X2 = X @ R2.T + t2.reshape(1, 3)
    ok = valid_w & (X1[:, 2] > 1e-4) & (X2[:, 2] > 1e-4)

    C1 = -R1.T @ t1.reshape(3)
    C2 = -R2.T @ t2.reshape(3)
    v1 = X - C1.reshape(1, 3)
    v2 = X - C2.reshape(1, 3)
    n1 = np.linalg.norm(v1, axis=1)
    n2 = np.linalg.norm(v2, axis=1)
    cos_a = np.sum(v1 * v2, axis=1) / np.maximum(n1 * n2, 1e-12)
    ang = np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0)))
    ok &= (ang >= min_parallax_deg) & (ang <= 160.0)

    q1 = np.column_stack([f1 * X1[:, 0] / np.maximum(X1[:, 2], 1e-9) + cx1,
                          f1 * X1[:, 1] / np.maximum(X1[:, 2], 1e-9) + cy1])
    q2 = np.column_stack([f2 * X2[:, 0] / np.maximum(X2[:, 2], 1e-9) + cx2,
                          f2 * X2[:, 1] / np.maximum(X2[:, 2], 1e-9) + cy2])
    e1 = np.linalg.norm(q1 - uv1, axis=1)
    e2 = np.linalg.norm(q2 - uv2, axis=1)
    ok &= (e1 <= max_reproj_px) & (e2 <= max_reproj_px) & np.all(np.isfinite(X), axis=1)
    return X, ok


# --- 疎バンドル調整（EXIF 事前制約付き焦点距離も同時最適化） -------------------------------

def _bundle_adjust(cams: dict[int, dict], tracks: dict[int, dict],
                   kps_by_img: dict[int, np.ndarray],
                   fixed_cam0: int, scale_cam1: int,
                   optimize_focal: bool = True,
                   max_nfev: int = 35) -> dict:
    """scipy.optimize.least_squares（trf + jac_sparsity + huber）で全カメラと 3D 点を最適化。
    fixed_cam0 の 6 自由度と、scale_cam1 の並進のうち絶対値最大の 1 成分を固定してゲージ不定を除く。
    optimize_focal=True のときはカメラごとの log(f / f_exif) を EXIF 事前制約（±7.5%）付きで同時最適化。"""
    import cv2
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix

    cam_ids = sorted(cams.keys())
    cam_pos = {cid: i for i, cid in enumerate(cam_ids)}
    n_cams = len(cam_ids)

    tr_ids = [tid for tid, tr in tracks.items() if len(tr["obs"]) >= 2]
    tr_pos = {tid: i for i, tid in enumerate(tr_ids)}
    n_pts = len(tr_ids)
    if n_cams < 2 or n_pts < 10:
        return {"ok": False, "n_obs": 0}

    obs_c, obs_p, obs_uv = [], [], []
    for tid in tr_ids:
        pi = tr_pos[tid]
        for cid, kpi in tracks[tid]["obs"].items():
            if cid not in cam_pos:
                continue
            obs_c.append(cam_pos[cid])
            obs_p.append(pi)
            obs_uv.append(kps_by_img[cid][kpi])
    obs_c = np.asarray(obs_c, np.int32)
    obs_p = np.asarray(obs_p, np.int32)
    obs_uv = np.asarray(obs_uv, np.float64)
    n_obs = len(obs_c)
    if n_obs < 20:
        return {"ok": False, "n_obs": n_obs}

    f_exif = np.array([cams[cid]["focal_exif"] for cid in cam_ids], float)
    cxs = np.array([cams[cid]["w"] / 2.0 for cid in cam_ids], float)
    cys = np.array([cams[cid]["h"] / 2.0 for cid in cam_ids], float)

    # 同じ画角比（focal_exif / max(w, h)）のカメラは同一レンズとして 1 つの焦点倍率 log_f_scale を共有する。
    # 建物の壁（平面シーン）でカメラごとに独立した焦点距離を解放すると、焦点と壁の傾きがトレードオフして台形歪みが出るため。
    lens_keys = [round(cams[cid]["focal_exif"] / max(cams[cid]["w"], cams[cid]["h"]), 3) for cid in cam_ids]
    uniq_lens = sorted(set(lens_keys))
    lens_idx_of_cam = np.array([uniq_lens.index(k) for k in lens_keys], np.int32)
    n_lens = len(uniq_lens) if optimize_focal else 0

    # カメラパラメータ (n_cams, 6) = [rvec(3), tvec(3)]
    c0_params = np.zeros((n_cams, 6), float)
    for i, cid in enumerate(cam_ids):
        rv, _ = cv2.Rodrigues(cams[cid]["R"])
        c0_params[i, :3] = rv.ravel()
        c0_params[i, 3:6] = cams[cid]["t"].ravel()
    lf0 = np.zeros(n_lens, float)
    if optimize_focal:
        for li in range(n_lens):
            ratios = [cams[cam_ids[i]]["focal"] / cams[cam_ids[i]]["focal_exif"]
                      for i in range(n_cams) if lens_idx_of_cam[i] == li]
            lf0[li] = math.log(max(float(np.median(ratios)), 0.5))
    p0_params = np.array([tracks[tid]["xyz"] for tid in tr_ids], float)

    free_cam_mask = np.ones((n_cams, 6), dtype=bool)
    if fixed_cam0 in cam_pos:
        free_cam_mask[cam_pos[fixed_cam0], :6] = False
    if scale_cam1 in cam_pos:
        i1 = cam_pos[scale_cam1]
        kmax = int(np.argmax(np.abs(c0_params[i1, 3:6])))
        free_cam_mask[i1, 3 + kmax] = False

    cam_var_idx = np.full((n_cams, 6), -1, dtype=np.int32)
    n_cam_vars = 0
    for i in range(n_cams):
        for j in range(6):
            if free_cam_mask[i, j]:
                cam_var_idx[i, j] = n_cam_vars
                n_cam_vars += 1
    x0 = np.concatenate([c0_params[free_cam_mask], lf0, p0_params.ravel()])

    n_prior = n_lens
    n_res = 2 * n_obs + n_prior
    A = lil_matrix((n_res, len(x0)), dtype=np.int8)
    rows_u = 2 * np.arange(n_obs)
    rows_v = rows_u + 1
    for j in range(6):
        vidx = cam_var_idx[obs_c, j]
        m = vidx >= 0
        if np.any(m):
            A[rows_u[m], vidx[m]] = 1
            A[rows_v[m], vidx[m]] = 1
    if optimize_focal:
        obs_lens = lens_idx_of_cam[obs_c]
        A[rows_u, n_cam_vars + obs_lens] = 1
        A[rows_v, n_cam_vars + obs_lens] = 1
        for li in range(n_lens):
            A[2 * n_obs + li, n_cam_vars + li] = 1
    pt_off = n_cam_vars + n_lens
    for j in range(3):
        pidx = pt_off + 3 * obs_p + j
        A[rows_u, pidx] = 1
        A[rows_v, pidx] = 1

    f_exif_obs = f_exif[obs_c]
    cx_obs = cxs[obs_c]
    cy_obs = cys[obs_c]
    obs_lens_idx = lens_idx_of_cam[obs_c]
    prior_weight = 2.0 / FOCAL_LOG_SIGMA   # 1σ = 7.5% が再投影 2px 相当の重み

    def residuals(x: np.ndarray) -> np.ndarray:
        cp = c0_params.copy()
        cp[free_cam_mask] = x[:n_cam_vars]
        lf_vec = np.clip(x[n_cam_vars:pt_off], -0.25, 0.25) if optimize_focal else None
        pts = x[pt_off:].reshape(n_pts, 3)
        R_all = _rodrigues_batch(cp[:, :3])
        t_all = cp[:, 3:6]
        f_obs = f_exif_obs * np.exp(lf_vec[obs_lens_idx]) if optimize_focal else f_exif_obs
        Xc = np.einsum("nij,nj->ni", R_all[obs_c], pts[obs_p]) + t_all[obs_c]
        z = np.where(Xc[:, 2] > 1e-4, Xc[:, 2], 1e-4)
        u = f_obs * Xc[:, 0] / z + cx_obs
        v = f_obs * Xc[:, 1] / z + cy_obs
        res = np.empty(n_res, float)
        res[0:2 * n_obs:2] = u - obs_uv[:, 0]
        res[1:2 * n_obs:2] = v - obs_uv[:, 1]
        if optimize_focal:
            res[2 * n_obs:] = lf_vec * prior_weight
        return res

    sol = least_squares(residuals, x0, jac_sparsity=A, method="trf",
                        x_scale="jac", loss="soft_l1", f_scale=3.0,
                        ftol=1e-6, xtol=1e-6, max_nfev=max_nfev)
    cp = c0_params.copy()
    cp[free_cam_mask] = sol.x[:n_cam_vars]
    lf_vec = np.clip(sol.x[n_cam_vars:pt_off], -0.25, 0.25) if optimize_focal else None
    pts = sol.x[pt_off:].reshape(n_pts, 3)
    for i, cid in enumerate(cam_ids):
        Rm, _ = cv2.Rodrigues(cp[i, :3])
        cams[cid]["R"] = Rm
        cams[cid]["t"] = cp[i, 3:6].copy()
        if optimize_focal:
            cams[cid]["focal"] = float(f_exif[i] * math.exp(float(lf_vec[lens_idx_of_cam[i]])))
    for i, tid in enumerate(tr_ids):
        tracks[tid]["xyz"] = pts[i].copy()
    r = sol.fun[:2 * n_obs].reshape(-1, 2)
    rms = float(np.sqrt(np.mean(np.sum(r * r, axis=1))))
    return {"ok": True, "rms_px": rms, "n_obs": n_obs, "nfev": int(sol.nfev)}


def _filter_tracks(cams: dict[int, dict], tracks: dict[int, dict],
                   kps_by_img: dict[int, np.ndarray], kp_to_track: dict[tuple[int, int], int],
                   max_px: float = BA_OUTLIER_PX) -> int:
    """再投影誤差が max_px 超またはカメラ背後の観測を除去し、観測 < 2 のトラックを消す。"""
    dropped = 0
    for tid in list(tracks.keys()):
        X = tracks[tid]["xyz"]
        if not np.all(np.isfinite(X)):
            for cid, kpi in tracks[tid]["obs"].items():
                kp_to_track.pop((cid, kpi), None)
            del tracks[tid]
            dropped += 1
            continue
        bad_cids = []
        for cid, kpi in tracks[tid]["obs"].items():
            c = cams[cid]
            Xc = c["R"] @ X + c["t"]
            if Xc[2] <= 1e-4:
                bad_cids.append((cid, kpi))
                continue
            u = c["focal"] * Xc[0] / Xc[2] + c["w"] / 2.0
            v = c["focal"] * Xc[1] / Xc[2] + c["h"] / 2.0
            uv = kps_by_img[cid][kpi]
            if math.hypot(u - uv[0], v - uv[1]) > max_px:
                bad_cids.append((cid, kpi))
        for cid, kpi in bad_cids:
            tracks[tid]["obs"].pop(cid, None)
            kp_to_track.pop((cid, kpi), None)
            dropped += 1
        if len(tracks[tid]["obs"]) < 2:
            for cid, kpi in tracks[tid]["obs"].items():
                kp_to_track.pop((cid, kpi), None)
            del tracks[tid]
    return dropped


def _solve_pnp_robust(X3: np.ndarray, uv: np.ndarray, fc: float, wc: int, hc: int,
                      up_ref: np.ndarray | None = None) -> tuple[bool, np.ndarray | None, np.ndarray | None, np.ndarray]:
    """共面点群（建物の壁！）でも偽解に落ちにくい PnP：
    AP3P RANSAC（3 点最小サンプルで共面でも全実解を評価）＋ SQPNP ＋ LM リファイン。
    さらに既登録カメラ群の上方向 up_ref と MAX_UP_DIFF_DEG 超ズレる裏返し解を弾く。"""
    import cv2

    Kc = np.array([[fc, 0.0, wc / 2.0], [0.0, fc, hc / 2.0], [0.0, 0.0, 1.0]], float)
    X_in = np.ascontiguousarray(X3, np.float64).reshape(-1, 1, 3)
    uv_in = np.ascontiguousarray(uv, np.float64).reshape(-1, 1, 2)

    best = None
    for flag in (cv2.SOLVEPNP_AP3P, cv2.SOLVEPNP_EPNP):
        try:
            ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                X_in, uv_in, Kc, None,
                iterationsCount=1200, reprojectionError=PNP_MAX_RMS_PX,
                confidence=0.9995, flags=flag,
            )
        except cv2.error:
            continue
        if not ok or inliers is None or len(inliers) < PNP_MIN_INLIERS:
            continue
        inl = inliers.ravel()
        # SQPNP は共面点でも大域最適解を返す
        try:
            ok2, rv2, tv2 = cv2.solvePnP(
                X_in[inl], uv_in[inl], Kc, None, flags=cv2.SOLVEPNP_SQPNP
            )
            if ok2:
                rvec, tvec = rv2, tv2
        except cv2.error:
            pass
        try:
            rvec, tvec = cv2.solvePnPRefineLM(X_in[inl], uv_in[inl], Kc, None, rvec, tvec)
        except cv2.error:
            pass
        Rm, _ = cv2.Rodrigues(rvec)
        tv = tvec.ravel()
        # 上方向チェック（裏返し・天地逆さま解を弾く）
        if up_ref is not None:
            up_c = -Rm[1]
            cos_u = float(np.clip(up_c @ up_ref, -1.0, 1.0))
            if math.degrees(math.acos(cos_u)) > MAX_UP_DIFF_DEG:
                continue
        Xc = X3 @ Rm.T + tv.reshape(1, 3)
        proj_u = fc * Xc[:, 0] / np.maximum(Xc[:, 2], 1e-6) + wc / 2.0
        proj_v = fc * Xc[:, 1] / np.maximum(Xc[:, 2], 1e-6) + hc / 2.0
        errs = np.hypot(proj_u - uv[:, 0], proj_v - uv[:, 1])
        inl2 = np.nonzero((Xc[:, 2] > 1e-4) & (errs <= PNP_MAX_RMS_PX))[0]
        if len(inl2) < PNP_MIN_INLIERS:
            continue
        rms = float(np.sqrt(np.mean(errs[inl2] ** 2)))
        if rms > PNP_MAX_RMS_PX:
            continue
        # 画面内の点の広がり（1 か所に固まった誤マッチを弾く）
        bu = (uv[inl2, 0].max() - uv[inl2, 0].min()) / wc
        bv = (uv[inl2, 1].max() - uv[inl2, 1].min()) / hc
        if bu * bv < 0.02:
            continue
        score = len(inl2) / max(rms, 0.5)
        if best is None or score > best[0]:
            best = (score, Rm, tv, inl2)
    if best is None:
        return False, None, None, np.zeros(0, np.int32)
    return True, best[1], best[2], best[3]


# --- 増分 SfM 本体 ---------------------------------------------------------------------------

def reconstruct_sfm(items: list[dict], cache: FeatureCache, log=lambda *a: None) -> dict:
    """items = [{"key", "path", "w", "h", "focal"}] から純 Python 増分 SfM＋疎 BA を実行する。"""
    import cv2

    n = len(items)
    if n < 2:
        return {"images": {}, "points3d": np.zeros((0, 3), float), "pair_stats": {}}

    kps_by_img: dict[int, np.ndarray] = {}
    des_by_img: dict[int, np.ndarray] = {}
    for i, it in enumerate(items):
        pts, des, size = cache.get(it["key"], Path(it["path"]))
        it["w"], it["h"] = int(size[0]), int(size[1])
        kps_by_img[i] = np.asarray(pts, float)
        des_by_img[i] = des

    # 2. ペア照合＋Essential 行列検証
    verified: dict[tuple[int, int], dict] = {}
    n_cand = 0
    for i in range(n):
        for j in range(i + 1, n):
            n_cand += 1
            m = _match_strict(des_by_img[i], des_by_img[j])
            if len(m) < MIN_PAIR_MATCHES:
                continue
            uv1 = kps_by_img[i][m[:, 0]]
            uv2 = kps_by_img[j][m[:, 1]]
            f1, w1, h1 = items[i]["focal"], items[i]["w"], items[i]["h"]
            f2, w2, h2 = items[j]["focal"], items[j]["w"], items[j]["h"]
            p1n = np.column_stack([(uv1[:, 0] - w1 / 2.0) / f1, (uv1[:, 1] - h1 / 2.0) / f1])
            p2n = np.column_stack([(uv2[:, 0] - w2 / 2.0) / f2, (uv2[:, 1] - h2 / 2.0) / f2])
            thr = 3.0 / min(f1, f2)
            E, mask = cv2.findEssentialMat(p1n, p2n, focal=1.0, pp=(0.0, 0.0),
                                           method=cv2.RANSAC, prob=0.999, threshold=thr)
            if E is None or mask is None or E.shape != (3, 3):
                continue
            inl = mask.ravel().astype(bool)
            if int(inl.sum()) < MIN_E_INLIERS:
                continue
            verified[(i, j)] = {"matches": m[inl], "E": E, "n_inliers": int(inl.sum())}

    if not verified:
        return {"images": {}, "points3d": np.zeros((0, 3), float),
                "pair_stats": {"n_candidates": n_cand, "n_verified": 0}}

    # 3. 初期ペア選択（広視差 18°〜55° を強く優先：狭いベースラインだと遠景との結合で歪む）
    best_wide = None
    best_any = None
    for (i, j), pv in verified.items():
        if pv["n_inliers"] < INIT_MIN_INLIERS:
            continue
        m = pv["matches"]
        uv1, uv2 = kps_by_img[i][m[:, 0]], kps_by_img[j][m[:, 1]]
        f1, w1, h1 = items[i]["focal"], items[i]["w"], items[i]["h"]
        f2, w2, h2 = items[j]["focal"], items[j]["w"], items[j]["h"]
        p1n = np.column_stack([(uv1[:, 0] - w1 / 2.0) / f1, (uv1[:, 1] - h1 / 2.0) / f1])
        p2n = np.column_stack([(uv2[:, 0] - w2 / 2.0) / f2, (uv2[:, 1] - h2 / 2.0) / f2])
        _, Rm, tv, _ = cv2.recoverPose(pv["E"], p1n, p2n, focal=1.0, pp=(0.0, 0.0))
        R1, t1 = np.eye(3), np.zeros(3)
        R2, t2 = Rm, tv.ravel()
        if math.degrees(math.acos(float(np.clip(-R1[1] @ (-R2[1]), -1.0, 1.0)))) > MAX_UP_DIFF_DEG:
            continue
        X, ok = _triangulate_pair(R1, t1, f1, w1 / 2.0, h1 / 2.0,
                                  R2, t2, f2, w2 / 2.0, h2 / 2.0,
                                  uv1, uv2, min_parallax_deg=TRI_MIN_PARALLAX_DEG, max_reproj_px=TRI_MAX_REPROJ_PX)
        n_ok = int(ok.sum())
        if n_ok < 25:
            continue
        C1, C2 = np.zeros(3), -R2.T @ t2
        v1 = X[ok] - C1
        v2 = X[ok] - C2
        cos_a = np.sum(v1 * v2, axis=1) / np.maximum(np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1), 1e-12)
        med_ang = float(np.median(np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0)))))
        if not (INIT_MIN_PARALLAX_DEG <= med_ang <= INIT_MAX_PARALLAX_DEG):
            continue
        sp1 = ((uv1[ok, 0].max() - uv1[ok, 0].min()) / w1) * ((uv1[ok, 1].max() - uv1[ok, 1].min()) / h1)
        sp2 = ((uv2[ok, 0].max() - uv2[ok, 0].min()) / w2) * ((uv2[ok, 1].max() - uv2[ok, 1].min()) / h2)
        score = n_ok * (min(med_ang, 40.0) ** 1.5) * math.sqrt(max(sp1 * sp2, 0.01))
        cand = (score, i, j, R2, t2, m, X, ok, med_ang)
        if 18.0 <= med_ang <= 55.0 and n_ok >= 35:
            if best_wide is None or score > best_wide[0]:
                best_wide = cand
        if best_any is None or score > best_any[0]:
            best_any = cand
    best_init = best_wide or best_any

    if best_init is None:
        return {"images": {}, "points3d": np.zeros((0, 3), float),
                "pair_stats": {"n_candidates": n_cand, "n_verified": len(verified)}}

    _, i0, i1, R1_init, t1_init, m_init, X_init, ok_init, med_ang = best_init
    log(f"  SfM 初期ペア: {items[i0]['key']} - {items[i1]['key']} (点 {int(ok_init.sum())}, 視差 {med_ang:.1f}°)")

    cams: dict[int, dict] = {
        i0: {"R": np.eye(3), "t": np.zeros(3), "focal": items[i0]["focal"], "focal_exif": items[i0]["focal"],
             "w": items[i0]["w"], "h": items[i0]["h"]},
        i1: {"R": R1_init.copy(), "t": t1_init.copy(), "focal": items[i1]["focal"], "focal_exif": items[i1]["focal"],
             "w": items[i1]["w"], "h": items[i1]["h"]},
    }
    tracks: dict[int, dict] = {}
    kp_to_track: dict[tuple[int, int], int] = {}
    next_tid = 0

    for k in np.nonzero(ok_init)[0]:
        kp0, kp1 = int(m_init[k, 0]), int(m_init[k, 1])
        tracks[next_tid] = {"xyz": X_init[k].copy(), "obs": {i0: kp0, i1: kp1}}
        kp_to_track[(i0, kp0)] = next_tid
        kp_to_track[(i1, kp1)] = next_tid
        next_tid += 1

    # 初期 2 枚では焦点固定で安定化
    _bundle_adjust(cams, tracks, kps_by_img, i0, i1, optimize_focal=False, max_nfev=25)
    _filter_tracks(cams, tracks, kps_by_img, kp_to_track)

    def _pair_matches(a: int, b: int) -> np.ndarray | None:
        if (a, b) in verified:
            return verified[(a, b)]["matches"]
        if (b, a) in verified:
            return verified[(b, a)]["matches"][:, ::-1]
        return None

    def _mean_up() -> np.ndarray:
        u = np.mean([-c["R"][1] for c in cams.values()], axis=0)
        un = float(np.linalg.norm(u))
        return u / un if un > 1e-8 else np.array([0.0, -1.0, 0.0])

    # 4. 増分登録（最大 3 周で取りこぼし回収）
    added_since_ba = 0
    for _pass in range(3):
        failed_in_pass: set[int] = set()
        added_this_pass = 0
        while True:
            best_next = None
            for cid in range(n):
                if cid in cams or cid in failed_in_pass:
                    continue
                corr_map: dict[int, list[int]] = {}
                for rcid in cams:
                    mm = _pair_matches(cid, rcid)
                    if mm is None:
                        continue
                    for kp_c, kp_r in mm:
                        tid = kp_to_track.get((rcid, int(kp_r)))
                        if tid is not None and tid in tracks:
                            corr_map.setdefault(int(kp_c), []).append(tid)
                kps_c, tids_c = [], []
                seen_tids = set()
                for kp_c, tids in corr_map.items():
                    tid = max(set(tids), key=tids.count)
                    if tid in seen_tids:
                        continue
                    seen_tids.add(tid)
                    kps_c.append(kp_c)
                    tids_c.append(tid)
                if len(kps_c) >= PNP_MIN_CORR:
                    if best_next is None or len(kps_c) > best_next[0]:
                        best_next = (len(kps_c), cid, kps_c, tids_c)
            if best_next is None:
                break
            _, cid, kps_c, tids_c = best_next
            uv_c = kps_by_img[cid][kps_c]
            X3_c = np.array([tracks[t]["xyz"] for t in tids_c], float)
            # 既登録カメラの平均焦点倍率を初期焦点に反映
            f_scale_med = float(np.median([c["focal"] / c["focal_exif"] for c in cams.values()]))
            fc = items[cid]["focal"] * f_scale_med
            wc, hc = items[cid]["w"], items[cid]["h"]

            ok_pnp, Rm, tv, inl2 = _solve_pnp_robust(X3_c, uv_c, fc, wc, hc, up_ref=_mean_up())
            if not ok_pnp or Rm is None or tv is None:
                failed_in_pass.add(cid)
                continue

            cams[cid] = {"R": Rm, "t": tv, "focal": fc, "focal_exif": items[cid]["focal"], "w": wc, "h": hc}
            added_this_pass += 1
            for idx_k in inl2:
                tid = tids_c[idx_k]
                kp_c = kps_c[idx_k]
                if cid not in tracks[tid]["obs"] and (cid, kp_c) not in kp_to_track:
                    tracks[tid]["obs"][cid] = kp_c
                    kp_to_track[(cid, kp_c)] = tid

            for rcid in list(cams.keys()):
                if rcid == cid:
                    continue
                mm = _pair_matches(cid, rcid)
                if mm is None:
                    continue
                new_pairs = []
                for kp_c, kp_r in mm:
                    kp_c, kp_r = int(kp_c), int(kp_r)
                    tc = kp_to_track.get((cid, kp_c))
                    tr = kp_to_track.get((rcid, kp_r))
                    if tc is None and tr is None:
                        new_pairs.append((kp_c, kp_r))
                    elif tc is not None and tr is None and tc in tracks and rcid not in tracks[tc]["obs"]:
                        X = tracks[tc]["xyz"]
                        cr = cams[rcid]
                        Xr = cr["R"] @ X + cr["t"]
                        if Xr[2] > 1e-4:
                            u = cr["focal"] * Xr[0] / Xr[2] + cr["w"] / 2.0
                            v = cr["focal"] * Xr[1] / Xr[2] + cr["h"] / 2.0
                            uv = kps_by_img[rcid][kp_r]
                            if math.hypot(u - uv[0], v - uv[1]) <= TRI_MAX_REPROJ_PX:
                                tracks[tc]["obs"][rcid] = kp_r
                                kp_to_track[(rcid, kp_r)] = tc
                if new_pairs:
                    arr = np.asarray(new_pairs, np.int32)
                    c1, c2 = cams[cid], cams[rcid]
                    Xnew, ok_new = _triangulate_pair(
                        c1["R"], c1["t"], c1["focal"], c1["w"] / 2.0, c1["h"] / 2.0,
                        c2["R"], c2["t"], c2["focal"], c2["w"] / 2.0, c2["h"] / 2.0,
                        kps_by_img[cid][arr[:, 0]], kps_by_img[rcid][arr[:, 1]],
                    )
                    for k in np.nonzero(ok_new)[0]:
                        kp_c, kp_r = int(arr[k, 0]), int(arr[k, 1])
                        if (cid, kp_c) in kp_to_track or (rcid, kp_r) in kp_to_track:
                            continue
                        tracks[next_tid] = {"xyz": Xnew[k].copy(), "obs": {cid: kp_c, rcid: kp_r}}
                        kp_to_track[(cid, kp_c)] = next_tid
                        kp_to_track[(rcid, kp_r)] = next_tid
                        next_tid += 1

            added_since_ba += 1
            if added_since_ba >= 2:
                _bundle_adjust(cams, tracks, kps_by_img, i0, i1,
                               optimize_focal=(len(cams) >= 4), max_nfev=25)
                _filter_tracks(cams, tracks, kps_by_img, kp_to_track)
                added_since_ba = 0
        if added_this_pass == 0:
            break

    # 4.5. 壁平面ブリッジ：距離や角度が大きく違う写真（全景など）がトラック不足で取り残された場合、
    #      SfM で復元済みの壁平面へ既登録カメラの特徴点を落として 2D-3D 対応を作り、PnP → 三角測量 → 全体 BA に編入する。
    if 2 <= len(cams) < n and len(tracks) >= 40:
        pts_cur = np.array([tr["xyz"] for tr in tracks.values()], float)
        cam_cs_cur = np.array([-c["R"].T @ c["t"] for c in cams.values()], float)
        pl = fit_wall_plane(pts_cur, cam_cs_cur)
        if pl is not None:
            n_pl, d_pl = pl["n"], pl["d"]
            # 既存点群の壁面上の包絡（極端な遠方交点を除外）
            lo_p, hi_p = np.percentile(pts_cur, [2, 98], axis=0)
            pad_p = 0.5 * np.linalg.norm(hi_p - lo_p)
            lo_b, hi_b = lo_p - pad_p, hi_p + pad_p

            for _bpass in range(2):
                bridged_now = 0
                f_scale_med = float(np.median([c["focal"] / c["focal_exif"] for c in cams.values()]))
                for cid in range(n):
                    if cid in cams:
                        continue
                    uv_list, X_list, pair_src = [], [], []
                    for rcid, rcam in list(cams.items()):
                        mm = _pair_matches(cid, rcid)
                        if mm is None or len(mm) < 12:
                            mm = _match_strict(des_by_img[cid], des_by_img[rcid], ratio=0.80)
                            if len(mm) < 12:
                                continue
                        uv_r = kps_by_img[rcid][mm[:, 1]]
                        Rr, tr_v = rcam["R"], rcam["t"]
                        Cr = -Rr.T @ tr_v
                        rays_c = np.column_stack([
                            (uv_r[:, 0] - rcam["w"] / 2.0) / rcam["focal"],
                            (uv_r[:, 1] - rcam["h"] / 2.0) / rcam["focal"],
                            np.ones(len(uv_r)),
                        ])
                        rays_w = rays_c @ Rr
                        denom = rays_w @ n_pl
                        ok_r = np.abs(denom) > 1e-6
                        lam = np.where(ok_r, -(float(n_pl @ Cr) + d_pl) / np.where(ok_r, denom, 1.0), -1.0)
                        Xr = Cr.reshape(1, 3) + lam[:, None] * rays_w
                        ok_r &= (lam > 0) & np.all((Xr >= lo_b) & (Xr <= hi_b), axis=1)
                        for idx_m in np.nonzero(ok_r)[0]:
                            uv_list.append(kps_by_img[cid][mm[idx_m, 0]])
                            X_list.append(Xr[idx_m])
                            pair_src.append((rcid, int(mm[idx_m, 0]), int(mm[idx_m, 1])))
                    if len(uv_list) < PNP_MIN_CORR:
                        continue
                    fc = items[cid]["focal"] * f_scale_med
                    wc, hc = items[cid]["w"], items[cid]["h"]
                    ok_pnp, Rm, tv, inl2 = _solve_pnp_robust(
                        np.asarray(X_list, float), np.asarray(uv_list, float), fc, wc, hc, up_ref=_mean_up()
                    )
                    if not ok_pnp or Rm is None or tv is None or len(inl2) < max(PNP_MIN_INLIERS, 14):
                        continue
                    # カメラが壁の表側（既登録カメラと同じ側）にあることを確認
                    C_new = -Rm.T @ tv
                    if float(n_pl @ C_new + d_pl) <= 0:
                        continue
                    cams[cid] = {"R": Rm, "t": tv, "focal": fc, "focal_exif": items[cid]["focal"], "w": wc, "h": hc}
                    bridged_now += 1
                    # 新カメラと既登録カメラのインライア組を三角測量して正式な 3D トラックに追加
                    by_rcid: dict[int, list[tuple[int, int]]] = {}
                    for k_i in inl2:
                        rcid, kp_c, kp_r = pair_src[int(k_i)]
                        tc = kp_to_track.get((cid, kp_c))
                        tr_id = kp_to_track.get((rcid, kp_r))
                        if tr_id is not None and tr_id in tracks and cid not in tracks[tr_id]["obs"] and tc is None:
                            tracks[tr_id]["obs"][cid] = kp_c
                            kp_to_track[(cid, kp_c)] = tr_id
                        elif tc is None and tr_id is None:
                            by_rcid.setdefault(rcid, []).append((kp_c, kp_r))
                    for rcid, pairs_k in by_rcid.items():
                        arr = np.asarray(pairs_k, np.int32)
                        c1, c2 = cams[cid], cams[rcid]
                        Xnew, ok_new = _triangulate_pair(
                            c1["R"], c1["t"], c1["focal"], c1["w"] / 2.0, c1["h"] / 2.0,
                            c2["R"], c2["t"], c2["focal"], c2["w"] / 2.0, c2["h"] / 2.0,
                            kps_by_img[cid][arr[:, 0]], kps_by_img[rcid][arr[:, 1]],
                        )
                        for k in np.nonzero(ok_new)[0]:
                            kp_c, kp_r = int(arr[k, 0]), int(arr[k, 1])
                            if (cid, kp_c) in kp_to_track or (rcid, kp_r) in kp_to_track:
                                continue
                            tracks[next_tid] = {"xyz": Xnew[k].copy(), "obs": {cid: kp_c, rcid: kp_r}}
                            kp_to_track[(cid, kp_c)] = next_tid
                            kp_to_track[(rcid, kp_r)] = next_tid
                            next_tid += 1
                    log(f"  壁平面ブリッジで追加: {items[cid]['key']} (対応 {len(inl2)} 点)")
                if bridged_now == 0:
                    break
                _bundle_adjust(cams, tracks, kps_by_img, i0, i1, optimize_focal=(len(cams) >= 4), max_nfev=30)
                _filter_tracks(cams, tracks, kps_by_img, kp_to_track)

    # 5. 最終 BA（焦点距離も EXIF 事前制約付きで最適化）と外れ値除去
    for _ in range(2):
        _bundle_adjust(cams, tracks, kps_by_img, i0, i1, optimize_focal=(len(cams) >= 3), max_nfev=40)
        dropped = _filter_tracks(cams, tracks, kps_by_img, kp_to_track)
        if dropped == 0:
            break
    ba_final = _bundle_adjust(cams, tracks, kps_by_img, i0, i1, optimize_focal=(len(cams) >= 3), max_nfev=40)

    images_out = {}
    for cid, c in cams.items():
        errs = []
        for tid, tr in tracks.items():
            kpi = tr["obs"].get(cid)
            if kpi is None:
                continue
            Xc = c["R"] @ tr["xyz"] + c["t"]
            if Xc[2] <= 1e-4:
                continue
            u = c["focal"] * Xc[0] / Xc[2] + c["w"] / 2.0
            v = c["focal"] * Xc[1] / Xc[2] + c["h"] / 2.0
            uv = kps_by_img[cid][kpi]
            errs.append(math.hypot(u - uv[0], v - uv[1]))
        images_out[items[cid]["key"]] = {
            "R": c["R"], "t": c["t"], "focal_px": float(c["focal"]),
            "w": int(c["w"]), "h": int(c["h"]),
            "n_points3d": len(errs),
            "reproj_rms_px": float(np.sqrt(np.mean(np.square(errs)))) if errs else float("inf"),
        }
    pts3d = np.array([tr["xyz"] for tr in tracks.values()], float) if tracks else np.zeros((0, 3), float)
    return {
        "images": images_out,
        "points3d": pts3d,
        "pair_stats": {"n_candidates": n_cand, "n_verified": len(verified)},
        "init_pair": [items[i0]["key"], items[i1]["key"]],
        "ba_rms_px": ba_final.get("rms_px"),
    }


# --- 壁平面 RANSAC ＋ 四隅／巻尺合わせ ------------------------------------------------------

def fit_wall_plane(points3d: np.ndarray, cam_centers: np.ndarray,
                   n_iter: int = 400, seed: int = 0) -> dict | None:
    """SfM 点群から主たる壁平面 n·X + d = 0（|n|=1, カメラ側が正）を RANSAC＋SVD で求める。"""
    pts = np.asarray(points3d, float)
    C = np.asarray(cam_centers, float)
    if len(pts) < 30:
        return None
    lo, hi = np.percentile(pts, [5, 95], axis=0)
    span = float(np.linalg.norm(hi - lo))
    if span < 1e-6:
        return None
    thr = 0.015 * span
    rng = np.random.default_rng(seed)
    n_pts = len(pts)
    best_inl = None
    best_cnt = 0
    for _ in range(n_iter):
        idx = rng.choice(n_pts, 3, replace=False)
        p0, p1, p2 = pts[idx]
        nv = np.cross(p1 - p0, p2 - p0)
        nn = float(np.linalg.norm(nv))
        if nn < 1e-8:
            continue
        nv /= nn
        d = -float(nv @ p0)
        dist = np.abs(pts @ nv + d)
        inl = dist <= thr
        cnt = int(inl.sum())
        if cnt > best_cnt:
            best_cnt = cnt
            best_inl = inl
    if best_inl is None or best_cnt < 20:
        return None
    inl = best_inl
    for _ in range(2):
        P_in = pts[inl]
        mu = P_in.mean(0)
        _, _, Vt = np.linalg.svd(P_in - mu, full_matrices=False)
        nv = Vt[-1]
        nv /= np.linalg.norm(nv)
        d = -float(nv @ mu)
        dist = np.abs(pts @ nv + d)
        inl_new = dist <= thr
        if int(inl_new.sum()) >= 20:
            inl = inl_new
    if len(C) > 0 and float(np.median(C @ nv + d)) < 0:
        nv, d = -nv, -d
    return {
        "n": nv, "d": float(d),
        "n_inliers": int(inl.sum()),
        "inlier_frac": round(float(inl.sum()) / n_pts, 3),
        "rms_sfm": float(np.sqrt(np.mean((pts[inl] @ nv + d) ** 2))),
        "thr_sfm": float(thr),
    }


def _ray_plane_intersect(cam: dict, u: float, v: float, n: np.ndarray, d: float) -> np.ndarray | None:
    """SfM カメラ cam のピクセル (u, v) の光線と壁平面 n·X + d = 0 の交点（SfM 3D）。"""
    R = np.asarray(cam["R"], float)
    t = np.asarray(cam["t"], float).reshape(3)
    C = -R.T @ t
    ray_cam = np.array([(u - cam["w"] / 2.0) / cam["focal_px"],
                        (v - cam["h"] / 2.0) / cam["focal_px"], 1.0], float)
    ray_w = R.T @ ray_cam
    denom = float(n @ ray_w)
    if abs(denom) < 1e-8:
        return None
    lam = -(float(n @ C) + d) / denom
    if lam <= 0:
        return None
    return C + lam * ray_w


def _plane_basis(n: np.ndarray, up_hint: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """法線 n とおおよその上方向 up_hint から平面上の右手正規直交基底 (e1, e2)（e1×e2 = n）を作る。"""
    n = n / np.linalg.norm(n)
    e2 = up_hint - float(up_hint @ n) * n
    if np.linalg.norm(e2) < 1e-6:
        tmp = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        e2 = tmp - float(tmp @ n) * n
    e2 /= np.linalg.norm(e2)
    e1 = np.cross(e2, n)
    e1 /= np.linalg.norm(e1)
    return e1, e2


def _sim2d_no_reflect(src2: np.ndarray, dst2: np.ndarray, fixed_scale: float | None = None) -> tuple[float, np.ndarray, np.ndarray]:
    """2D 相似変換 dst2 ≈ s * R2 * src2 + t2（鏡像反転なし）。"""
    ms = src2.mean(0)
    md = dst2.mean(0)
    a = src2 - ms
    b = dst2 - md
    c_re = float(np.sum(a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1]))
    c_im = float(np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]))
    norm_c = math.hypot(c_re, c_im)
    if norm_c < 1e-12:
        R2 = np.eye(2)
        s = fixed_scale if fixed_scale is not None else 1.0
    else:
        cos_t = c_re / norm_c
        sin_t = c_im / norm_c
        R2 = np.array([[cos_t, -sin_t], [sin_t, cos_t]], float)
        if fixed_scale is not None:
            s = float(fixed_scale)
        else:
            denom = float(np.sum(a * a))
            s = norm_c / denom if denom > 1e-12 else 1.0
    t2 = md - s * (R2 @ ms)
    return float(s), R2, t2


def align_sfm_by_face_corners(sfm_model: dict, b: dict, face_id: str,
                              picks_docs: list[dict],
                              tape_scale: dict | None = None) -> dict:
    """SfM 復元結果を、1 枚以上の写真で指した目印（面の四隅 4 点など）と壁点群（または巻尺 1 か所）で
    世界座標へ相似変換する。

    ポイント（壁平面 RANSAC の傾き誤差を完全に除く）：
      壁点群に手前の木や窓の凹みが混ざると壁平面 RANSAC の法線が 2〜4° 傾き、遠景カメラが地面に沈む。
      そこで：
        1. 四隅 4 点が写る写真で、SfM BA 後の焦点距離を使って世界座標姿勢 (Rw, tw) を PnP で解き、
           回転 R_3d = Rw.T @ R_sfm を厳密に決める（壁平面の傾きに一切汚染されない）。
        2. スケール s は、巻尺 1 か所があれば巻尺距離比で、無ければ SfM 壁点群からそのカメラまでの
           壁法線距離比 D_w / D_s で決める。
        3. 複数枚に目印がある場合も含め、四隅の再投影誤差＋壁点群の壁距離（Huber）で 7 自由度
           （巻尺固定時は 6 自由度）を軽くリファインし、数値ヤコビアンで正直な align_sigma を出す。
    """
    import cv2
    from scipy.optimize import least_squares

    imgs = sfm_model.get("images") or {}
    pts3d = sfm_model.get("points3d")
    if len(imgs) < 2 or pts3d is None or len(pts3d) < 30:
        return {"ok": False, "code": "empty_sfm", "reason": "SfM の復元点が不足している"}

    f = next((x for x in b.get("faces", []) if x["id"] == face_id), None)
    if f is None:
        return {"ok": False, "code": "no_face", "reason": f"面 {face_id} が棟 JSON に無い"}
    fr = R_.face_rect_frame(b, f)
    p0_w, u_w, n_w, _ = R_.face_frame(fr)
    n3_w = np.array([n_w[0], n_w[1], 0.0], float)
    p0_3w = np.array([p0_w[0], p0_w[1], 0.0], float)

    cam_cs = np.array([-np.asarray(c["R"], float).T @ np.asarray(c["t"], float).reshape(3) for c in imgs.values()])
    plane = fit_wall_plane(pts3d, cam_cs)
    if plane is None:
        return {"ok": False, "code": "no_plane", "reason": "SfM 点群から壁の平面が取れない"}
    n_s, d_s = plane["n"], plane["d"]

    # 壁インライア点群（距離算出・正則化用）
    wall_mask = np.abs(pts3d @ n_s + d_s) <= plane["thr_sfm"]
    wall_pts = pts3d[wall_mask] if int(wall_mask.sum()) >= 20 else pts3d

    # 目印の収集
    cat = {m["id"]: m for m in catalog(b)}
    used_picks = []
    by_photo: dict[str, list[dict]] = {}
    for doc in picks_docs:
        pid = doc.get("photo")
        if pid not in imgs:
            continue
        cam = imgs[pid]
        w, h = cam["w"], cam["h"]
        for p in doc.get("picks", []):
            m = cat.get(p.get("id"))
            if m is None or m["face"] != face_id:
                continue
            u, v, _ = pick_to_px(p, w, h)
            item = {"photo": pid, "id": m["id"], "name": m["name"],
                    "u": float(u), "v": float(v), "s": float(m["s"]), "z": float(m["z"]),
                    "xyz": np.array(m["xyz"], float)}
            used_picks.append(item)
            by_photo.setdefault(pid, []).append(item)

    if len(used_picks) < 4:
        return {"ok": False, "code": "few_corners", "reason": f"SfM に含まれる写真の目印が {len(used_picks)} 点（4 点以上要る）"}

    # 1. 目印 4 点以上ある写真（最多の 1 枚）で世界座標 PnP → 初期回転 R0・位置 Cw0 を確定
    anchor_pid, anchor_picks = max(by_photo.items(), key=lambda kv: len(kv[1]))
    if len(anchor_picks) < 4:
        return {"ok": False, "code": "few_corners", "reason": f"1 枚に 4 点以上の目印が無い（最大 {len(anchor_picks)} 点）"}
    acam = imgs[anchor_pid]
    P3_a = np.array([p["xyz"] for p in anchor_picks], float)
    uv_a = np.array([[p["u"], p["v"]] for p in anchor_picks], float)
    Ka = R_.K_matrix(acam["focal_px"], acam["w"], acam["h"])
    ok_pnp, rvec_a, tvec_a = R_.pnp_solve(P3_a, uv_a, Ka)
    if not ok_pnp:
        return {"ok": False, "code": "pnp_failed", "reason": f"{anchor_pid} の四隅 PnP が解けない"}
    Rw_a, _ = cv2.Rodrigues(rvec_a)
    tw_a = tvec_a.reshape(3)
    Cw_a = -Rw_a.T @ tw_a

    Rs_a = np.asarray(acam["R"], float)
    ts_a = np.asarray(acam["t"], float).reshape(3)
    Cs_a = -Rs_a.T @ ts_a

    # 回転 R0 = Rw_a.T @ Rs_a（これで SfM の anchor カメラを回すと世界座標の Rw_a と完全一致する）
    R0 = Rw_a.T @ Rs_a
    if np.linalg.det(R0) < 0:
        return {"ok": False, "code": "reflection", "reason": "座標系が裏返った"}

    # 2. 初期スケール s0（巻尺があれば巻尺距離比、無ければカメラ〜壁面距離比）
    fixed_scale = None
    tape_info = None
    if tape_scale is not None and tape_scale.get("photo") in imgs:
        tcam = imgs[tape_scale["photo"]]
        P1_s = _ray_plane_intersect(tcam, tape_scale["uv1"][0], tape_scale["uv1"][1], n_s, d_s)
        P2_s = _ray_plane_intersect(tcam, tape_scale["uv2"][0], tape_scale["uv2"][1], n_s, d_s)
        if P1_s is not None and P2_s is not None:
            d_sfm = float(np.linalg.norm(P2_s - P1_s))
            if d_sfm > 1e-6:
                fixed_scale = float(tape_scale["dist_m"]) / d_sfm
                tape_info = {"dist_m": float(tape_scale["dist_m"]), "d_sfm": d_sfm,
                             "scale": fixed_scale, "sigma_m": float(tape_scale.get("sigma_m") or 0.02)}

    # 世界座標での anchor カメラから壁面までの距離 D_w
    D_w = float((Cw_a - p0_3w) @ n3_w)
    # SfM 壁点群の anchor カメラから壁法線方向（-n3_w 方向）への距離中央値 D_s
    wall_rel = (wall_pts - Cs_a.reshape(1, 3)) @ R0.T
    dists_s = -(wall_rel @ n3_w)
    pos_d = dists_s[dists_s > 1e-4]
    if len(pos_d) < 10 or D_w <= 0.5:
        return {"ok": False, "code": "bad_depth", "reason": "壁点群がカメラの前方に取れない"}
    D_s = float(np.median(pos_d))
    s0 = fixed_scale if fixed_scale is not None else (D_w / D_s)
    T0 = Cw_a - s0 * (R0 @ Cs_a)

    # 3. 7 自由度（巻尺固定時は 6 自由度）の仕上げ最適化：
    #    全目印の 2D 再投影誤差（px）＋ 壁点群の中央値壁距離（m → 重み付け）
    #    ※ 1 枚 4 点のときも、壁距離項が Cw_a 中心のスケール自由度 1 個を安定に閉じる。
    #    代表壁点（最大 80 点に均等間引き）
    step_w = max(1, len(wall_pts) // 80)
    w_sub = wall_pts[::step_w]
    w_weight = 12.0 / math.sqrt(len(w_sub))   # 1 m の壁距離ズレが約 12 px 相当（四隅再投影を壊さずスケールだけ安定化）

    def _sim_from_th(th: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        if fixed_scale is not None:
            sc = fixed_scale
            rv, Tv = th[:3], th[3:6]
        else:
            sc = s0 * math.exp(float(np.clip(th[0], -1.0, 1.0)))
            rv, Tv = th[1:4], th[4:7]
        dR, _ = cv2.Rodrigues(rv)
        return sc, dR @ R0, Tv

    def _residuals(th: np.ndarray) -> np.ndarray:
        sc, R_cur, T_cur = _sim_from_th(th)
        res = []
        for p in used_picks:
            c = imgs[p["photo"]]
            Rs_i = np.asarray(c["R"], float)
            ts_i = np.asarray(c["t"], float).reshape(3)
            Cs_i = -Rs_i.T @ ts_i
            Cw_i = sc * (R_cur @ Cs_i) + T_cur
            Rw_i = Rs_i @ R_cur.T
            Xc = Rw_i @ (p["xyz"] - Cw_i)
            z = max(float(Xc[2]), 1e-3)
            u = c["focal_px"] * float(Xc[0]) / z + c["w"] / 2.0
            v = c["focal_px"] * float(Xc[1]) / z + c["h"] / 2.0
            res.append(u - p["u"])
            res.append(v - p["v"])
        # 壁点群の壁面距離（外れは Huber が吸収）
        Pw = (sc * (R_cur @ w_sub.T)).T + T_cur
        wd = (Pw - p0_3w.reshape(1, 3)) @ n3_w
        res.extend((wd * w_weight).tolist())
        return np.asarray(res, float)

    th_init = np.concatenate([np.zeros(3), T0]) if fixed_scale is not None else np.concatenate([[0.0], np.zeros(3), T0])
    sol = least_squares(_residuals, th_init, method="trf", loss="huber", f_scale=15.0, max_nfev=60)
    s_opt, R_3d, T_3d = _sim_from_th(sol.x)

    # 再投影誤差（px）と壁面上の四隅残差（m）を計算
    reproj_errs = []
    res_m_by_id: dict[str, list[float]] = {}
    for p in used_picks:
        c = imgs[p["photo"]]
        Rs_i = np.asarray(c["R"], float)
        ts_i = np.asarray(c["t"], float).reshape(3)
        Cs_i = -Rs_i.T @ ts_i
        Cw_i = s_opt * (R_3d @ Cs_i) + T_3d
        Rw_i = Rs_i @ R_3d.T
        Xc = Rw_i @ (p["xyz"] - Cw_i)
        z = max(float(Xc[2]), 1e-3)
        u = c["focal_px"] * float(Xc[0]) / z + c["w"] / 2.0
        v = c["focal_px"] * float(Xc[1]) / z + c["h"] / 2.0
        reproj_errs.append(math.hypot(u - p["u"], v - p["v"]))
        # 光線と世界壁平面の交点との差（m）
        ray_c = np.array([(p["u"] - c["w"] / 2.0) / c["focal_px"],
                          (p["v"] - c["h"] / 2.0) / c["focal_px"], 1.0], float)
        ray_w = Rw_i.T @ ray_c
        den = float(n3_w @ ray_w)
        if abs(den) > 1e-6:
            lam = -float(n3_w @ (Cw_i - p0_3w)) / den
            if lam > 0:
                Xw_hit = Cw_i + lam * ray_w
                res_m_by_id.setdefault(p["id"], []).append(float(np.linalg.norm(Xw_hit - p["xyz"])))

    reproj_rms_px = float(np.sqrt(np.mean(np.square(reproj_errs))))
    res_m_vals = [float(np.mean(v)) for v in res_m_by_id.values()]
    rms_m = float(np.sqrt(np.mean(np.square(res_m_vals)))) if res_m_vals else 0.0

    # 相似変換の壁面 (s, z) 共分散を数値ヤコビアンで計算（regsigma 連携用）
    align_sigma = _compute_align_sigma(
        sfm_model, b, face_id, fr, plane, wall_pts, used_picks, tape_scale,
        s_opt, R_3d, T_3d, reproj_rms_px, rms_m,
    )

    return {
        "ok": True,
        "s": float(s_opt),
        "R": R_3d,
        "T": T_3d,
        "plane": plane,
        "face": face_id,
        "rms_m": round(rms_m, 4),
        "reproj_rms_px": round(reproj_rms_px, 2),
        "residual_m": {k: round(float(np.mean(v)), 4) for k, v in res_m_by_id.items()},
        "n_corners": len(res_m_by_id),
        "used_picks": [{k: v for k, v in p.items() if k != "xyz"} for p in used_picks],
        "tape": tape_info,
        "align_sigma": align_sigma,
    }


def _compute_align_sigma(sfm_model: dict, b: dict, face_id: str, fr: dict,
                         plane: dict, wall_pts: np.ndarray,
                         used_picks: list[dict], tape_scale: dict | None,
                         s0: float, R0: np.ndarray, T0: np.ndarray,
                         reproj_rms_px: float, rms_m: float) -> dict:
    """SfM 世界合わせの誤差伝播（2D 指し方誤差＋模型の箱誤差／巻尺誤差 → 壁面上の共分散）。
    壁面上の任意の点 (s, z) に対し、相似変換が動いたときの壁面座標のズレを 4 パラメータ
    [log s_face, θ_face, t_s, t_z] に近似して regsigma へ渡す。"""
    import cv2
    from .lod3 import quality as Q

    imgs = sfm_model["images"]
    f = next(x for x in b["faces"] if x["id"] == face_id)
    p0_w, u_w, n_w, _ = R_.face_frame(fr)
    p0_3w = np.array([p0_w[0], p0_w[1], 0.0], float)
    u3_w = np.array([u_w[0], u_w[1], 0.0], float)
    n3_w = np.array([n_w[0], n_w[1], 0.0], float)
    L_nom = float(fr["length_m"])
    top_nom = float(fr["top_z"])
    g_nom = float(fr["ground_offset"])

    # アンカー写真（目印最多の 1 枚）の 4 点 PnP＋壁距離比の写像で一次誤差伝播
    by_photo: dict[str, list[dict]] = {}
    for p in used_picks:
        by_photo.setdefault(p["photo"], []).append(p)
    anchor_pid, anchor_picks = max(by_photo.items(), key=lambda kv: len(kv[1]))
    acam = imgs[anchor_pid]
    Ka = R_.K_matrix(acam["focal_px"], acam["w"], acam["h"])
    Rs_a = np.asarray(acam["R"], float)
    ts_a = np.asarray(acam["t"], float).reshape(3)
    Cs_a = -Rs_a.T @ ts_a
    n_s, d_s = plane["n"], plane["d"]

    # 面の 4 点（基準点）を SfM 座標で固定し、摂動後の (s, R, T) がその 4 点を世界壁面のどこに写すかから
    # 面内 4 パラメータ [log_s, ang, ts, tz] の変化を読む
    ref_sz = np.array([[0.0, g_nom], [L_nom, g_nom], [0.0, top_nom], [L_nom, top_nom]], float)
    ref_Xw = np.array([R_.plane_to_world(fr, s, z).reshape(3) for s, z in ref_sz], float)
    ref_Xs = ((ref_Xw - T0.reshape(1, 3)) @ R0) / s0

    def face_params_for(picks_in: list[dict], scale_L: float = 1.0, scale_Z: float = 1.0,
                        tape_delta: float = 0.0) -> np.ndarray | None:
        P3 = np.array([
            R_.plane_to_world(fr, p["s"] * scale_L, g_nom + (p["z"] - g_nom) * scale_Z).reshape(3)
            for p in picks_in
        ], float)
        uv = np.array([[p["u"], p["v"]] for p in picks_in], float)
        ok, rv, tv = R_.pnp_solve(P3, uv, Ka)
        if not ok:
            return None
        Rw, _ = cv2.Rodrigues(rv)
        Cw = -Rw.T @ tv.reshape(3)
        R_cur = Rw.T @ Rs_a
        if tape_scale is not None and tape_scale.get("photo") in imgs:
            tcam = imgs[tape_scale["photo"]]
            P1 = _ray_plane_intersect(tcam, tape_scale["uv1"][0], tape_scale["uv1"][1], n_s, d_s)
            P2 = _ray_plane_intersect(tcam, tape_scale["uv2"][0], tape_scale["uv2"][1], n_s, d_s)
            if P1 is None or P2 is None or np.linalg.norm(P2 - P1) < 1e-6:
                return None
            sc = (float(tape_scale["dist_m"]) + tape_delta) / float(np.linalg.norm(P2 - P1))
        else:
            Dw = float((Cw - p0_3w) @ n3_w)
            dists = -(((wall_pts - Cs_a.reshape(1, 3)) @ R_cur.T) @ n3_w)
            pd = dists[dists > 1e-4]
            if len(pd) < 5 or Dw <= 0.5:
                return None
            sc = Dw / float(np.median(pd))
        T_cur = Cw - sc * (R_cur @ Cs_a)
        Xw_new = (sc * (R_cur @ ref_Xs.T)).T + T_cur
        sz_new = np.column_stack([(Xw_new - p0_3w) @ u3_w, Xw_new[:, 2]])
        sc2, R2, t2 = _sim2d_no_reflect(ref_sz, sz_new)
        return np.array([math.log(max(sc2, 1e-6)), math.atan2(R2[1, 0], R2[0, 0]), t2[0], t2[1]], float)

    th0 = face_params_for(anchor_picks)
    if th0 is None:
        return {}

    max_wh = max(acam["w"], acam["h"])
    prior_px = 0.0035 * max_wh
    sig_px = math.sqrt(0.5 * (prior_px ** 2) + 0.5 * (max(reproj_rms_px, prior_px) ** 2))
    cov4 = np.zeros((4, 4), float)
    eps_px = 2.0
    for i in range(len(anchor_picks)):
        for axis in ("u", "v"):
            p2 = [dict(x) for x in anchor_picks]
            p2[i][axis] += eps_px
            th1 = face_params_for(p2)
            if th1 is not None:
                dth = (th1 - th0) / eps_px * sig_px
                cov4 += np.outer(dth, dth)

    if tape_scale is None:
        sL = Q.sigma_of(f.get("length"))
        if sL and L_nom > 1e-3:
            th1 = face_params_for(anchor_picks, scale_L=(L_nom + sL) / L_nom)
            if th1 is not None:
                dth = th1 - th0
                cov4 += np.outer(dth, dth)
        sZ = Q.sigma_of(f.get("top_z"))
        if sZ and (top_nom - g_nom) > 1e-3:
            th1 = face_params_for(anchor_picks, scale_Z=((top_nom - g_nom) + sZ) / (top_nom - g_nom))
            if th1 is not None:
                dth = th1 - th0
                cov4 += np.outer(dth, dth)
    else:
        sig_tape = float(tape_scale.get("sigma_m") or 0.02)
        th1 = face_params_for(anchor_picks, tape_delta=sig_tape)
        if th1 is not None:
            dth = th1 - th0
            cov4 += np.outer(dth, dth)

    # SfM 合わせ残差（rms_m）と壁平面の反り（plane rms_sfm * s0）を並進分散に足す
    plane_rms_m = float(plane.get("rms_sfm") or 0.0) * float(s0)
    extra_var = (rms_m ** 2) * 0.5 + (plane_rms_m ** 2) * 0.25
    if extra_var > 0:
        cov4[2, 2] += extra_var
        cov4[3, 3] += extra_var

    return {
        "face": face_id,
        "theta0": th0.tolist(),
        "cov4": cov4.tolist(),
        "rms_m": round(float(rms_m), 4),
        "reproj_rms_px": round(float(reproj_rms_px), 2),
        "prior_px": round(float(sig_px), 1),
        "n_picks": len(used_picks),
        "mode": "tape" if tape_scale is not None else "corners",
    }


def sfm_point_sigma(align_sigma: dict, s: float, z: float) -> tuple[float, float] | None:
    """align_sigma から、壁面上の点 (s, z) における位置合わせ 1σ (σ_s, σ_z) を返す。"""
    if not align_sigma or "cov4" not in align_sigma:
        return None
    th0 = np.asarray(align_sigma["theta0"], float)
    cov4 = np.asarray(align_sigma["cov4"], float)
    ds, dz = s - th0[2], z - th0[3]
    J = np.array([
        [ds, -dz, 1.0, 0.0],
        [dz,  ds, 0.0, 1.0],
    ], float)
    S = J @ cov4 @ J.T
    return float(np.sqrt(max(S[0, 0], 0.0))), float(np.sqrt(max(S[1, 1], 0.0)))


# --- 台帳への登録 ---------------------------------------------------------------------------

def register_sfm_lite(building_json: Path, picks_docs: list[dict], reg: dict,
                      face_id: str = "f1", index: dict | None = None,
                      cache: FeatureCache | None = None,
                      tape_scale: dict | None = None,
                      photos: list[str] | None = None,
                      log=print) -> dict:
    """純 Python 増分 SfM ＋ 壁平面＆四隅／巻尺合わせを実行し、全合格写真を台帳 reg に登録する。"""
    from .sfm import apply_sim, ground_at, center as cam_center

    idx = index or load_index(INDEX_PATH)
    b = load_building(building_json)
    cache = cache or FeatureCache(Path("out") / b["id"] / "chain_feats")

    recs = [r for r in idx.get("photos", []) if r.get("building") == b["id"]
            and r["id"] not in R_.excluded_ids(reg, b["id"])]
    if photos:
        recs = [r for r in recs if any(r["id"].startswith(p) for p in photos)]

    items = []
    rec_by_id = {}
    for r in recs:
        p = R_.photo_path(r)
        if not p.exists():
            continue
        items.append({
            "key": r["id"], "path": p,
            "w": int(r["width"]), "h": int(r["height"]),
            "focal": focal_px_from_exif(r),
        })
        rec_by_id[r["id"]] = r

    sfm_model = reconstruct_sfm(items, cache, log=log)
    n_rec = len(sfm_model["images"])
    log(f"  SfM 復元: {n_rec}/{len(items)} 枚, 3D点 {len(sfm_model['points3d'])}, BA RMS {sfm_model.get('ba_rms_px', float('nan')):.2f} px")
    if n_rec < 2:
        return {"ok": False, "code": "sfm_failed", "reason": "SfM で 2 枚以上復元できなかった",
                "sfm": sfm_model, "added": [], "failed": {}}

    al = align_sfm_by_face_corners(sfm_model, b, face_id, picks_docs, tape_scale=tape_scale)
    if not al.get("ok"):
        return {"ok": False, "code": al.get("code", "align_failed"), "reason": al.get("reason", ""),
                "sfm": sfm_model, "align": al, "added": [], "failed": {}}

    log(f"  壁平面合わせ: inlier {al['plane']['n_inliers']} ({al['plane']['inlier_frac']:.0%}), "
        f"四隅 RMS {al['rms_m']*100:.1f} cm, scale={al['s']:.3f} ({'巻尺' if al.get('tape') else '四隅'})")

    dem = None
    try:
        from .site import load_dem
        dem = load_dem()
    except (OSError, FileNotFoundError, KeyError):
        dem = None

    added, failed = [], {}
    for pid, it in sfm_model["images"].items():
        rec = rec_by_id[pid]
        if it["reproj_rms_px"] > MAX_FINAL_RMS_PX:
            failed[pid] = ("reproj", f"SfM 再投影誤差 {it['reproj_rms_px']:.2f} px > {MAX_FINAL_RMS_PX}")
            continue
        Rw, tw = apply_sim(al, it["R"], it["t"])
        Cw = cam_center(Rw, tw)
        g, _ = ground_at(float(Cw[0]), float(Cw[1]), b, dem)
        hgt = float(Cw[2] - g)
        if not (MIN_CAM_HEIGHT <= hgt <= MAX_CAM_HEIGHT):
            failed[pid] = ("camera_height", f"カメラ高さ {hgt:.2f} m が範囲外")
            continue
        cam = R_.camera_dict(Rw, tw, it["focal_px"], it["w"], it["h"], g)
        vis = R_.visible_faces(b, cam)
        if not vis:
            failed[pid] = ("no_visible_face", "見える面が無い")
            continue
        entry = {
            "photo": pid, "building": b["id"], "face": rec.get("face") or "(pose)",
            "kind": "pose", "period": rec.get("period"), "file": rec.get("file"),
            "image_size": [it["w"], it["h"]],
            "camera": cam, "visible_faces": vis,
            "source": {
                "method": "sfm_lite：純 Python 増分 SfM＋疎バンドル調整 → 壁平面 RANSAC＋"
                          + ("巻尺 1 か所＋足元合わせ" if al.get("tape") else "面の四隅合わせ"),
                "kind": "sfm_lite",
                "align_sigma": al["align_sigma"],
                "rms_m": al["rms_m"],
                "plane_inlier_frac": al["plane"]["inlier_frac"],
            },
            "check": {
                "reproj_rms_px": round(it["reproj_rms_px"], 2),
                "n_points3d": it["n_points3d"],
                "camera_height_m": round(hgt, 2),
                "align_rms_m": al["rms_m"],
            },
            "registered_at": datetime.now().isoformat(timespec="seconds"),
            "registered_by": "sfm-lite",
        }
        R_.upsert(reg, entry)
        added.append(entry)
    return {"ok": True, "sfm": sfm_model, "align": al, "added": added, "failed": failed}

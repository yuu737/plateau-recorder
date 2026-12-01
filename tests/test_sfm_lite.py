"""純 Python 増分 SfM（sfm_lite）の単体テスト：疎 BA・壁平面 RANSAC・四隅／巻尺世界合わせ・regsigma。"""
from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from recorder import landmarks as LM
from recorder import locate
from recorder import registry as R_
from recorder import regsigma as RS
from recorder import sfm as SFM
from recorder import sfm_lite as SLITE
from recorder.schema import load_building


def _synthetic_wall_scene():
    """parts_building.json の面 0 を撮影する 5 台の合成カメラと壁面 3D 点群を作る。"""
    b = load_building("tests/fixtures/parts_building.json")
    f = b["faces"][0]
    fr = R_.face_rect_frame(b, f)
    p0, u_w, n_w, _ = R_.face_frame(fr)
    L, g, top = fr["length_m"], fr["ground_offset"], fr["top_z"]

    rng = np.random.default_rng(42)
    # 壁面上の点 180 点＋壁から少し外れた点（木・窓凹み）40 点
    s_vals = rng.uniform(0.5, L - 0.5, 180)
    z_vals = rng.uniform(g + 0.5, top - 0.5, 180)
    wall_pts = np.array([R_.plane_to_world(fr, s, z).reshape(3) for s, z in zip(s_vals, z_vals)], float)
    off_s = rng.uniform(0.5, L - 0.5, 40)
    off_z = rng.uniform(g + 0.5, top - 0.5, 40)
    off_d = rng.uniform(-1.5, 3.0, 40)
    off_pts = np.array([
        R_.plane_to_world(fr, s, z).reshape(3) + np.array([n_w[0], n_w[1], 0.0]) * d
        for s, z, d in zip(off_s, off_z, off_d)
    ], float)
    pts_w = np.vstack([wall_pts, off_pts])

    w, h, focal = 4000, 3000, 2200.0
    yaw_base = math.degrees(math.atan2(-n_w[0], -n_w[1])) % 360.0
    cam_specs = [
        (L * 0.25, 18.0, 1.5, yaw_base - 12.0, 12.0, 0.5),
        (L * 0.45, 22.0, 1.6, yaw_base - 3.0, 14.0, -0.4),
        (L * 0.55, 28.0, 1.6, yaw_base + 2.0, 12.0, 0.2),   # 全景相当（index 2）
        (L * 0.70, 19.0, 1.5, yaw_base + 10.0, 13.0, -0.3),
        (L * 0.85, 16.0, 1.7, yaw_base + 18.0, 14.0, 0.6),
    ]
    cams_w = []
    for sx, dist, cz, yaw, pitch, roll in cam_specs:
        C = np.r_[p0 + u_w * sx + n_w * dist, cz]
        Rm = locate.rotation_cv(yaw, pitch, roll)
        tv = -Rm @ C
        cams_w.append({"R": Rm, "t": tv, "C": C, "focal": focal, "w": w, "h": h})
    return b, f, fr, pts_w, cams_w


def test_fit_wall_plane_robust_to_outliers():
    b, f, fr, pts_w, cams_w = _synthetic_wall_scene()
    _, _, n_w, _ = R_.face_frame(fr)
    n_true = np.array([n_w[0], n_w[1], 0.0])
    C_arr = np.array([c["C"] for c in cams_w])
    pl = SLITE.fit_wall_plane(pts_w, C_arr)
    assert pl is not None
    cos_a = float(pl["n"] @ n_true)
    assert cos_a > 0.999   # 向き（表裏）も含めて 2.5° 以内（ほぼ 0°）
    assert pl["inlier_frac"] > 0.7


def test_bundle_adjust_converges_on_perturbed_cameras():
    _, _, _, pts_w, cams_w = _synthetic_wall_scene()
    rng = np.random.default_rng(123)
    # 観測作成
    kps_by_img = {}
    tracks = {}
    for cid, c in enumerate(cams_w):
        Xc = (pts_w - c["C"]) @ c["R"].T
        uv = np.column_stack([
            c["focal"] * Xc[:, 0] / Xc[:, 2] + c["w"] / 2.0,
            c["focal"] * Xc[:, 1] / Xc[:, 2] + c["h"] / 2.0,
        ])
        uv += rng.normal(0.0, 0.4, size=uv.shape)
        kps_by_img[cid] = uv
    for pi in range(len(pts_w)):
        tracks[pi] = {"xyz": pts_w[pi] + rng.normal(0.0, 0.15, size=3),
                      "obs": {cid: pi for cid in range(len(cams_w))}}

    # カメラ 2..4 に現実的な PnP 誤差レベルの摂動（回転 0.005 rad・位置 0.15 m）を与える
    cams = {}
    for cid, c in enumerate(cams_w):
        Rm, C_p = c["R"].copy(), c["C"].copy()
        if cid >= 2:
            dR, _ = cv2.Rodrigues(rng.normal(0.0, 0.005, size=3))
            Rm = dR @ Rm
            C_p = C_p + rng.normal(0.0, 0.15, size=3)
        tv = -Rm @ C_p
        cams[cid] = {"R": Rm, "t": tv, "focal": c["focal"], "focal_exif": c["focal"], "w": c["w"], "h": c["h"]}

    res = SLITE._bundle_adjust(cams, tracks, kps_by_img, fixed_cam0=0, scale_cam1=1, optimize_focal=False, max_nfev=60)
    assert res["ok"] and res["rms_px"] < 1.0
    src = np.array([SFM.center(cams[i]["R"], cams[i]["t"]) for i in range(len(cams_w))])
    dst = np.array([c["C"] for c in cams_w])
    s, Ra, Ta = SFM.umeyama(src, dst)
    err = np.linalg.norm((s * (Ra @ src.T)).T + Ta - dst, axis=1)
    assert float(err.max()) < 0.15


def test_align_sfm_by_corners_and_tape_with_regsigma():
    b, f, fr, pts_w, cams_w = _synthetic_wall_scene()
    # 既知の相似変換の逆で「未知スケール・未知姿勢の SfM 座標系」を作る
    s_true = 3.7
    R_true, _ = cv2.Rodrigues(np.array([0.4, -0.7, 0.3]))
    T_true = np.array([12.0, -5.0, 3.0])

    pts_s = ((pts_w - T_true) @ R_true) / s_true
    imgs_s = {}
    for i, c in enumerate(cams_w):
        Cs = (R_true.T @ (c["C"] - T_true)) / s_true
        Rs = c["R"] @ R_true
        ts = -Rs @ Cs
        imgs_s[f"cam{i}"] = {"R": Rs, "t": ts, "focal_px": c["focal"], "w": c["w"], "h": c["h"],
                             "n_points3d": len(pts_s), "reproj_rms_px": 0.5}
    sfm_model = {"images": imgs_s, "points3d": pts_s}

    # 全景 cam2 に四隅 4 点を投影（ノイズ 5 px）
    cat = [m for m in LM.catalog(b) if m["face"] == f["id"]]
    corners = [m for m in cat if "面の端" in m["name"] and ("地面" in m["name"] or "上端" in m["name"])]
    assert len(corners) == 4
    c2 = cams_w[2]
    rng = np.random.default_rng(99)
    picks = []
    for m in corners:
        Xc = c2["R"] @ (np.array(m["xyz"], float) - c2["C"])
        u = c2["focal"] * Xc[0] / Xc[2] + c2["w"] / 2.0 + float(rng.normal(0, 5.0))
        v = c2["focal"] * Xc[1] / Xc[2] + c2["h"] / 2.0 + float(rng.normal(0, 5.0))
        picks.append({"id": m["id"], "u": u, "v": v})
    pdoc = {"photo": "cam2", "face": f["id"], "picks": picks}

    # モード B1: 四隅 4 点合わせ
    al1 = SLITE.align_sfm_by_face_corners(sfm_model, b, f["id"], [pdoc])
    assert al1["ok"]
    for i, c in enumerate(cams_w):
        Rw, tw = SFM.apply_sim(al1, imgs_s[f"cam{i}"]["R"], imgs_s[f"cam{i}"]["t"])
        Cw = SFM.center(Rw, tw)
        assert float(np.linalg.norm(Cw - c["C"])) < 1.2

    # FaceRegSigma 連携確認
    Rw2, tw2 = SFM.apply_sim(al1, imgs_s["cam2"]["R"], imgs_s["cam2"]["t"])
    cam2_d = R_.camera_dict(Rw2, tw2, c2["focal"], c2["w"], c2["h"], 0.0)
    entry = {"photo": "cam2", "building": b["id"], "face": f["id"], "kind": "pose",
             "image_size": [c2["w"], c2["h"]], "camera": cam2_d, "visible_faces": R_.visible_faces(b, cam2_d),
             "source": {"kind": "sfm_lite", "align_sigma": al1["align_sigma"]}}
    frs = RS.FaceRegSigma({"entries": [entry], "not_registered": []}, b, f)
    assert frs.available
    sig = frs.at(fr["length_m"] * 0.5, 5.0)
    assert sig is not None and 0.05 < sig[0] < 2.0 and 0.05 < sig[1] < 2.0

    # モード B2: 巻尺 1 か所スケール（壁面上の 4.0 m 区間を cam1 に投影）
    c1 = cams_w[1]
    P_t1 = R_.plane_to_world(fr, 2.0, 1.5).reshape(3)
    P_t2 = R_.plane_to_world(fr, 6.0, 1.5).reshape(3)
    X1, X2 = c1["R"] @ (P_t1 - c1["C"]), c1["R"] @ (P_t2 - c1["C"])
    uv1 = [c1["focal"] * X1[0] / X1[2] + c1["w"] / 2.0, c1["focal"] * X1[1] / X1[2] + c1["h"] / 2.0]
    uv2 = [c1["focal"] * X2[0] / X2[2] + c1["w"] / 2.0, c1["focal"] * X2[1] / X2[2] + c1["h"] / 2.0]
    tape = {"photo": "cam1", "uv1": uv1, "uv2": uv2, "dist_m": 4.0, "sigma_m": 0.02}
    al2 = SLITE.align_sfm_by_face_corners(sfm_model, b, f["id"], [pdoc], tape_scale=tape)
    assert al2["ok"] and al2["tape"] is not None
    assert abs(al2["s"] / s_true - 1.0) < 0.03

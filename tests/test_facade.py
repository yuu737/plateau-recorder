"""写真 1 枚ずつの窓を写真をまたいで束ね、値と σ を出す（recorder.facade）。検出器は使わない（箱を手で作る）。"""
import math

import pytest

from recorder import facade


def box(photo, s0, s1, z0, z1, score=0.5):
    return {"photo": photo, "score": score, "px": [0, 0, 1, 1], "s0": s0, "s1": s1, "z0": z0, "z1": z1}


def test_iou_m():
    a = {"s0": 0, "s1": 2, "z0": 0, "z1": 2}
    assert facade.iou_m(a, a) == pytest.approx(1.0)
    assert facade.iou_m(a, {"s0": 1, "s1": 3, "z0": 0, "z1": 2}) == pytest.approx(1 / 3)
    assert facade.iou_m(a, {"s0": 5, "s1": 6, "z0": 0, "z1": 2}) == 0.0


def test_same_window_from_three_photos_gives_median_and_sigma():
    boxes = [box("A", 1.00, 2.00, 5.00, 6.50), box("B", 1.10, 2.10, 5.10, 6.40), box("C", 0.90, 1.95, 4.95, 6.55),
             box("A", 4.00, 5.00, 5.00, 6.50)]                     # 別の窓（A にだけ写る）
    wins = facade.fuse_boxes(boxes)
    assert len(wins) == 2
    w = max(wins, key=lambda w: w["n_photos"])
    assert w["n_photos"] == 3 and w["s0"] == pytest.approx(1.00)
    sd = float(__import__("numpy").std([1.00, 1.10, 0.90], ddof=1))
    assert w["sd_s0"] == pytest.approx(sd, abs=1e-3)
    assert w["sigma_s0"] == pytest.approx(math.sqrt(sd * sd / 3 + facade.FLOOR_M ** 2), abs=1e-3)
    assert {e["photo"] for e in w["evidence"]} == {"A", "B", "C"}
    one = min(wins, key=lambda w: w["n_photos"])
    assert one["n_photos"] == 1 and one["sigma_s0"] is None       # 1 枚だけ：照合なし、σ は出さない


def test_one_photo_contributes_one_box_per_window():
    # 同じ写真の重なった 2 つの箱は、同じ窓の束に入れない（写真どうしの照合にならないため）
    wins = facade.fuse_boxes([box("A", 1.0, 2.0, 5.0, 6.5, 0.9), box("A", 1.05, 2.05, 5.0, 6.5, 0.4)])
    assert sorted(w["n_photos"] for w in wins) == [1, 1]


def test_px_m_roundtrip():
    meta = {"px_per_m": 40.0, "origin_m": {"s": 12.5, "z_top": 20.0}}
    s, z = facade.px_to_m(meta, 80, 120)
    assert (s, z) == pytest.approx((14.5, 17.0))
    assert facade.m_to_px(meta, s, z) == pytest.approx((80, 120))


def test_tiles_cover_tall_image():
    ts = facade._tiles(900, 2900)
    assert ts[0][:2] == (0, 0) and max(t[3] for t in ts) == 2900 and all(t[2] == 900 for t in ts)


def test_recover_windows_confirms_real_and_rejects_wall_or_tree(tmp_path):
    """実写真検証リカバリ：暗い窓は2枚で回収し、何もない壁・緑の木・1枚しか写らない窓は作らない。"""
    import json
    import cv2
    import numpy as np

    fdir = tmp_path / "f1"
    fdir.mkdir()
    ppm = 40.0
    W, H = int(16 * ppm), int(10 * ppm)
    for ph, mask_right in [("p1", True), ("p2", False)]:
        img = np.full((H, W, 3), 200, np.uint8)   # 明るい壁
        mask = np.full((H, W), 255, np.uint8)
        # (a) 本物の暗い窓: s=2..4, z=4..6 (y=4..6m => y_px=4*40..6*40)
        x0, x1 = int(2 * ppm), int(4 * ppm)
        y0, y1 = int((10 - 6) * ppm), int((10 - 4) * ppm)
        img[y0:y1, x0:x1] = (40, 45, 50)
        # (b) 緑の木: s=6..8, z=4..6
        gx0, gx1 = int(6 * ppm), int(8 * ppm)
        img[y0:y1, gx0:gx1] = (30, 140, 30)       # BGR: 緑が強い
        # (c) 右側の暗い窓: s=12..14, z=4..6（p2 ではマスク外）
        rx0, rx1 = int(12 * ppm), int(14 * ppm)
        img[y0:y1, rx0:rx1] = (40, 45, 50)
        if not mask_right:
            mask[:, int(11 * ppm):] = 0
        cv2.imencode(".jpg", img)[1].tofile(str(fdir / f"{ph}.jpg"))
        cv2.imencode(".png", mask)[1].tofile(str(fdir / f"{ph}_mask.png"))
        meta = {"photo": ph, "face": "f1", "image": f"{ph}.jpg", "mask": f"{ph}_mask.png",
                "px_per_m": ppm, "origin_m": {"s": 0.0, "z_top": 10.0}}
        (fdir / f"{ph}.json").write_text(json.dumps(meta), encoding="utf-8")

    # 1枚検出の候補として (a) 本物窓、(b) 木、(c) 1枚しか写らない窓、(d) 何もない壁 s=9..11 を渡す
    fused_wins = [
        {"id": "w1", "n_photos": 1, "s0": 2.05, "s1": 3.95, "z0": 4.05, "z1": 5.95},
        {"id": "w2", "n_photos": 1, "s0": 6.0, "s1": 8.0, "z0": 4.0, "z1": 6.0},
        {"id": "w3", "n_photos": 1, "s0": 12.0, "s1": 14.0, "z0": 4.0, "z1": 6.0},
        {"id": "w4", "n_photos": 1, "s0": 9.0, "s1": 11.0, "z0": 4.0, "z1": 6.0},
    ]
    rec = facade.recover_windows("dummy_bid", "f1", fdir, fused_wins, [], min_n=2)
    assert len(rec) == 1
    w = rec[0]
    assert w["n_photos"] == 2
    assert w["s0"] == pytest.approx(2.0, abs=0.06)
    assert w["s1"] == pytest.approx(4.0, abs=0.06)
    assert w["z0"] == pytest.approx(4.0, abs=0.06)
    assert w["z1"] == pytest.approx(6.0, abs=0.06)
    assert w["sigma_s0"] >= facade.FLOOR_M


def test_regsigma_includes_model_length_uncertainty():
    """面の長さの ±（PLATEAU の箱の誤差）が regsigma の共分散に伝播すること。"""
    import copy
    import numpy as np
    from recorder import landmarks as LM, regsigma as REGS, registry as R_

    def M(v, tol):
        return {"value": v, "unit": "m", "tol": tol, "status": "estimated", "evidence": ["test"], "method": "test"}

    b0 = {
        "id": "t_reg", "ground_z": M(0.0, 0.0), "parapet_top": M(20.0, 0.0),
        "footprint": {"polygon": [[20, 0], [0, 0], [0, -10], [20, -10]]},
        "faces": [{
            "id": "f1", "name": "正面", "from": [20.0, 0.0], "to": [0.0, 0.0],
            "length": M(20.0, 0.0), "ground_offset": M(0.0, 0.0), "top_z": M(20.0, 0.0),
            "bays": {"count": {"value": 5, "unit": "個", "tol": None, "status": "measured"},
                     "pitch": M(3.5, 0.0), "pier_width": M(0.6, 0.0), "margin_from": M(1.0, 0.0)},
        }],
    }
    cat = LM.catalog(b0)
    # 正面から 25 m 離れた仮想カメラで目印を投影（少しノイズを乗せる）
    W, H, f = 4000, 3000, 1800.0
    C = np.array([10.0, 25.0, 2.0])
    fwd = np.array([0.0, -1.0, 0.3]); fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1]); right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R_cv = np.vstack([right, down, fwd])
    t_cv = -R_cv @ C
    rng = np.random.default_rng(42)
    picks = []
    for m in cat:
        Xc = R_cv @ np.array(m["xyz"]) + t_cv
        u = f * Xc[0] / Xc[2] + W / 2 + rng.normal(0, 5.0)
        v = f * Xc[1] / Xc[2] + H / 2 + rng.normal(0, 5.0)
        picks.append({"id": m["id"], "u": float(u), "v": float(v), "inlier": True})
    entry = {
        "photo": "p0", "building": "t_reg", "kind": "pose", "image_size": [W, H],
        "camera": R_.camera_dict(R_cv, t_cv, f, W, H, 0.0),
        "visible_faces": [{"face": "f1"}],
        "source": {"kind": "landmarks", "picks": picks},
    }
    pc_zero = REGS.seed_pose_cov(entry, b0)
    b1 = copy.deepcopy(b0)
    b1["faces"][0]["length"]["tol"] = 1.0   # 長さの ± 1.0 m
    pc_tol = REGS.seed_pose_cov(entry, b1)
    sh0, _ = REGS.face_point_sigma(pc_zero, b0["faces"][0], 15.0, 10.0)
    sh1, _ = REGS.face_point_sigma(pc_tol, b1["faces"][0], 15.0, 10.0)
    assert sh1 > sh0 + 0.03

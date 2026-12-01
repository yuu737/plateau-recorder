"""すべりの確かめ（recorder/slip.py、12/1 実験 C）。

作り物の建物（窓が 6 段 × 10 列にくり返す面 1 つ、左右は空）の写真を、カメラの位置から描いて確かめる。
  - 正しい位置の登録 → 端が合う（ok_end）
  - 柱 2 本分すべった登録 → 見えている端から見つけ、柱 2 本分だけ直す（corrected）
  - 端が写らない登録 → 確かめられない（inherited / unverified）
"""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from recorder import registry as R_
from recorder import slip as SL

PITCH = 3.0
L = 30.0
TOP = 21.0


def _building() -> dict:
    m = lambda v, tol=0.05: {"value": v, "unit": "m", "tol": tol, "status": "measured", "evidence": ["test"]}  # noqa: E731
    f = {"id": "f1", "from": [0.0, 0.0], "to": [L, 0.0], "length": m(L, 0.1), "top_z": m(TOP),
         "bays": {"count": {"value": 10, "status": "measured", "evidence": ["test"]}, "pitch": m(PITCH, 0.01)}}
    return {"id": "synth_test", "ground_z": 0.0, "faces": [f]}


WIN_LO, WIN_HI = -1e9, 1e9      # 窓を並べる s の範囲（余白のある面の試しで狭める）


def _facade_color(s: np.ndarray, z: np.ndarray) -> np.ndarray:
    """面の上の (s, z) の色（BGR）。面の外（s<0・s>L・z>TOP）は空、z<0 は地面。窓は 1.8×1.6 m、段は 3.5 m ごと。"""
    out = np.zeros(s.shape + (3,), np.float32)
    sky = np.array([235, 200, 150], np.float32)
    wall = np.array([170, 185, 200], np.float32)
    glass = np.array([90, 70, 60], np.float32)
    ground = np.array([110, 115, 115], np.float32)
    inside = (s >= 0) & (s <= L) & (z >= 0) & (z <= TOP)
    ls = np.mod(s, PITCH)
    lz = np.mod(z - 0.8, 3.5)
    win = inside & (ls > 0.6) & (ls < 2.4) & (lz > 0.9) & (lz < 2.5) & (z > 3.0) & (s > WIN_LO) & (s < WIN_HI)
    out[...] = sky
    out[z < 0] = ground
    out[inside] = wall
    out[win] = glass
    return out


def _camera(cx: float, dist: float = 12.0, h: float = 1.5, yaw_deg: float = 0.0, pitch_deg: float = 25.0,
            w: int = 1600, hh: int = 1200, focal: float = 700.0) -> dict:
    """面（y=0、外向きの法線 −y）の前 dist m、s=cx に立ち、面を向いて見上げるカメラ。"""
    C = np.array([cx, -dist, h])
    yaw, pit = math.radians(yaw_deg), math.radians(pitch_deg)
    fwd = np.array([math.sin(yaw) * math.cos(pit), math.cos(yaw) * math.cos(pit), math.sin(pit)])
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd])          # 世界 → カメラ（x 右、y 下、z 前）
    t = -R @ C
    return R_.camera_dict(R, t, focal, w, hh, 0.0)


def _render(cam: dict, path) -> None:
    """カメラの視線が面の平面（y=0）に当たる所の色で写真を描く（面より手前で地面に当たれば地面）。"""
    w, hh = cam["image_size"]
    R, t, f = np.array(cam["R_cv"]), np.array(cam["t_cv"]), cam["focal_px"]
    C = -R.T @ t
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(hh) + 0.5)
    d = np.stack([(u - w / 2) / f, (v - hh / 2) / f, np.ones_like(u)], -1) @ R      # 世界の向き
    with np.errstate(divide="ignore", invalid="ignore"):
        k = (0 - C[1]) / d[..., 1]
    P = C + d * k[..., None]
    img = _facade_color(P[..., 0], P[..., 2])
    img[(k <= 0) | ~np.isfinite(k)] = (235, 200, 150)
    rng = np.random.default_rng(0)
    img += rng.normal(0, 3, img.shape).astype(np.float32)
    cv2.imencode(".png", np.clip(img, 0, 255).astype(np.uint8))[1].tofile(str(path))


def _entry(cam: dict, path, photo: str = "p1", via=None) -> dict:
    e = {"photo": photo, "building": "synth_test", "face": "f1", "kind": "pose", "file": str(path),
         "image_size": cam["image_size"], "camera": cam}
    if via:
        e["via"] = via
    return e


@pytest.fixture()
def b():
    return _building()


def test_observed_ends_finds_left_end_and_ignores_dips():
    s = np.arange(-10, 30, 0.5)
    r = np.where(s < 4.0, 0.1, 0.9)
    r[(s > 12) & (s < 13)] = 0.2          # 面の中の短い落ち込み（柱・看板）は端にしない
    ends = SL.observed_ends(s, r)
    assert ends["left"] is not None and abs(ends["left"]["s"] - 3.75) < 0.6
    assert ends["right"] is None


def test_observed_ends_none_when_facade_everywhere():
    s = np.arange(0, 30, 0.5)
    assert SL.observed_ends(s, np.full(len(s), 0.9)) == {"left": None, "right": None}


def test_snap_to_pitch():
    assert SL.snap_to_pitch(-6.3, 3.0) == (-6.0, -2)
    assert SL.snap_to_pitch(-4.4, 3.0) == (-4.4, None)       # 1.5 本分：倍数に近くない
    assert SL.snap_to_pitch(0.4, 3.0) == (0.4, None)         # 0 本は直さない
    assert SL.snap_to_pitch(5.0, None) == (5.0, None)


def test_shift_entry_moves_camera_along_face(b):
    cam = _camera(10.0)
    e = _entry(cam, "x.png")
    e2 = SL.shift_entry(e, b, "f1", -6.0)
    C1 = np.array(e["camera"]["camera_xyz"])
    C2 = np.array(e2["camera"]["camera_xyz"])
    assert np.allclose(C2 - C1, [-6.0, 0.0, 0.0], atol=0.02)
    assert np.allclose(e2["camera"]["R_cv"], e["camera"]["R_cv"])
    assert e2["slip_corrections"][0]["shift_m"] == [-6.0, 0.0]


def test_end_check_ok_for_true_pose(b, tmp_path):
    cam = _camera(3.0)                     # 左の端（s=0）が写る
    p = tmp_path / "a.png"
    _render(cam, p)
    ec = SL.end_check(_entry(cam, p), b)
    assert ec["status"] == "ok", ec
    assert ec["ends"]["left"] is not None


def test_verify_corrects_two_bay_slip(b, tmp_path):
    true = _camera(3.0)
    p = tmp_path / "a.png"
    _render(true, p)
    slipped = SL.shift_entry(_entry(true, p), b, "f1", +2 * PITCH)       # 登録が柱 2 本分右へすべった
    e2, rec = SL.verify(slipped, b)
    assert rec["status"] == "corrected", rec
    assert rec["bays"] == -2 and abs(rec["shift_m"] + 2 * PITCH) < 1e-6
    assert np.allclose(e2["camera"]["camera_xyz"][:2], true["camera_xyz"][:2], atol=0.05)


def test_verify_no_end_is_inherited_only_with_verified_refs(b, tmp_path):
    cam = _camera(15.0, dist=6.0, pitch_deg=30.0)        # 面の真ん中を近くから：端が写らない
    p = tmp_path / "c.png"
    _render(cam, p)
    e = _entry(cam, p)
    ec = SL.end_check(e, b)
    assert ec["status"] == "no_end", ec
    _, rec = SL.verify(e, b, refs_verified=True)
    assert rec["status"] == "inherited"
    e3, rec3 = SL.verify(e, b, refs_verified=False)
    assert e3 is None and rec3["status"] == "unverified"


def test_check_registry_reregisters_child_of_corrected_photo(b, tmp_path):
    true = _camera(3.0)
    pa = tmp_path / "a.png"
    _render(true, pa)
    seed = _entry(true, pa, "seed")
    slipped = SL.shift_entry(_entry(true, pa, "s1", via=["seed"]), b, "f1", +2 * PITCH)
    slipped["registered_at"] = "2026-12-01T10:00:00"
    mid = _camera(15.0, dist=6.0, pitch_deg=30.0)
    pc = tmp_path / "c.png"
    _render(mid, pc)
    child = _entry(mid, pc, "s2", via=["s1"])
    child["registered_at"] = "2026-12-01T10:01:00"
    reg = {"entries": [seed, slipped, child], "not_registered": []}
    rows = {r["photo"]: r for r in SL.check_registry(reg, b, apply=True, log=lambda *_: None)}
    assert rows["seed"]["status"] == "ok_end"
    assert rows["s1"]["status"] == "corrected"
    assert rows["s2"]["status"] == "reregister"
    assert {e["photo"] for e in reg["entries"]} == {"seed", "s1"}
    assert any(n["photo"] == "s2" and n.get("slip_code") == "reregister" for n in reg["not_registered"])


def test_pnp_ransac_axis_aligned_plane():
    """東西にぴったり沿った面（3D の点が全部 y=0）でも RANSAC の PnP が解ける（OpenCV 4.12 の素の solvePnPRansac は失敗する）。"""
    cam = _camera(14.0, dist=25.0, pitch_deg=25.0)
    R, t, f = np.array(cam["R_cv"]), np.array(cam["t_cv"]), cam["focal_px"]
    w, hh = cam["image_size"]
    s, z = np.meshgrid(np.linspace(0, L, 8), np.array([0.0, 7.0, 14.0, TOP]))
    P = np.c_[s.ravel(), np.zeros(s.size), z.ravel()]
    X = P @ R.T + t
    uv = np.c_[f * X[:, 0] / X[:, 2] + w / 2, f * X[:, 1] / X[:, 2] + hh / 2]
    uv += np.random.default_rng(3).normal(0, 2.0, uv.shape)
    K = R_.K_matrix(f, w, hh)
    ok, rvec, tvec, inl = R_.pnp_ransac(P, uv, K, None, reprojectionError=20.0, iterationsCount=300, flags=cv2.SOLVEPNP_SQPNP)
    assert ok and len(inl) >= len(P) - 2
    Rm, _ = cv2.Rodrigues(rvec)
    C = -Rm.T @ tvec.ravel()
    assert np.allclose(C, cam["camera_xyz"], atol=0.3)


def test_blank_margins_are_not_mistaken_for_face_ends(tmp_path, monkeypatch):
    """端に窓の無い壁の余白（左右 6 m）がある面（12/1 実験 C の建物 A・B）。
    正しい位置は合う。余白より大きいすべり（柱 4 本分）は見つけるが、見えている端が角か窓の始まりか分からず
    直す量が一つに決まらないので、自動では直さず断る。余白より小さいすべりは写真からは見分けられない（限界）。"""
    import tests.test_slip as T
    monkeypatch.setattr(T, "WIN_LO", 6.0)
    monkeypatch.setattr(T, "WIN_HI", 24.0)
    b = _building()
    m = lambda v, tol=0.05: {"value": v, "unit": "m", "tol": tol, "status": "measured", "evidence": ["test"]}  # noqa: E731
    b["faces"][0]["bays"].update({"margin_from": m(5.4, 0.05), "pier_width": m(1.2, 0.05),
                                  "count": {"value": 6, "status": "measured", "evidence": ["test"]}})
    true = _camera(8.0)
    p = tmp_path / "m.png"
    _render(true, p)
    ec = SL.end_check(_entry(true, p), b)
    assert ec["status"] == "ok", ec
    slipped = SL.shift_entry(_entry(true, p), b, "f1", +4 * PITCH)
    e2, rec = SL.verify(slipped, b)
    assert e2 is None and rec["status"] == "slip_suspected", rec


def test_snap_in_range():
    assert SL.snap_in_range([-15.3, -14.3], 3.06) == (pytest.approx(-15.3), -5)
    assert SL.snap_in_range([-18.0, -6.0], 3.0)[1] is None          # 候補が 5 つ：決まらない
    assert SL.snap_in_range([0.2, 0.4], 3.0)[1] is None             # 0 本：直さない

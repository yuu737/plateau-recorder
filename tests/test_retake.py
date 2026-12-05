"""作れなかった窓の撮り足しの依頼（recorder.retake）。面の画像・読み係の報告・final.json を手で作って確かめる。"""
import json

import numpy as np
import pytest

from recorder import facade, retake

PPM = 40.0
W_M, H_M = 16.0, 10.0
COLS = [(2.0, 4.0), (6.0, 8.0), (10.0, 12.0)]
ROWS = [(2.0, 4.0), (6.0, 8.0)]


def _report():
    return {
        "building": "tb", "face": "f1", "reading_error_m": 0.3,
        "photo_alignment": [{"photo": "p1", "usable": True}, {"photo": "p2", "usable": True},
                            {"photo": "p3", "usable": False, "note": "面の歪みが大きい。使わない"}],
        "rows": [{"name": "1階", "z0": 0.0, "z1": 1.5, "kind": "entrance", "photos": ["p1"], "note": "入口"},
                 {"name": "2階", "z0": 2.0, "z1": 4.0, "kind": "window", "photos": ["p1", "p2"], "how_sure": "high"},
                 {"name": "3階", "z0": 6.0, "z1": 8.0, "kind": "window", "photos": ["p1"], "how_sure": "mid"}],
        "columns": {"count": 3, "edges_m": [{"col": i + 1, "s0": a, "s1": b} for i, (a, b) in enumerate(COLS)]},
        "exceptions": [{"what": "扉", "s0": 13.0, "s1": 15.0, "z0": 0.0, "z1": 3.0}],
        "not_this_face": [{"photo": "p1", "what": "木", "s0": 9.8, "s1": 12.2, "z0": 1.8, "z1": 4.2},
                          {"photo": "p2", "what": "木", "s0": 9.8, "s1": 12.2, "z0": 1.8, "z1": 4.2},
                          {"photo": "all", "what": "壁に落ちた木の影", "s0": 6.0, "s1": 8.0, "z0": 6.0, "z1": 8.0}],
    }


def _win(i, s0, s1, z0, z1, n=2):
    return {"id": i, "n_photos": n, "s0": s0, "s1": s1, "z0": z0, "z1": z1}


def _setup(tmp_path, made=None):
    """面 16 m × 10 m。窓 6 か所（2 段 × 3 列）を暗く塗る。p1 は全部、p2 は下の段だけ、p3（読み係が外した）は全部写す。"""
    import cv2

    root = tmp_path / "root"
    (root / "data" / "reports" / "tb").mkdir(parents=True)
    (root / "data" / "buildings").mkdir(parents=True)
    fdir = root / "out" / "facade" / "tb" / "f1"
    fdir.mkdir(parents=True)
    (root / "data" / "reports" / "tb" / "gaiheki_f1.json").write_text(json.dumps(_report(), ensure_ascii=False), encoding="utf-8")
    (root / "data" / "buildings" / "tb.json").write_text(json.dumps(
        {"id": "tb", "faces": [{"id": "f1", "name": "南面", "from": [0.0, 0.0], "to": [16.0, 0.0]}]}), encoding="utf-8")
    (root / "out" / "facade" / "tb" / "views.json").write_text(json.dumps(
        {"faces": [{"face": "f1", "rect": [0.0, W_M, 0.0, H_M]}]}), encoding="utf-8")
    W, H = int(W_M * PPM), int(H_M * PPM)
    for ph, top_z in (("p1", H_M), ("p2", 5.0), ("p3", H_M)):
        img = np.full((H, W, 3), 200, np.uint8)
        for z0, z1 in ROWS:
            for s0, s1 in COLS:
                img[int((H_M - z1) * PPM):int((H_M - z0) * PPM), int(s0 * PPM):int(s1 * PPM)] = (40, 45, 50)
        mask = np.full((H, W), 255, np.uint8)
        mask[:int((H_M - top_z) * PPM), :] = 0
        cv2.imencode(".jpg", img)[1].tofile(str(fdir / f"{ph}.jpg"))
        cv2.imencode(".png", mask)[1].tofile(str(fdir / f"{ph}_mask.png"))
        (fdir / f"{ph}.json").write_text(json.dumps(
            {"photo": ph, "face": "f1", "image": f"{ph}.jpg", "mask": f"{ph}_mask.png", "px_per_m": PPM,
             "origin_m": {"s": 0.0, "z_top": H_M}, "camera_xyz": [8.0, -15.0, 1.5]}), encoding="utf-8")
    if made is None:     # 下の段の列 1・2 と、上の段の列 1 を作った（数えの外の扉も 1 つ）
        made = [_win("w1", 2.05, 3.95, 2.02, 3.98), _win("w2", 6.1, 8.0, 2.0, 4.0), _win("w3", 2.0, 4.0, 6.0, 8.0),
                _win("w9", 13.1, 14.9, 0.1, 2.9)]
    (fdir / "final.json").write_text(json.dumps({"windows": made, "dropped": []}), encoding="utf-8")
    return root


def test_counted_grid_matches_facade_candidates(tmp_path, monkeypatch):
    """数えた升は、作る側の候補（facade._gaiheki_candidates）と同じ四角（例外に半分以上かかる升を外す）。"""
    rep = _report()
    rep["exceptions"].append({"what": "窓の無い所", "s0": 9.5, "s1": 12.5, "z0": 5.5, "z1": 8.5})
    (tmp_path / "data" / "reports" / "tb").mkdir(parents=True)
    (tmp_path / "data" / "reports" / "tb" / "gaiheki_f1.json").write_text(json.dumps(rep, ensure_ascii=False), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    cands = {tuple(round(c[k], 3) for k in ("s0", "s1", "z0", "z1")) for c in facade._gaiheki_candidates("tb", "f1")}
    grid = retake.counted_grid(rep)
    mine = {tuple(round(c[k], 3) for k in ("s0", "s1", "z0", "z1")) for c in grid["cells"] if not c.get("skip")}
    assert mine == cands and len(mine) == 5
    assert any(u["kind"] == "row" and u["what"] == "1階" for u in grid["uncounted"])       # 窓の段でない段は数えの外
    assert any(u["kind"] == "exception" and "数えの升 1 個" in u["why"] for u in grid["uncounted"])


def test_requests_from_missing_cells(tmp_path):
    root = _setup(tmp_path)
    res = retake.retake("tb", root)
    f = res["faces"][0]
    assert f["counted"]["n_windows"] == 6 and f["made"]["in_cells"] == 3
    assert [w["id"] for w in f["made"]["outside"]] == ["w9"] and f["made"]["outside"][0]["in_uncounted"]
    assert f["missing"]["n"] == 3
    by = {r["reason"]: r for r in res["requests"]}
    assert set(by) == {"few_photos", "hidden"}
    few = by["few_photos"]
    # 上の段の列 2・3 は p1 にしか丸ごと写らない（p2 は上が切れ、p3 は読み係が外した）→ 1 つの四角にまとまる
    assert few["n_windows"] == 2 and (few["s0"], few["s1"], few["z0"], few["z1"]) == (6.0, 12.0, 6.0, 8.0)
    assert few["photos_whole"] == ["p1"]
    assert "1 枚（p1）" in few["why"] and "p3" in few["why"] and "p2" in few["why"]
    assert "上の段まで入るよう" in few["how"] and "p1 と違う位置からもう 1 枚以上" in few["how"]
    assert "面から約 15 m" in few["how"]                         # 視点（登録の camera_xyz）から
    hid = by["hidden"]
    assert hid["n_windows"] == 1 and hid["s0"] == 10.0 and "木" in hid["why"] and "木が重ならない位置" in hid["how"]
    for r in res["requests"]:                                   # 棟 JSON の requests と同じ形
        assert r["kind"] == "photo" and r["face"] == "f1" and r["status"] == "open" and r["to"] == "staff"
        assert r["what"] and r["where"] and r["why"] and r["id"].startswith("f1-q")
        assert "南面" in r["where"] and "西端（from）" in r["where"]
    assert res["rules"]["truth_used"] is False


def test_spanning_window_marks_cells_and_not_counted_as_made(tmp_path):
    made = [_win("w1", 2.0, 4.0, 2.0, 4.0), _win("w2", 6.0, 8.0, 2.0, 4.0), _win("w3", 2.0, 4.0, 6.0, 8.0),
            _win("big", 1.8, 8.2, 5.8, 8.2)]                     # 上の段の列 1（w3 がある）・列 2 にまたがる大きな箱
    root = _setup(tmp_path, made)
    res = retake.retake("tb", root)
    f = res["faces"][0]
    assert [w["id"] for w in f["made"]["spanning"]] == ["big"] and len(f["made"]["spanning"][0]["cells"]) == 2
    assert f["missing"]["n"] == 3 and not f["split_mismatch"]
    cells = {(c["row"], c["col"]): c for c in f["cells"]}
    assert cells[(2, 2)]["spanned_by"] == ["big"] and not cells[(2, 2)].get("made")
    assert cells[(2, 2)]["reason"] == "few_photos"           # p1 にしか写らない訳が、またがる箱より先


def test_one_wide_window_over_empty_cells_is_split_mismatch_not_request(tmp_path):
    """道具が 1 つの幅広の窓として作り、読み係は 2 枚と数えた所は「作れなかった」ではない → 依頼にせず分けて書く。"""
    made = [_win("w1", 2.0, 4.0, 2.0, 4.0), _win("w3", 2.0, 4.0, 6.0, 8.0),
            _win("wide", 5.9, 12.1, 1.9, 4.1)]                   # 下の段の列 2・3 を 1 つの窓に（どちらの升もほかに窓が無い）
    root = _setup(tmp_path, made)
    res = retake.retake("tb", root)
    f = res["faces"][0]
    assert [x["id"] for x in f["split_mismatch"]] == ["wide"] and len(f["split_mismatch"][0]["cells"]) == 2
    req_cells = {(c["row"], c["col"]) for r in res["requests"] for x in r["rects"] for c in x["cells"]}
    assert (1, 2) not in req_cells and (1, 3) not in req_cells and f["missing"]["n"] == 2
    assert any("区切りが違う" in w for w in f["warnings"])


def test_not_confirmed_when_photos_exist_but_check_fails(tmp_path):
    """丸ごと写る写真が 2 枚あっても、窓の中が壁と同じ明るさなら確かめで認めない → 訳は確かめの結果だけを書く。"""
    import cv2

    root = _setup(tmp_path)
    fdir = root / "out" / "facade" / "tb" / "f1"
    for ph in ("p1", "p2"):                                     # 下の段の列 3 を壁の色に塗りつぶす（窓が見えない）
        img = cv2.imdecode(np.fromfile(str(fdir / f"{ph}.jpg"), np.uint8), cv2.IMREAD_COLOR)
        img[int(6 * PPM):int(8 * PPM), int(10 * PPM):int(12 * PPM)] = 200
        cv2.imencode(".jpg", img)[1].tofile(str(fdir / f"{ph}.jpg"))
    rep = _report()
    rep["not_this_face"] = []                                   # 木の記録を消す
    (root / "data" / "reports" / "tb" / "gaiheki_f1.json").write_text(json.dumps(rep, ensure_ascii=False), encoding="utf-8")
    res = retake.retake("tb", root)
    nc = [r for r in res["requests"] if r["reason"] == "not_confirmed"]
    assert len(nc) == 1 and nc[0]["sub"] == "none_ok" and nc[0]["n_windows"] == 1
    assert "窓と認めるのは 0 枚" in nc[0]["why"] and "記録から言えない" in nc[0]["why"]


def test_cli_writes_json_and_markdown_with_lf(tmp_path):
    from recorder.__main__ import main

    root = _setup(tmp_path)
    out = tmp_path / "o"
    assert main(["retake", "tb", "--root", str(root), "--out", str(out)]) == 0
    jp, mp = out / "retake_tb.json", out / "retake_tb.md"
    d = json.loads(jp.read_text(encoding="utf-8"))
    assert len(d["requests"]) == 2
    assert b"\r\n" not in jp.read_bytes() and b"\r\n" not in mp.read_bytes()
    md = mp.read_text(encoding="utf-8")
    assert "数えられなかった所" in md and "f1-q1" in md


@pytest.mark.parametrize("cols, want", [
    ({"centers_read": [1.0, 4.0], "window_width_m": 2.0}, [(0.0, 2.0), (3.0, 5.0)]),
    ({"count": 3, "s_first_center": 1.0, "pitch": 3.0, "window_width_m": 1.0}, [(0.5, 1.5), (3.5, 4.5), (6.5, 7.5)]),
])
def test_column_forms(cols, want):
    got = retake._col_ranges(cols)
    assert [x for r in got for x in r] == pytest.approx([x for r in want for x in r])

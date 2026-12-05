"""PLATEAU Recorder Web アプリ（serve.py / app_data.py）の自動テスト。"""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

from recorder import app_data, serve


def _get_json(base: str, path: str) -> tuple[int, dict]:
    try:
        with urllib.request.urlopen(base + path, timeout=10) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def _post_json(base: str, path: str, payload: dict) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def _make_demo_workspace(tmp_path: Path) -> Path:
    (tmp_path / "viewer").mkdir()
    (tmp_path / "viewer" / "hub.html").write_text("<html>hub</html>", encoding="utf-8")
    (tmp_path / "data" / "site").mkdir(parents=True)
    (tmp_path / "data" / "buildings").mkdir(parents=True)
    (tmp_path / "data" / "photos").mkdir(parents=True)
    (tmp_path / "data" / "site" / "demo.json").write_text(json.dumps({
        "campus": "demo", "university": "デモ市", "campus_name": "中心部",
        "scope": {"targets": ["b1"]}, "buildings": [{"id": "b1"}],
    }, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "data" / "buildings" / "b1.json").write_text(json.dumps({
        "id": "b1", "name": "デモ棟", "faces": [{"id": "f1"}], "blocks": [], "parts": [],
    }, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "data" / "photos" / "index.json").write_text(json.dumps({"photos": []}), encoding="utf-8")
    (tmp_path / "data" / "photos" / "registry.json").write_text(json.dumps({"entries": []}), encoding="utf-8")
    return tmp_path


def test_truth_evaluation_math():
    """答え合わせ（z 値・巻尺 ±・二項検定）の計算が仕様通りか。"""
    spec = {
        "building": "honbu",
        "items": [
            {
                "code": "F1", "title": "柱間", "kind": "length",
                "fields": [{"key": "F1_pitch", "label": "柱間", "model_value": 5.31, "model_tol": 0.054, "source_group": "measured"}],
            },
            {
                "code": "F2", "title": "柱型", "kind": "length",
                "fields": [{"key": "F2_pier", "label": "幅", "model_value": 0.90, "model_tol": 0.05, "source_group": "estimated"}],
            },
            {
                "code": "H1", "title": "階高", "kind": "stairs",
                "fields": [{"key": "H1_floor", "label": "階高", "model_value": 3.94, "model_tol": 0.14, "source_group": "estimated"}],
            },
        ],
    }
    meas = {
        "F1_pitch": {"read1": 5.32, "read2": 5.30, "k": 4},     # avg 5.31, diff 0 -> z = 0 (1sigma)
        "F2_pier": {"read1": 0.96, "read2": 0.96, "k": 1},      # diff 0.06, comb ~0.0502 -> z ~1.19 (2sigma)
        "H1_floor": {"read1": 3.95, "steps": 24},               # diff 0.01 -> z < 1 (1sigma)
    }
    ev = app_data.evaluate_truth(spec, meas)
    o = ev["overall"]
    assert o["n"] == 3
    assert o["in_1sigma"] == 2
    assert o["in_2sigma"] == 3
    assert o["out_2sigma"] == 0
    assert o["verdict_code"] == "calibrated"
    assert ev["by_group"]["measured"]["n"] == 1
    assert ev["by_group"]["estimated"]["n"] == 2


def test_api_functions_without_socket(tmp_path: Path):
    """ソケットを使わずに serve の API ロジックとスナップショット生成を検証。"""
    _make_demo_workspace(tmp_path)
    serve.SELECTED["campus"] = None

    written = app_data.write_snapshots(tmp_path, compute_retake=False)
    assert set(written.keys()) == {"overview.json", "retake.json", "truth_spec.json", "slip.json"}

    st = serve.api_status(tmp_path)
    assert st["ok"] is True and st["campus"] == "demo"

    ov = serve.api_overview(tmp_path)
    assert ov["campus"] == "demo"
    assert len(ov["buildings"]) == 1 and ov["buildings"][0]["id"] == "b1"

    rt = serve.api_retake_get(tmp_path)
    assert "requests" in rt

    sl = serve.api_slip_get(tmp_path)
    assert "buildings" in sl

    tr_post = serve.api_truth_post(tmp_path, {"measurements": {"F1_pitch": {"read1": 5.31, "k": 1}}})
    assert tr_post["ok"] is True
    tr_get = serve.api_truth_get(tmp_path)
    assert tr_get["measurements"]["F1_pitch"]["read1"] == 5.31


def test_real_repo_overview_and_truth():
    """実リポジトリのデータから overview / retake / truth_spec が正しく組めるか。"""
    root = Path(__file__).resolve().parents[1]
    ov = app_data.build_overview(root)
    assert ov["totals"]["buildings"] >= 4
    assert ov["totals"]["windows"]["total"] > 0
    spec = app_data.build_truth_spec(root)
    assert len(spec["items"]) == 20
    f1 = spec["items"][0]["fields"][0]
    assert f1["key"] == "F1_pitch" and f1["model_value"] is not None


def test_snapshot_and_server_endpoints(tmp_path: Path):
    """実 HTTP サーバ（127.0.0.1）での API・静的配信・パス制限を検証。"""
    _make_demo_workspace(tmp_path)
    serve.SELECTED["campus"] = None
    app_data.write_snapshots(tmp_path, compute_retake=False)

    srv = serve.make_server("127.0.0.1", 0, root=tmp_path)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    try:
        st, d = _get_json(base, "/api/status")
        assert st == 200 and d["ok"] is True

        st, ov = _get_json(base, "/api/overview")
        assert st == 200 and ov["campus"] == "demo"
        assert len(ov["buildings"]) == 1 and ov["buildings"][0]["id"] == "b1"

        st, tr_post = _post_json(base, "/api/truth", {"measurements": {"F1_pitch": {"read1": 5.31, "k": 1}}})
        assert st == 200 and tr_post["ok"] is True
        st, tr_get = _get_json(base, "/api/truth")
        assert st == 200 and tr_get["measurements"]["F1_pitch"]["read1"] == 5.31

        # 許可されていないパス（data/buildings/b1.json 等）は 404 で拒否される
        try:
            urllib.request.urlopen(base + "/data/buildings/b1.json", timeout=5)
            raise AssertionError("forbidden path should not be served")
        except urllib.error.HTTPError as e:
            assert e.code == 404

        # viewer/hub.html は配信される
        with urllib.request.urlopen(base + "/viewer/hub.html", timeout=5) as r:
            assert r.status == 200 and "hub" in r.read().decode("utf-8")
    finally:
        srv.shutdown()
        srv.server_close()

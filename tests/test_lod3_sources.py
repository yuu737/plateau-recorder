"""LOD3 の書き出しが読む、写真から出した窓（out/facade/…/final.json）と外壁の読み係の報告（扉・材質・使えない写真）。"""
import json

import pytest

from recorder import facade
from recorder.lod3 import build, quality


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "ROOT", tmp_path)
    monkeypatch.setattr(build, "FACADE_DIR", tmp_path / "out" / "facade")
    return tmp_path


FACE = {"id": "f6", "from": [0.0, 0.0], "to": [50.0, 0.0]}


def test_photo_windows_need_two_photos_and_carry_sigma(root):
    d = root / "out/facade/b1/f6"
    d.mkdir(parents=True)
    wins = [{"id": "w001", "n_photos": 3, "s0": 1.0, "s1": 5.3, "z0": 5.8, "z1": 8.75,
             "sigma_s0": 0.06, "sigma_s1": 0.05, "sigma_z0": 0.07, "sigma_z1": 0.05, "evidence": [{"photo": "P1"}], "regularized": "そのまま"},
            {"id": "w002", "n_photos": 1, "s0": 6.0, "s1": 7.0, "z0": 1.0, "z1": 2.0,
             "sigma_s0": None, "sigma_s1": None, "sigma_z0": None, "sigma_z1": None, "evidence": [{"photo": "P2"}]}]
    (d / "final.json").write_text(json.dumps({"windows": wins}), encoding="utf-8")
    # 外壁の読み係が位置合わせを確かめていない面では使わない
    assert build.photo_window_rects("b1", FACE) is None
    rep = root / "data/reports/b1"
    rep.mkdir(parents=True)
    (rep / "gaiheki_f6.json").write_text(json.dumps({"face": "f6", "photo_alignment": [{"photo": "P1", "usable": True}]}),
                                         encoding="utf-8")
    # 面ごとの決定（data/window_source.json）が photos でなければ使わない
    assert build.photo_window_rects("b1", FACE) is None
    (root / "data/window_source.json").write_text(json.dumps({"faces": {"b1/f6": {"use": "photos"}}}), encoding="utf-8")
    r = build.photo_window_rects("b1", FACE)
    assert [x["photo_window"] for x in r] == ["w001"]
    # 写真どうしの食い違い（縁ごとの σ の大きい方）は内訳として残す
    assert r[0]["photo_sigma_h"] == pytest.approx(0.06) and r[0]["photo_sigma_v"] == pytest.approx(0.07)
    # 確かさは、それに面の縮尺の幅を足した物（11/29）。縮尺の記録が無い面は PLATEAU の見込み 3 %（σ はその半分）× 原点からの距離
    k = 0.03 * quality.SIGMA_PER_TOL
    assert r[0]["scale_sigma_h"] == pytest.approx(k * 5.3, abs=1e-3) and r[0]["scale_sigma_v"] == pytest.approx(k * 8.75, abs=1e-3)
    assert r[0]["sigma_h"] == pytest.approx((0.06 ** 2 + (k * 5.3) ** 2) ** 0.5, abs=1e-3)
    assert r[0]["sigma_v"] == pytest.approx((0.07 ** 2 + (k * 8.75) ** 2) ** 0.5, abs=1e-3)
    # 巻尺の鎖で柱間を決めた面は、その ± の割合と、柱割りの原点（始まりの余白）の ± を使う
    f2 = {**FACE, "bays": {"pitch": {"value": 5.0, "tol": 0.05}, "margin_from": {"value": 0.5, "tol": 0.08}},
          "top_z": {"value": 20.0, "tol": 0.2}}
    sc = build.face_scale_sigma(f2)
    assert sc["h"] == pytest.approx(0.01 * quality.SIGMA_PER_TOL) and sc["v"] == pytest.approx(0.01 * quality.SIGMA_PER_TOL)
    assert sc["margin"] == pytest.approx(0.08 * quality.SIGMA_PER_TOL)
    r2 = build.photo_window_rects("b1", f2)
    assert r2[0]["sigma_h"] < r[0]["sigma_h"] and r2[0]["sigma_h"] > r2[0]["photo_sigma_h"]
    assert r[0]["source_file"] == "final.json" and r[0]["kind"] == "window"
    assert build.photo_window_rects("b1", {**FACE, "id": "f9"}) is None       # その面に無ければ棟 JSON の窓のまま


def test_doors_from_facade_reader(root):
    rep = root / "data/reports/b1"
    rep.mkdir(parents=True)
    doc = {"face": "f6", "made_by": {"model": "claude-opus-5-5"}, "reading_error_m": 0.3,
           "exceptions": [{"what": "扉（正面玄関）", "kind": "door", "s0": 15.0, "s1": 16.2, "z0": 0.0, "z1": 2.5, "how_sure": "mid",
                           "photos": ["P1"]},
                          {"what": "扉？", "kind": "door", "s0": 1.0, "s1": 2.0, "z0": 0.0, "z1": 2.5, "how_sure": "low"},
                          {"what": "ピロティ", "kind": "opening", "s0": 17, "s1": 30, "z0": 0, "z1": 4.8, "how_sure": "high"}],
           "materials": [{"where": "wall", "material": "磁器タイル", "color": "黄土色", "how_sure": "mid", "photos": ["P1"]}]}
    (rep / "gaiheki_f6.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    # 比べるための別の答え（gaiheki_f6_sonnet.json）は正式な報告を上書きしない
    (rep / "gaiheki_f6_sonnet.json").write_text(json.dumps({"face": "f6", "exceptions": [], "materials": []}), encoding="utf-8")
    ds = build.door_rects("b1", FACE)
    assert len(ds) == 1 and ds[0]["kind"] == "door" and ds[0]["claude_read"]
    assert ds[0]["sigma_h"] == pytest.approx(0.3 * quality.SIGMA_PER_TOL)
    assert build.gaiheki_reports("b1")["f6"]["materials"][0]["material"] == "磁器タイル"


def test_unusable_photos_are_excluded(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rep = tmp_path / "data/reports/b1"
    rep.mkdir(parents=True)
    (rep / "gaiheki_f6.json").write_text(json.dumps({"face": "f6", "photo_alignment": [
        {"photo": "P1", "shift_m": 0.0, "usable": True}, {"photo": "P2", "shift_m": 10.6, "usable": False, "note": "2 間ずれ"}]},
        ensure_ascii=False), encoding="utf-8")
    bad = facade.unusable_photos("b1", "f6")
    assert set(bad) == {"P2"} and "10.6" in bad["P2"]


def test_new_lineage_keys_have_codes():
    for k in ("photo_multi", "claude_read"):
        assert quality.LINEAGE_CODE[k] == "801" and k in quality.LINEAGE_RANK


def test_building_attributes_only_when_quote_verified(root):
    """名称と建築年は、引用を原文と照合できた値（verified.ok）だけを書く。書く場所は CityGML の並びどおり。"""
    from lxml import etree
    NS = build.NS
    bel = etree.Element(build.B + "Building")
    for ns, tag in (("core", "creationDate"), ("bldg", "class"), ("bldg", "usage"), ("bldg", "measuredHeight")):
        etree.SubElement(bel, "{%s}%s" % (NS[ns], tag))
    doc = {"buildings": {"b1": {
        "name": {"value": "本部棟", "source": "web", "url": "https://example.org/a", "quote": "本部棟",
                 "verified": {"ok": True, "checked_at": "2026-11-29T00:00:00", "page_sha256": "abc"}},
        "year_of_construction": {"value": 1985, "source": "web", "url": "https://example.org/b", "quote": "本部棟竣工",
                                 "verified": {"ok": False}}}}}
    (root / "data").mkdir(parents=True, exist_ok=True)
    (root / "data/attributes.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    done = build.add_building_attributes(bel, "b1")
    assert done == {"name": "本部棟"}                                   # 照合できていない建築年は書かない
    tags = [etree.QName(c).localname for c in bel]
    assert tags[0] == "name" and bel[0].text == "本部棟"
    assert "yearOfConstruction" not in tags
    gens = {c.get("name"): c[0].text for c in bel if etree.QName(c).namespace == NS["gen"]}
    assert gens["名称.出どころ"] == "Web で確認" and gens["名称.引用"] == "本部棟" and "照合して一致" in gens["名称.照合"]
    assert tags.index("stringAttribute") > tags.index("creationDate") and tags.index("class") > tags.index("stringAttribute")
    # 照合できたら建築年も書く。場所は bldg:usage の後・bldg:measuredHeight の前
    doc["buildings"]["b1"]["year_of_construction"]["verified"] = {"ok": True, "checked_at": "t", "page_sha256": "def"}
    (root / "data/attributes.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    done = build.add_building_attributes(bel, "b1")
    assert done == {"year_of_construction": 1985}                      # 名称はもうあるので二重に書かない
    tags = [etree.QName(c).localname for c in bel]
    assert tags.index("usage") < tags.index("yearOfConstruction") < tags.index("measuredHeight")
    assert bel[tags.index("yearOfConstruction")].text == "1985"
    assert build.add_building_attributes(bel, "b9") == {}              # 記録の無い棟は何も書かない

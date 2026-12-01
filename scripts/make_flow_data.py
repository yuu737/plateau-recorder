"""作る流れの画面（viewer/flow.html）のデータを作る。

本部棟の正面（f6）が、スマホの写真から LOD3 になるまでを 1 つの JSON と縮小画像にまとめる。
画面に出す画像は公開版（掲示物・人名・顔を塗った版）だけを使う。

  .venv/Scripts/python -I -X utf8 scripts/make_flow_data.py

読む物：
  data/buildings/honbu.json                      面の位置・柱間・高さ
  out/facade_public/honbu/f6/                    公開版の写真を 1 枚ずつ面に正面化した画像（80 px/m）と、撮った位置
  out/facade/honbu/f6/detections.json            写真ごとの窓の箱（面の m）
  out/facade/honbu/f6/fused.json・final.json     突き合わせた窓・並び方で整えた窓
  data/reports/honbu/gaiheki_f6.json             外壁の読み係（AI）が見抜いた、位置合わせのずれた写真
  data/plateau/…gml                              PLATEAU の元の LOD1
  out/lod3/dataset_lod30/…gml・evidence_lod30.json  書き出した LOD3 と、窓ごとの確かさ
書く物：out/flow/honbu_f6/flow.json と画像。

座標：画面の x＝東、y＝上、z＝南（three.js）。敷地の原点（北緯 35.1355・東経 136.9755）からの m。高さは標高そのまま。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from lxml import etree  # noqa: E402
from PIL import Image  # noqa: E402

from recorder import geo  # noqa: E402
from recorder.lod3 import SOURCE_GML  # noqa: E402
from recorder.lod3 import build as B  # noqa: E402
from recorder.lod3 import quality as Q  # noqa: E402

BID, FID = "honbu", "f6"
OUT = ROOT / "out" / "flow" / f"{BID}_{FID}"
PUB = ROOT / "out" / "facade_public" / BID / FID
FAC = ROOT / "out" / "facade" / BID / FID
LOD3_GML = ROOT / "out" / "lod3" / "dataset_lod30" / "udx" / "bldg" / "52365768_bldg_6697_op.gml"
EVIDENCE = ROOT / "out" / "lod3" / "evidence_lod30.json"
IMG_SCALE = 0.4            # 面の画像の縮小（80 px/m → 32 px/m）
THUMB = 420                # 元の写真（公開版）の縮小の長辺
NS = {"gml": "http://www.opengis.net/gml", "bldg": "http://www.opengis.net/citygml/building/2.0",
      "gen": "http://www.opengis.net/citygml/generics/2.0"}
GML_ID = "{http://www.opengis.net/gml}id"
NAMES = {"bldg_05e6cc71-7768-43d3-9af5-3ba5663c44c8": ("honbu", "本部棟"),
         "bldg_feae3e15-dd53-4b4a-8f30-bb05525d15e3": ("library", "図書館"),
         "bldg_89288d72-791f-424c-aadd-fb81a2ef906f": ("tower75", "タワー75"),
         "bldg_f8e12e3c-913b-4ee1-926c-bec978e8ef65": ("kyotsu-minami", "共通講義棟南")}


def ring(pos_list: str) -> list[list[float]]:
    """gml:posList（緯度 経度 高さ）→ 画面の座標 [x 東, y 上, z 南] の輪（閉じの点は落とす）。"""
    v = [float(x) for x in pos_list.split()]
    out = []
    for i in range(0, len(v) - 2, 3):
        x, y = geo.lonlat_to_xy(v[i + 1], v[i])
        out.append([round(x, 3), round(v[i + 2], 3), round(-y, 3)])
    if len(out) > 1 and out[0] == out[-1]:
        out.pop()
    return out


def polys_of(el, direct_tag: str) -> list[list[list[list[float]]]]:
    """el の直下の direct_tag（lod1Solid・lod3MultiSurface など）にある面を、[外の輪, 穴…] の並びで。"""
    res = []
    for holder in el.findall(f"bldg:{direct_tag}", NS):
        for poly in holder.iter("{http://www.opengis.net/gml}Polygon"):
            rs = [ring(pl.text) for pl in poly.iter("{http://www.opengis.net/gml}posList")]
            if rs and len(rs[0]) >= 3:
                res.append(rs)
    return res


def gen_attr(el, name: str) -> str | None:
    for a in el.findall("gen:stringAttribute", NS):
        if a.get("name") == name:
            v = a.find("gen:value", NS)
            return v.text if v is not None else None
    return None


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    b = json.loads((ROOT / "data" / "buildings" / f"{BID}.json").read_text(encoding="utf-8"))
    f = next(x for x in b["faces"] if x["id"] == FID)
    gz = float(b["ground_z"]["value"]) + float((f.get("ground_offset") or {}).get("value") or 0.0)
    p0, p1 = np.array(f["from"], float), np.array(f["to"], float)
    u = (p1 - p0) / np.linalg.norm(p1 - p0)
    pitch, cnt = f["bays"]["pitch"], f["bays"]["count"]
    sc = B.face_scale_sigma(f)

    # ---- 外壁の読み係（AI）の、写真ごとの位置合わせ
    gk = json.loads((ROOT / "data" / "reports" / BID / f"gaiheki_{FID}.json").read_text(encoding="utf-8"))
    align = {a["photo"]: a for a in gk["photo_alignment"]}
    idx = {p["id"]: p for p in json.loads((ROOT / "data" / "photos" / "index.json").read_text(encoding="utf-8"))["photos"]}

    # ---- 写真ごと：面に正面化した画像（公開版）を縮めて、写っていない所を透明にする
    photos = []
    for mj in sorted(PUB.glob("*.json")):
        m = json.loads(mj.read_text(encoding="utf-8"))
        pid = m["photo"]
        img = Image.open(PUB / m["image"]).convert("RGB")
        mask = Image.open(PUB / m["mask"]).convert("L")
        w, h = int(img.width * IMG_SCALE), int(img.height * IMG_SCALE)
        rgba = img.resize((w, h), Image.LANCZOS).convert("RGBA")
        rgba.putalpha(mask.resize((w, h), Image.BILINEAR).point(lambda v: 255 if v > 127 else 0))
        name = f"face_{len(photos):02d}.webp"
        rgba.save(OUT / name, "WEBP", quality=72, method=4)
        ppm = float(m["px_per_m"])
        # 面の画像の px は切り出し後の物で、origin_m がその左上（facade.px_to_m と同じ決まり）
        x0, y0, x1, y1 = 0, 0, img.width, img.height
        s0 = m["origin_m"]["s"]
        z1 = m["origin_m"]["z_top"]
        a = align.get(pid, {})
        shift = a.get("shift_m")
        bays = int(round(shift / pitch["value"])) if isinstance(shift, (int, float)) and abs(shift) > 0.6 * pitch["value"] else 0
        # ずれの種類：usable＝使える／bays＝柱の整数本分ずれている（戻せる見込み）／other＝斜め・切れ端など
        kind = "usable" if a.get("usable") is not False else ("bays" if bays else "other")
        thumb = None
        pub = (idx.get(pid) or {}).get("public_file")
        if pub and (ROOT / "data" / "photos" / pub).exists():
            t = Image.open(ROOT / "data" / "photos" / pub).convert("RGB")
            t.thumbnail((THUMB, THUMB), Image.LANCZOS)
            thumb = f"photo_{len(photos):02d}.jpg"
            t.save(OUT / thumb, "JPEG", quality=78)
        cam = m.get("camera_xyz") or [None, None, None]
        photos.append({"id": pid, "taken_at": (idx.get(pid) or {}).get("taken_at"), "face_img": name, "thumb": thumb,
                       "s0": round(s0, 3), "s1": round(s0 + (x1 - x0) / ppm, 3),
                       "z0": round(z1 - (y1 - y0) / ppm, 3), "z1": round(z1, 3),
                       "cam": None if cam[0] is None else [round(cam[0], 2), round(gz + cam[2], 2), round(-cam[1], 2)],
                       "kind": kind, "bays": bays, "shift_ai_m": shift,
                       "shift_m": round(bays * pitch["value"], 3) if bays else 0.0, "note": a.get("note")})

    # ---- 写真ごとの窓の箱（検出器）。面の m（s＝面の始まりから、z＝面の前の地面から）
    det = json.loads((FAC / "detections.json").read_text(encoding="utf-8"))
    boxes = [{"p": x["photo"], "sc": round(x["score"], 3), "s0": x["s0"], "s1": x["s1"], "z0": x["z0"], "z1": x["z1"]} for x in det["boxes"]]
    fused = json.loads((FAC / "fused.json").read_text(encoding="utf-8"))
    final = json.loads((FAC / "final.json").read_text(encoding="utf-8"))
    reg = {}
    for w in final["windows"]:
        reg[str(w.get("regularized"))] = reg.get(str(w.get("regularized")), 0) + 1
    fwins = [{k: w.get(k) for k in ("id", "n_photos", "s0", "s1", "z0", "z1", "sigma_s0", "sigma_s1", "sigma_z0", "sigma_z1", "regularized")}
             for w in final["windows"]]

    # ---- 巻尺の写真（公開版）
    tape_id = "本部棟正面柱92cm"
    tape = None
    pub = (idx.get(tape_id) or {}).get("public_file")
    if pub and (ROOT / "data" / "photos" / pub).exists():
        t = Image.open(ROOT / "data" / "photos" / pub).convert("RGB")
        t.thumbnail((1400, 1400), Image.LANCZOS)
        t.save(OUT / "tape.jpg", "JPEG", quality=82)
        tape = "tape.jpg"
    ruler = next(r for r in json.loads((ROOT / "data" / "rulers.json").read_text(encoding="utf-8"))["rulers"] if r["id"] == "tile_pitch_h_honbu")

    # ---- PLATEAU の元の LOD1（本部棟）
    lod1 = []
    for _, el in etree.iterparse(str(SOURCE_GML), tag="{http://www.opengis.net/citygml/building/2.0}Building"):
        if NAMES.get(el.get(GML_ID), ("",))[0] == BID:
            lod1 = polys_of(el, "lod1Solid")
        el.clear()

    # ---- 書き出した LOD3（4 棟）。窓は、作り方（写真どうしで突き合わせた窓か、AI が段と列を数えてプログラムが並べた窓か）も
    ev = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    lod3 = []
    counts = {}
    for _, el in etree.iterparse(str(LOD3_GML), tag="{http://www.opengis.net/citygml/building/2.0}Building"):
        key, ja = NAMES.get(el.get(GML_ID), (None, None))
        if key is None:
            continue
        surf = []
        c = {"windows": 0, "photo_windows": 0, "doors": 0}
        for tag in ("WallSurface", "RoofSurface", "OuterCeilingSurface", "OuterFloorSurface", "Window", "Door"):
            for s in el.iter("{http://www.opengis.net/citygml/building/2.0}" + tag):
                ps = polys_of(s, "lod3MultiSurface")
                if not ps:
                    continue
                e = ev.get(s.get(GML_ID)) or {}
                src = e.get("source")
                q = e.get("quality") or {}
                item = {"t": tag, "g": gen_attr(s, "精度.等級"), "polys": ps}
                if tag == "Window":
                    item["src"] = "photos" if src == "photos" else "model"
                    item["sig"] = [q.get("sigma_h"), q.get("sigma_v"), q.get("photo_sigma_h"), q.get("scale_sigma_h")]
                    c["windows"] += 1
                    c["photo_windows"] += src == "photos"
                elif tag == "Door":
                    c["doors"] += 1
                surf.append(item)
        lod3.append({"key": key, "name": ja, "surfaces": surf})
        counts[key] = c
        el.clear()

    doc = {
        "building": BID, "face": FID, "name": "本部棟の正面",
        "face_geom": {"from": [round(p0[0], 3), round(gz, 3), round(-p0[1], 3)], "dir": [round(u[0], 5), 0.0, round(-u[1], 5)],
                      "length": f["length"]["value"], "top_z": f["top_z"]["value"], "ground_h": round(gz, 3)},
        "bays": {"count": cnt["value"], "pitch": pitch["value"], "pitch_tol": pitch["tol"], "margin_from": f["bays"]["margin_from"]["value"]},
        "scale_sigma": {"h": sc["h"], "v": sc["v"], "margin": sc["margin"], "basis": sc["basis"]},
        "levels": [[name, h, v] for name, h, v in Q.LEVELS],
        "fuse": {"match_iou": 0.3, "floor_m": 0.05, "min_photos": 2},
        "tape": {"img": tape, "photo": tape_id, "pitch_m": ruler["value"], "pitch_tol_m": ruler["tol"],
                 "read": ruler["chain"][0]["read"], "n_read": ruler["chain"][0]["n"], "tiles_per_bay": 46},
        "photos": photos, "boxes": boxes, "final": fwins,
        "stats": {"photos": len(photos), "usable": sum(p["kind"] == "usable" for p in photos),
                  "shifted_by_bays": sum(p["kind"] == "bays" for p in photos), "other_unusable": sum(p["kind"] == "other" for p in photos),
                  "boxes": len(boxes), "fused": fused["summary"]["windows"], "fused_2plus": fused["summary"]["seen_by_2_or_more"],
                  "final": len(final["windows"]), "dropped": len(final.get("dropped") or []), "regularized": reg,
                  "assumption": final.get("assumption")},
        "lod1": lod1, "lod3": lod3, "counts": counts,
    }
    (OUT / "flow.json").write_text(json.dumps(doc, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    size = sum(p.stat().st_size for p in OUT.iterdir())
    print(f"書き出し: {OUT}（{len(list(OUT.iterdir()))} 個、{size / 1e6:.1f} MB）")
    print("写真", doc["stats"])
    print("窓", counts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

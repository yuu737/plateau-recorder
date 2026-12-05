"""CityGML 2.0 (PLATEAU LOD3.2) への自由ポリゴンメッシュ統合 PoC 実験スクリプト。

既存の数値設計図から生成した名城大学 本部棟（52365768_bldg_6697_op.gml）に対し、
自由曲面を持つ装飾庇メッシュ（フォトグラメトリ/LiDAR 由来を模擬）を
bldg:outerBuildingInstallation / bldg:BuildingInstallation として統合し、
  1. XSD 検査（CityGML 2.0 + i-UR 3.1）
  2. 既存 lod3Solid の閉合維持 ＋ 追加メッシュ自身の閉合（unmatched_edges == 0）
  3. 建物本体との干渉（めり込み）除去（manifold3d boolean difference）
  4. ポリゴン密度（高・中・軽量）ごとの CityGML サイズ増分・処理時間・退化三角形チェック
を実測する。本番ファイルは一切変更しない。
"""
from __future__ import annotations

import copy
import math
import sys
import time
import uuid
from collections import defaultdict
from pathlib import Path

import manifold3d as M
import numpy as np
from lxml import etree
from pyproj import Transformer

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from recorder.lod3 import gmlcheck

SRC_GML = REPO / "out" / "lod3" / "dataset_lod32" / "udx" / "bldg" / "52365768_bldg_6697_op.gml"
OUT_DIR = REPO / "out" / "poc_hybrid"

NS = {
    "core": "http://www.opengis.net/citygml/2.0",
    "bldg": "http://www.opengis.net/citygml/building/2.0",
    "gml": "http://www.opengis.net/gml",
    "gen": "http://www.opengis.net/citygml/generics/2.0",
}
B = f"{{{NS['bldg']}}}"
GM = f"{{{NS['gml']}}}"
GEN = f"{{{NS['gen']}}}"


def make_freeform_canopy(nx: int, ny: int, width: float = 6.0, depth: float = 2.4, thickness: float = 0.25) -> M.Manifold:
    """波打つ自由曲面の装飾庇メッシュ（閉じた三角メッシュ）を生成する。"""
    xs = np.linspace(-width / 2, width / 2, nx + 1)
    ys = np.linspace(-0.3, depth, ny + 1)  # y < 0 は壁へのめり込み（干渉テスト用）
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    # 自由曲面（二重正弦波＋アーチ）
    Z_top = 0.45 * np.cos(np.pi * X / width) + 0.14 * np.sin(2.0 * np.pi * X / width) * np.sin(np.pi * np.clip(Y, 0, depth) / depth)
    Z_bot = Z_top - thickness

    n_grid = (nx + 1) * (ny + 1)
    verts_top = np.column_stack([X.ravel(), Y.ravel(), Z_top.ravel()])
    verts_bot = np.column_stack([X.ravel(), Y.ravel(), Z_bot.ravel()])
    verts = np.vstack([verts_top, verts_bot]).astype(np.float32)

    def idx(i, j, top=True):
        return i * (ny + 1) + j + (0 if top else n_grid)

    tris = []
    # 上面（+z向き）と下面（-z向き）
    for i in range(nx):
        for j in range(ny):
            a, b, c, d = idx(i, j, True), idx(i + 1, j, True), idx(i + 1, j + 1, True), idx(i, j + 1, True)
            tris.append((a, b, c))
            tris.append((a, c, d))
            a2, b2, c2, d2 = idx(i, j, False), idx(i + 1, j, False), idx(i + 1, j + 1, False), idx(i, j + 1, False)
            tris.append((a2, c2, b2))
            tris.append((a2, d2, c2))

    # 側面 4 辺
    for i in range(nx):
        # j = 0 (-y向き)
        tris.append((idx(i, 0, True), idx(i, 0, False), idx(i + 1, 0, False)))
        tris.append((idx(i, 0, True), idx(i + 1, 0, False), idx(i + 1, 0, True)))
        # j = ny (+y向き)
        tris.append((idx(i, ny, True), idx(i + 1, ny, False), idx(i, ny, False)))
        tris.append((idx(i, ny, True), idx(i + 1, ny, True), idx(i + 1, ny, False)))
    for j in range(ny):
        # i = 0 (-x向き)
        tris.append((idx(0, j, True), idx(0, j + 1, False), idx(0, j, False)))
        tris.append((idx(0, j, True), idx(0, j + 1, True), idx(0, j + 1, False)))
        # i = nx (+x向き)
        tris.append((idx(nx, j, True), idx(nx, j, False), idx(nx, j + 1, False)))
        tris.append((idx(nx, j, True), idx(nx, j + 1, False), idx(nx, j + 1, True)))

    mesh = M.Mesh(vert_properties=verts, tri_verts=np.array(tris, dtype=np.uint32))
    mf = M.Manifold(mesh)
    assert mf.status() == M.Error.NoError, f"Manifold error: {mf.status()}"
    return mf


def check_mesh_closed(verts: np.ndarray, tris: np.ndarray) -> dict:
    cnt = defaultdict(int)
    degen = 0
    min_area = float("inf")
    for t in tris:
        p0, p1, p2 = verts[t[0]], verts[t[1]], verts[t[2]]
        area = 0.5 * float(np.linalg.norm(np.cross(p1 - p0, p2 - p0)))
        if area < 1e-6:
            degen += 1
        if area < min_area:
            min_area = area
        k = [tuple(np.round(p, 3)) for p in (p0, p1, p2)]
        for i in range(3):
            cnt[(k[i], k[(i + 1) % 3])] += 1
    bad = sum(1 for e, n in cnt.items() if n != 1 or cnt.get((e[1], e[0]), 0) != 1)
    return {"tris": len(tris), "verts": len(verts), "unmatched_edges": bad, "degenerate_tris": degen, "min_area_cm2": round(min_area * 1e4, 2)}


def inject_installation(doc: etree._ElementTree, verts_local: np.ndarray, tris: np.ndarray, origin_xy: tuple[float, float], base_z: float, label: str) -> etree._ElementTree:
    doc2 = copy.deepcopy(doc)
    root = doc2.getroot()
    inv = Transformer.from_crs("EPSG:6675", "EPSG:6668", always_xy=True)

    # 最初の LOD3 建物（名城大 本部棟）に BuildingInstallation を追加
    target_bldg = None
    for bel in root.iter(B + "Building"):
        if bel.find(B + "lod3Solid") is not None:
            target_bldg = bel
            break
    assert target_bldg is not None, "LOD3 building not found"

    ox, oy = origin_xy
    lon, lat = inv.transform(verts_local[:, 0] + ox, verts_local[:, 1] + oy)
    h = verts_local[:, 2] + base_z
    llh = np.column_stack([lat, lon, h])

    oi = etree.Element(B + "outerBuildingInstallation")
    inst_id = f"inst_poc_hybrid_{label}_{uuid.uuid4().hex[:8]}"
    bi = etree.SubElement(oi, B + "BuildingInstallation", {GM + "id": inst_id})

    for name, val in (
        ("出どころ", "自由ポリゴンメッシュ（PoC・ハイブリッド実験）"),
        ("ポリゴン数", str(len(tris))),
    ):
        sa = etree.SubElement(bi, GEN + "stringAttribute", name=name)
        v = etree.SubElement(sa, GEN + "value")
        v.text = val

    g = etree.SubElement(bi, B + "lod3Geometry")
    ms = etree.SubElement(g, GM + "MultiSurface")
    for idx_t, t in enumerate(tris):
        sm = etree.SubElement(ms, GM + "surfaceMember")
        poly = etree.SubElement(sm, GM + "Polygon", {GM + "id": f"poly_{inst_id}_{idx_t}"})
        ext = etree.SubElement(poly, GM + "exterior")
        lr = etree.SubElement(ext, GM + "LinearRing")
        pl = etree.SubElement(lr, GM + "posList")
        ring = np.vstack([llh[t], llh[t[0]]])
        pl.text = " ".join(f"{r[0]:.8f} {r[1]:.8f} {r[2]:.3f}" for r in ring)

    # CityGML 2.0 BuildingType の要素順序：outerBuildingInstallation は boundedBy の前
    first_bb = target_bldg.find(B + "boundedBy")
    if first_bb is not None:
        target_bldg.insert(list(target_bldg).index(first_bb), oi)
    else:
        target_bldg.append(oi)
    return doc2


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base_size = SRC_GML.stat().st_size
    doc = etree.parse(str(SRC_GML), etree.XMLParser(huge_tree=True))
    xs = gmlcheck.driver_xsd()

    # 基準座標（名城大 本部棟の EPSG:6675 原点付近）
    fwd = Transformer.from_crs("EPSG:6668", "EPSG:6675", always_xy=True)
    ox, oy = fwd.transform(136.9755, 35.1355)

    # 模擬の建物本体壁（y <= 0 の領域）とのめり込み干渉を想定
    wall_box = M.Manifold.cube([20.0, 2.0, 10.0], center=False).translate([-10.0, -2.0, -5.0])

    print(f"Base CityGML: {SRC_GML.name} ({base_size / 1024:.1f} KB)")
    print("-" * 92)
    print(f"{'密度':<10} {'元Tris':>7} {'干渉除去後':>9} {'非閉合辺':>8} {'退化面':>6} {'最小面積cm2':>10} {'XSD':>6} {'サイズ増分KB':>12} {'時間ms':>7}")
    print("-" * 92)

    for label, nx, ny in (("高密度", 36, 16), ("中密度", 18, 8), ("軽量化", 10, 4)):
        t0 = time.perf_counter()
        raw = make_freeform_canopy(nx, ny)
        raw_tris = len(raw.to_mesh().tri_verts)

        # 本体壁とのめり込み部分をブーリアン差集合で綺麗にカット
        clipped = raw - wall_box
        mesh = clipped.to_mesh()
        verts = np.array(mesh.vert_properties[:, :3], dtype=float)
        tris = np.array(mesh.tri_verts, dtype=int)
        stats = check_mesh_closed(verts, tris)

        doc_out = inject_installation(doc, verts, tris, (ox, oy), base_z=38.0, label=label)
        out_path = OUT_DIR / f"hybrid_{label}.gml"
        doc_out.write(str(out_path), xml_declaration=True, encoding="UTF-8")

        # XSD 検査＋既存 lod3Solid の健全性チェック
        parsed = etree.parse(str(out_path), etree.XMLParser(huge_tree=True))
        xsd_ok = xs.validate(parsed)
        solids = gmlcheck.check_solids(parsed.getroot())
        solid_ok = all(s.get("unmatched_edges", 1) == 0 and s.get("missing_refs", 1) == 0 for s in solids)
        dt_ms = (time.perf_counter() - t0) * 1000
        delta_kb = (out_path.stat().st_size - base_size) / 1024

        print(f"{label:<10} {raw_tris:>7} {stats['tris']:>9} {stats['unmatched_edges']:>8} {stats['degenerate_tris']:>6} {stats['min_area_cm2']:>10.2f} {'合格' if (xsd_ok and solid_ok) else '不合格':>6} {delta_kb:>+12.1f} {dt_ms:>7.0f}")
        if not xsd_ok:
            for e in list(xs.error_log)[:5]:
                print("  XSD ERR:", e.line, e.message)


if __name__ == "__main__":
    main()

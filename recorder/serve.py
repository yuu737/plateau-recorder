"""PLATEAU Recorder のローカル Web アプリサーバ `recorder serve`。

標準ライブラリの http.server だけで動き、追加の Web フレームワークは不要。
判断・計算は既存の recorder モジュール（photos / slip / sfm_lite / retake / facade / lod3 / agents / app_data）に任せ、
このファイルは安全な受付・ジョブ管理・JSON API 配信に徹する。

API キー（ANTHROPIC_API_KEY）を設定すれば AI 係（Claude）の自動実行・再開・進行役がそのまま動く。
キーが無い環境でも、写真・巻尺の投入、すべり検査、4 点 PnP / 増分 SfM、正面化・LOD3 書き出し・XSD 検査、
撮り足し依頼（retake）、実測による答え合わせ、CityGML ダウンロードはすべて動く（AI 係は安全な dry-run）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime
from email import policy
from email.parser import BytesParser
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from . import app_data

DEFAULT_PORT = 8767
DEFAULT_HOST = "127.0.0.1"
STATIC_PREFIXES = ("viewer/", "out/", "data/photos/")
MAX_BODY = 1 << 30
UNSORTED = "unsorted"
_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_IMG_EXTS = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp"}
CAMPUS_ENV = "RECORDER_CAMPUS"

_photos_lock = threading.Lock()
_runs_lock = threading.Lock()
RUNS: dict[str, dict] = {}         # 棟 id -> AI 係パイプライン状態
JOBS: dict[str, dict] = {}         # job_id -> コード工程ジョブ状態
_last_folder: dict[str, str] = {}
SELECTED: dict[str, str | None] = {"campus": None}


def log(msg: str) -> None:
    print(f"{datetime.now():%H:%M:%S} {msg}", flush=True)


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _jload(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def slug_of(text: str | None) -> str:
    import unicodedata

    s = unicodedata.normalize("NFKC", text or "area").lower()
    s = re.sub(r"[^a-z0-9]+", "-", s).strip("-")
    return s or "area"


def _selected_campus(root: Path) -> str | None:
    if SELECTED.get("campus"):
        return SELECTED["campus"]
    v = (os.environ.get(CAMPUS_ENV) or "").strip()
    if v:
        return v
    return app_data.default_campus(root)


def _select_campus(root: Path, campus: str) -> None:
    SELECTED["campus"] = campus
    os.environ[CAMPUS_ENV] = campus
    if len(app_data.list_campuses(root)) >= 2:
        (root / "data" / "site" / "default_campus.txt").write_text(campus + "\n", encoding="utf-8")


class Busy(Exception):
    pass


class Refused(Exception):
    pass


# --- サブプロセス・バックグラウンドジョブ -------------------------------------------------------

def _py_recorder() -> list[str]:
    return [sys.executable, "-I", "-X", "utf8", "-m", "recorder"]


def _run_cmd(cmd: list[str], root: Path, on_line) -> int:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    pr = subprocess.Popen(
        cmd, cwd=str(root), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        env=env, text=True, encoding="utf-8", errors="replace",
    )
    assert pr.stdout is not None
    for line in pr.stdout:
        on_line(line.rstrip())
    return pr.wait()


def _job_public(j: dict) -> dict:
    return {k: (list(v[-40:]) if k == "log" else v) for k, v in j.items()}


def _start_job(kind: str, label: str, target_fn, *, building: str | None = None) -> dict:
    with _runs_lock:
        for j in JOBS.values():
            if j["state"] == "running" and j["kind"] == kind and j.get("building") == building:
                raise Busy([f"{kind}:{building or 'all'}"])
        jid = f"{kind}_{datetime.now():%H%M%S}_{len(JOBS) + 1}"
        job = {
            "id": jid,
            "kind": kind,
            "label": label,
            "building": building,
            "state": "running",
            "started_at": _now(),
            "finished_at": None,
            "error": None,
            "result": None,
            "log": [],
        }
        JOBS[jid] = job

    def add_log(line: str) -> None:
        if line:
            with _runs_lock:
                job["log"].append(line)
                if len(job["log"]) > 300:
                    del job["log"][:-300]

    def runner() -> None:
        try:
            res = target_fn(add_log)
            with _runs_lock:
                job["state"] = "done"
                job["result"] = res
        except Exception as e:  # noqa: BLE001
            with _runs_lock:
                job["state"] = "error"
                job["error"] = f"{type(e).__name__}: {e}"
            log(f"job {jid} エラー: {job['error']}")
        finally:
            with _runs_lock:
                job["finished_at"] = _now()
            log(f"job {jid} ({label}): {job['state']}")

    threading.Thread(target=runner, name=f"job-{jid}", daemon=True).start()
    return _job_public(job)


def _start_cmd_job(root: Path, kind: str, label: str, cmds: list[tuple[str, list[str]]],
                   *, building: str | None = None, refresh_snapshot: bool = True) -> dict:
    def run(add_log) -> dict:
        ran = []
        for step_name, cmd in cmds:
            add_log(f"▶ {step_name}")
            code = _run_cmd(cmd, root, add_log)
            ran.append({"step": step_name, "code": code})
            if code != 0:
                raise RuntimeError(f"{step_name} が終了コード {code} で止まりました")
        if refresh_snapshot:
            add_log("▶ アプリ用スナップショット更新")
            app_data.write_snapshots(root, compute_retake=False)
        return {"steps": ran}

    return _start_job(kind, label, run, building=building)


# --- 基本 API -----------------------------------------------------------------------------------

def api_status(root: Path) -> dict:
    from . import agents

    with _runs_lock:
        running_jobs = sum(1 for j in JOBS.values() if j["state"] == "running")
        running_runs = sum(1 for r in RUNS.values() if r.get("state") == "running")
    return {
        "ok": True,
        "mode": "server",
        "campus": _selected_campus(root),
        "api_key": bool(os.environ.get("ANTHROPIC_API_KEY")),
        "max_usd_default": agents.DEFAULT_MAX_USD,
        "running_jobs": running_jobs,
        "running_runs": running_runs,
        "server_time": _now(),
    }


def api_overview(root: Path) -> dict:
    ov = app_data.build_overview(root, campus=_selected_campus(root))
    ov["server"] = api_status(root)
    return ov


def api_jobs() -> dict:
    with _runs_lock:
        items = [_job_public(j) for j in reversed(list(JOBS.values()))][:25]
    return {"jobs": items}


# --- エリア・新規建物 ---------------------------------------------------------------------------

def _bbox_of(v) -> tuple[float, float, float, float] | None:
    if v in (None, "", []):
        return None
    if isinstance(v, str):
        v = [x for x in re.split(r"[,\s、，]+", v.strip()) if x]
    b = tuple(float(x) for x in v)
    if len(b) != 4:
        raise ValueError("範囲（bbox）は 南の緯度, 西の経度, 北の緯度, 東の経度 の 4 つの数")
    lat0, lon0, lat1, lon1 = b
    if not (-90 <= lat0 < lat1 <= 90 and -180 <= lon0 < lon1 <= 180):
        raise ValueError("範囲（bbox）の並びが違います：南 < 北、西 < 東")
    if (lat1 - lat0) > 0.25 or (lon1 - lon0) > 0.25:
        raise ValueError("範囲（bbox）が広すぎます（緯度経度 0.25° 以内）")
    return b


def geocode(address: str) -> tuple[float, float, float, float]:
    import urllib.parse
    import urllib.request

    url = "https://nominatim.openstreetmap.org/search?" + urllib.parse.urlencode(
        {"q": address, "format": "json", "limit": 1, "accept-language": "ja"}
    )
    req = urllib.request.Request(url, headers={"User-Agent": "plateau-recorder/1 (local app)"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            hits = json.loads(r.read())
    except OSError as e:
        raise ValueError(f"住所から範囲を引けません（{e}）。bbox を数で入れてください") from e
    if not hits:
        raise ValueError(f"住所が見つかりません: {address}")
    s_, n_, w_, e_ = (float(x) for x in hits[0]["boundingbox"])
    return _bbox_of([s_, w_, n_, e_])  # type: ignore[return-value]


def api_campus(root: Path, body: dict) -> dict:
    from . import site

    org = str(body.get("university") or body.get("org") or "").strip()
    area = str(body.get("campus_name") or body.get("area") or "").strip()
    if not org or not area:
        raise ValueError("場所・施設グループ名とエリア名の両方が要ります")
    raw = str(body.get("slug") or "").strip()
    slug = slug_of(raw) if raw else slug_of(area if slug_of(area) != "area" else org)
    if slug == "area":
        raise ValueError("英数字の短い ID（例 nagoya-station）を入れてください")
    p = root / "data" / "site" / f"{slug}.json"
    if p.exists():
        _select_campus(root, slug)
        return {"made": False, "campus": slug, "message": "既存のエリアを選択しました"}
    bbox = _bbox_of(body.get("bbox"))
    how = "bbox"
    if bbox is None and str(body.get("address") or "").strip():
        bbox, how = geocode(str(body["address"]).strip()), "住所（OSM Nominatim）"
    if bbox is None:
        raise ValueError("範囲（bbox）か住所のどちらかが要ります")
    path, made = site.campus_init(slug, org, area, bbox, data_site=root / "data" / "site")
    _select_campus(root, slug)
    return {"made": made, "campus": slug, "path": Path(path).relative_to(root).as_posix(),
            "bbox": list(bbox), "bbox_from": how,
            "message": f"エリア {slug} の土台を作りました（範囲は {how}）。次に「地図・PLATEAU を取得」を押してください"}


def api_campus_select(root: Path, body: dict) -> dict:
    c = str(body.get("campus") or "").strip()
    if not _ID_RE.match(c) or not (root / "data" / "site" / f"{c}.json").exists():
        raise ValueError(f"data/site/ に無いエリアです: {c}")
    _select_campus(root, c)
    return {"campus": c}


def api_site_build(root: Path, body: dict) -> dict:
    campus = str(body.get("campus") or "").strip() or _selected_campus(root)
    if not campus or not (root / "data" / "site" / f"{campus}.json").exists():
        raise ValueError("先にエリアを選んでください")
    cmd = _py_recorder() + ["site", "build", "--campus", campus]
    plateau_zip = str(body.get("plateau_zip") or "").strip()
    if plateau_zip:
        cmd += ["--plateau", plateau_zip]
    _select_campus(root, campus)
    return _start_cmd_job(root, "site_build", f"エリア取得（{campus}）", [("site build", cmd)])


def api_building_new(root: Path, body: dict) -> dict:
    bid = str(body.get("id") or "").strip()
    name = str(body.get("name") or "").strip() or bid
    if not bid or not _ID_RE.match(bid):
        raise ValueError("建物 ID は英数字とハイフン・下線だけ（例 city-hall）")
    from_site = bool(body.get("from_site", True))
    plateau_ids = str(body.get("plateau_ids") or "").strip()
    cmd = _py_recorder() + ["new", bid, name]
    if from_site:
        cmd.append("--from-site")
    if plateau_ids:
        cmd += ["--plateau-ids", plateau_ids]
    return _start_cmd_job(root, "new_building", f"新規建物の土台作成（{bid}）", [("recorder new", cmd)], building=bid)


# --- 写真・巻尺・個人情報マスク・仕分け確認 -----------------------------------------------------

def _safe_stem(name: str) -> tuple[str, str]:
    base = Path(str(name).replace("\\", "/")).name
    stem, ext = os.path.splitext(base)
    stem = re.sub(r"[^A-Za-z0-9._-]", "_", stem).strip("._")
    return (stem or "photo"), ext.lower()


def _folder_of(building: str, aliases: dict[str, str], root: Path) -> str | None:
    b = (building or "").strip()
    if b in aliases:
        return aliases[b]
    if b in set(aliases.values()):
        return b
    if _ID_RE.match(b) and (root / "data" / "buildings" / f"{b}.json").exists():
        return b
    return b if (_ID_RE.match(b) and not aliases) else None


def _place(data: bytes, dest: Path, stem: str, ext: str, taken_ids: set[str]) -> tuple[Path, bool]:
    digest = hashlib.sha256(data).hexdigest()
    i = 1
    while True:
        s = stem if i == 1 else f"{stem}_{i}"
        f = dest / f"{s}{ext}"
        if f.exists():
            if hashlib.sha256(f.read_bytes()).hexdigest() == digest:
                return f, True
        elif s not in taken_ids:
            f.write_bytes(data)
            return f, False
        i += 1


def api_photos(root: Path, files: list[tuple[str, bytes]], assignments: list[dict], day: str | None = None) -> dict:
    from . import photos, site
    from .ledger import lock as _ledger_lock

    day = day or time.strftime("%Y%m%d")
    campus = _selected_campus(root)
    aliases = photos.campus_aliases(campus) if campus else {}
    by_file: dict[str, dict] = {}
    for a in assignments:
        if isinstance(a, dict) and a.get("file"):
            by_file[Path(str(a["file"]).replace("\\", "/")).name] = a
    photo_root = root / photos.PHOTO_DIR
    index_path = root / photos.INDEX_PATH
    warnings: list[dict] = []
    placed: list[tuple[str, Path, dict]] = []

    with _photos_lock:
        idx = photos.load_index(index_path)
        taken = {str(p.get("id")) for p in idx.get("photos", [])}
        saved = reused = 0
        for name, data in files:
            stem, ext = _safe_stem(name)
            if ext not in _IMG_EXTS:
                warnings.append({"file": name, "warning": "写真の拡張子ではないためスキップしました"})
                continue
            a = by_file.get(Path(str(name).replace("\\", "/")).name)
            if not a or not str(a.get("building") or "").strip():
                warnings.append({"file": name, "warning": "建物の指定が無いためスキップしました"})
                continue
            folder = _folder_of(str(a["building"]), aliases, root)
            if folder is None:
                folder = UNSORTED
                warnings.append({"file": name, "warning": f"建物 ID に解決できないため {UNSORTED}/ に置きました"})
            dest = photo_root / day / folder
            dest.mkdir(parents=True, exist_ok=True)
            f, same = _place(data, dest, stem, ext, taken)
            taken.add(f.stem)
            reused += int(same)
            saved += int(not same)
            placed.append((folder, f, a))

        sdoc = _jload(root / site.DATA_SITE / f"{campus}.json") if campus else None
        added_total = 0
        for folder in sorted({p[0] for p in placed}):
            _idx, added = photos.import_photos(photo_root / day / folder, sdoc, index_path=index_path,
                                               root=photo_root, period=None)
            added_total += len(added)
            fix = [r for r in added if not r.get("period")]
            if fix:
                ids = {r["id"] for r in fix}
                with _ledger_lock("ledger", label="serve 撮影日時の無い写真"):
                    _idx = photos.load_index(index_path)
                    for r in _idx.get("photos", []):
                        if r["id"] in ids and not r.get("period"):
                            r["period"] = "during"
                            r["period_note"] = "EXIF に撮影日時が無く、アプリ投入日として記録"
                    photos.save_index(_idx, index_path)
            _last_folder[folder] = (photos.PHOTO_DIR / day / folder).as_posix()

        rows = [{"id": f.stem, "building": a.get("building"), "interior": False, "floor": None}
                for folder, f, a in placed if folder != UNSORTED]
        if rows:
            with _ledger_lock("ledger", label="serve 写真の振り分け"):
                res = photos.assign_photos(index_path, rows, campus=campus)
        else:
            res = {"assigned": 0, "warnings": [], "errors": [], "not_found": []}

    by_b: dict[str, int] = {}
    for folder, _f, _a in placed:
        by_b[folder] = by_b.get(folder, 0) + 1
    return {
        "received": len(files), "saved": saved, "reused": reused, "imported": added_total,
        "folder": (photos.PHOTO_DIR / day).as_posix(), "by_building": by_b,
        "buildings": sorted(b for b in by_b if b != UNSORTED),
        "ids": [f.stem for folder, f, _a in placed if folder != UNSORTED],
        "assign": res, "warnings": warnings,
    }


def api_tape(root: Path, files: list[tuple[str, bytes]], fields: dict[str, str], day: str | None = None) -> dict:
    from . import photos
    from .ledger import lock as _ledger_lock

    building = str(fields.get("building") or "").strip()
    face = str(fields.get("face") or "").strip() or None
    note = str(fields.get("note") or "").strip()[:500] or None
    if not building:
        raise ValueError("建物を指定してください")
    if not files:
        raise ValueError("巻尺の写真を選んでください")
    campus = _selected_campus(root)
    aliases = photos.campus_aliases(campus) if campus else {}
    bid = _folder_of(building, aliases, root)
    if bid is None:
        raise ValueError(f"建物 ID に直せません: {building}")
    if face is not None and not _ID_RE.match(face):
        raise ValueError(f"面の ID が不正です: {face}")
    rows = [{"file": name, "building": bid} for name, _ in files]
    res = api_photos(root, files, rows, day=day)
    with _photos_lock, _ledger_lock("ledger", label="serve 巻尺の写真"):
        mk = photos.mark_tape(root / photos.INDEX_PATH, res["ids"], bid, face=face, note=note, aliases=aliases)
    return {**res, "tape": {"building": bid, "face": face, "note": note, "marked": mk["marked"]}}


def api_photos_publish(root: Path, body: dict) -> dict:
    cmd = _py_recorder() + ["photos", "publish"]
    if body.get("full"):
        cmd.append("--full")
    return _start_cmd_job(root, "publish", "個人情報マスク公開版の生成", [("photos publish", cmd)], refresh_snapshot=True)


def api_confirm_get(root: Path, blds: list[str]) -> dict:
    from . import photos

    out: dict[str, dict] = {}
    for bid in blds:
        bp = root / "data" / "buildings" / f"{bid}.json"
        if not bp.exists():
            continue
        bdoc = _jload(bp)
        if not isinstance(bdoc, dict):
            continue
        doc = photos.write_to_confirm(bdoc, root=root)
        out[bid] = {
            "building": bid,
            "name": bdoc.get("name") or bid,
            "faces": [f.get("id") for f in (bdoc.get("faces") or []) if isinstance(f, dict) and f.get("id")],
            "items": doc.get("items") or [],
        }
    return {"buildings": out}


def api_confirm_post(root: Path, body: dict) -> dict:
    from . import photos
    from .ledger import lock as _ledger_lock

    pid = str(body.get("photo") or "").strip()
    if not pid:
        raise ValueError("photo が要ります")
    bid = str(body.get("building") or "").strip() or None
    face = str(body.get("face") or "").strip() or None
    faces = body.get("faces")
    if isinstance(faces, str):
        faces = [x.strip() for x in faces.split(",") if x.strip()]
    with _photos_lock, _ledger_lock("ledger", label=f"serve confirm {pid}"):
        res = photos.confirm_photo(root / photos.INDEX_PATH, pid, by="user", building=bid, face=face, faces=faces)
    return {"ok": True, "result": res}


# --- 12/1〜12/2 最新ツール API（すべり検査・4点PnP/増分SfM・撮り足し・正面化・LOD3・実測答え合わせ）---

def api_slip_get(root: Path, bid: str | None = None) -> dict:
    if bid:
        if not _ID_RE.match(bid):
            raise ValueError("建物 ID が不正です")
        doc = _jload(root / "out" / bid / "slip_check.json")
        return {"building": bid, "data": doc}
    bdir = root / "data" / "buildings"
    out = {}
    for p in (sorted(bdir.glob("*.json")) if bdir.is_dir() else []):
        d = _jload(root / "out" / p.stem / "slip_check.json")
        if d:
            out[p.stem] = d
    return {"buildings": out}


def api_tools_slip_check(root: Path, body: dict) -> dict:
    bid = str(body.get("building") or "").strip()
    if not bid or not _ID_RE.match(bid):
        raise ValueError("建物 ID を指定してください")
    bp = root / "data" / "buildings" / f"{bid}.json"
    if not bp.exists():
        raise ValueError(f"建物 JSON がありません: {bid}")
    apply_fix = bool(body.get("apply", False))
    photos_opt = body.get("photos")
    if isinstance(photos_opt, str):
        photos_opt = [x.strip() for x in photos_opt.split(",") if x.strip()] or None

    def run(add_log) -> dict:
        from . import registry as R_
        from . import schema, slip

        b = schema.load_building(bp)
        reg = R_.load_registry(root / R_.REGISTRY_PATH)
        add_log(f"すべり検査開始: {bid}（apply={apply_fix}）")
        rows = slip.check_registry(reg, b, photos=photos_opt, apply=apply_fix, log=add_log)
        if apply_fix:
            R_.save_registry(reg, root / R_.REGISTRY_PATH)
            add_log("台帳 data/photos/registry.json を更新しました")
        payload = {
            "building": bid,
            "checked_at": _now(),
            "applied": apply_fix,
            "rows": rows,
        }
        out_p = root / "out" / bid / "slip_check.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
        app_data.write_snapshots(root, compute_retake=False)
        return payload

    return _start_job("slip_check", f"すべり検査（{bid}{'・自動修正' if apply_fix else '・確認のみ'}）", run, building=bid)


def api_retake_get(root: Path, bid: str | None = None) -> dict:
    if bid:
        if not _ID_RE.match(bid):
            raise ValueError("建物 ID が不正です")
        doc = _jload(root / "out" / bid / f"retake_{bid}.json")
        return {"building": bid, "data": doc}
    return app_data.build_retake_bundle(root, compute_missing=False)


def api_tools_retake(root: Path, body: dict) -> dict:
    bid = str(body.get("building") or "").strip()
    if not bid or not _ID_RE.match(bid):
        raise ValueError("建物 ID を指定してください")
    with_images = bool(body.get("with_images", False))
    faces = body.get("faces")
    if isinstance(faces, str):
        faces = [x.strip() for x in faces.split(",") if x.strip()] or None

    def run(add_log) -> dict:
        from . import retake as RT

        add_log(f"撮り足し依頼を計算中: {bid}")
        res = RT.retake(bid, root=root, faces=faces, with_images=with_images)
        jp, mp = RT.write(res, root / "out" / bid)
        add_log(f"書き出しました: {jp.name} / {mp.name}（依頼 {len(res.get('requests') or [])} 件）")
        app_data.write_snapshots(root, compute_retake=False)
        return {"building": bid, "requests_count": len(res.get("requests") or []), "json": str(jp)}

    return _start_job("retake", f"撮り足し依頼の算出（{bid}）", run, building=bid)


def api_tools_sfm_lite(root: Path, body: dict) -> dict:
    """不規則な壁の位置合わせ：4 点 PnP（mode='pnp4'）または純 Python 増分 SfM（mode='sfm_lite'）。"""
    bid = str(body.get("building") or "").strip()
    mode = str(body.get("mode") or "sfm_lite").strip()
    face_id = str(body.get("face") or "").strip()
    if not bid or not _ID_RE.match(bid):
        raise ValueError("建物 ID を指定してください")
    bp = root / "data" / "buildings" / f"{bid}.json"
    if not bp.exists():
        raise ValueError(f"建物 JSON がありません: {bid}")

    if mode == "pnp4":
        picks_path = str(body.get("picks") or "").strip()
        if not picks_path:
            raise ValueError("4 点 PnP には picks JSON のパス（例 data/reports/<棟>/mejirushi/picks_*.json）が要ります")
        pp = (root / picks_path).resolve()
        if not str(pp).startswith(str(root.resolve())) or not pp.exists():
            raise ValueError(f"picks ファイルが見つかりません: {picks_path}")
        cmd = _py_recorder() + ["photos", "pnp", f"data/buildings/{bid}.json", "--picks", picks_path]
        if body.get("no_register"):
            cmd.append("--no-register")
        return _start_cmd_job(root, "pnp4", f"4 点 PnP 登録（{bid}）", [("photos pnp", cmd)], building=bid)

    if mode != "sfm_lite":
        raise ValueError(f"未知の mode: {mode}（sfm_lite か pnp4）")
    if not face_id or not _ID_RE.match(face_id):
        raise ValueError("基準にする面の ID（例 f6）を指定してください")

    picks_paths = body.get("picks_files") or []
    if isinstance(picks_paths, str):
        picks_paths = [x.strip() for x in picks_paths.split(",") if x.strip()]
    tape_scale = body.get("tape_scale")
    photos_opt = body.get("photos")
    if isinstance(photos_opt, str):
        photos_opt = [x.strip() for x in photos_opt.split(",") if x.strip()] or None

    def run(add_log) -> dict:
        from . import registry as R_
        from . import sfm_lite

        picks_docs: list[dict] = []
        search_paths = [root / p for p in picks_paths] if picks_paths else sorted(
            (root / "data" / "reports" / bid / "mejirushi").glob("picks_*.json")
        )
        for p in search_paths:
            d = _jload(p)
            if isinstance(d, dict) and d.get("photo") and d.get("picks"):
                picks_docs.append(d)
        if not picks_docs:
            raise ValueError(f"四隅・目印の picks JSON が見つかりません（data/reports/{bid}/mejirushi/picks_*.json）")
        add_log(f"増分 SfM 開始: {bid} / 面 {face_id}（picks {len(picks_docs)} 件）")
        reg = R_.load_registry(root / R_.REGISTRY_PATH)
        res = sfm_lite.register_sfm_lite(
            bp, picks_docs, reg, face_id=face_id, tape_scale=tape_scale, photos=photos_opt, log=add_log
        )
        if res.get("ok") and not body.get("dry_run"):
            R_.save_registry(reg, root / R_.REGISTRY_PATH)
            add_log(f"台帳に {len(res.get('added') or [])} 枚を登録しました")
        app_data.write_snapshots(root, compute_retake=False)
        return {
            "ok": bool(res.get("ok")),
            "added": len(res.get("added") or []),
            "failed": len(res.get("failed") or {}),
            "reason": res.get("reason"),
            "rms_m": (res.get("align") or {}).get("rms_m"),
        }

    return _start_job("sfm_lite", f"純 Python 増分 SfM 登録（{bid}・{face_id}）", run, building=bid)


def api_tools_facade(root: Path, body: dict) -> dict:
    bid = str(body.get("building") or "").strip()
    step = str(body.get("step") or "views").strip()
    if not bid or not _ID_RE.match(bid):
        raise ValueError("建物 ID を指定してください")
    if step not in ("views", "detect", "fuse", "refine", "compare", "public"):
        raise ValueError(f"対応していない facade 工程です: {step}")
    cmd = _py_recorder() + ["facade", step, bid]
    faces = str(body.get("faces") or "").strip()
    if faces:
        cmd += ["--faces", faces]
    return _start_cmd_job(root, f"facade_{step}", f"正面化・窓処理 facade {step}（{bid}）",
                          [(f"facade {step}", cmd)], building=bid)


def api_tools_lod3_build(root: Path, body: dict) -> dict:
    lods = body.get("lods") or ["3.0", "3.1", "3.2"]
    if isinstance(lods, str):
        lods = [x.strip() for x in lods.split(",") if x.strip()]
    lods = [x for x in lods if x in ("3.0", "3.1", "3.2", "3.3")] or ["3.0"]
    windows = str(body.get("windows") or "photos")
    if windows not in ("photos", "json"):
        windows = "photos"
    cmd_build = _py_recorder() + ["lod3", "build", "--windows", windows, "--lod", *lods]
    if body.get("wall_texture", True):
        cmd_build.append("--wall-texture")
    if body.get("roof_texture", True):
        cmd_build.append("--roof-texture")
    cmds: list[tuple[str, list[str]]] = [("LOD3 CityGML 書き出し", cmd_build)]
    if body.get("check", True):
        lod0 = lods[0].replace(".", "")
        gml_rel = f"out/lod3/dataset_lod{lod0}/udx/bldg/52365768_bldg_6697_op.gml"
        cmds.append(("XSD・立体閉じ検査", _py_recorder() + ["lod3", "check", gml_rel]))
    return _start_cmd_job(root, "lod3_build", f"LOD3 書き出し＆検査（{'/'.join(lods)}）", cmds)


# --- 実測・答え合わせ API -----------------------------------------------------------------------

def _truth_store_path(root: Path) -> Path:
    return root / "data" / "truth" / "app_measurements.json"


def api_truth_get(root: Path) -> dict:
    spec = app_data.build_truth_spec(root)
    saved = _jload(_truth_store_path(root)) or {}
    meas = saved.get("measurements") if isinstance(saved, dict) else {}
    if not isinstance(meas, dict):
        meas = {}
    ev = app_data.evaluate_truth(spec, meas)
    return {
        "spec": spec,
        "measurements": meas,
        "updated_at": saved.get("updated_at") if isinstance(saved, dict) else None,
        "evaluation": ev,
    }


def api_truth_post(root: Path, body: dict) -> dict:
    meas = body.get("measurements")
    if not isinstance(meas, dict):
        raise ValueError("measurements はオブジェクトで渡してください")
    spec = app_data.build_truth_spec(root)
    p = _truth_store_path(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {"updated_at": _now(), "building": spec.get("building"), "measurements": meas}
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    ev = app_data.evaluate_truth(spec, meas)
    return {"ok": True, "updated_at": payload["updated_at"], "evaluation": ev}


# --- AI 係（Claude Agent SDK）パイプライン API（API キーを入れれば即動作）-----------------------

def api_steps(root: Path) -> dict:
    from . import agents

    defs = agents.load_agent_defs(root / agents.DEFAULT_DIR)
    steps = []
    for st in agents.PIPELINE_STEPS:
        ag = agents.STEP_AGENT.get(st, st)
        d = defs.get(ag) or {}
        steps.append({
            "step": st,
            "agent": ag,
            "model": d.get("model") or ("code" if st in agents.CODE_STEPS else "opus"),
            "description": d.get("description") or "",
            "is_code": st in agents.CODE_STEPS,
        })
    extras = [
        {"agent": k, "model": v.get("model"), "description": v.get("description") or ""}
        for k, v in defs.items() if k in ("gaiheki", "hogo", "shinko")
    ]
    return {"steps": steps, "plateau_agents": extras, "api_key": bool(os.environ.get("ANTHROPIC_API_KEY"))}


def _pipeline_worker(root: Path, bid: str) -> None:
    from . import agents

    st = RUNS[bid]
    try:
        if st.get("mode") == "resume":
            kw = {"shinko": True} if st.get("shinko") else {}
            res = agents.resume_pipeline(
                bid, dry_run=st["dry_run"], cwd=root, max_usd=st.get("max_usd"),
                redo_from=st.get("redo_from"), decision_file=st.get("decision_file"), **kw,
            )
        elif st.get("mode") == "continue":
            res = agents.continue_pipeline(
                bid, st.get("photos_folder"), dry_run=st["dry_run"], cwd=root, max_usd=st.get("max_usd")
            )
        else:
            res = agents.run_pipeline(
                bid, st.get("photos_folder"), dry_run=st["dry_run"], cwd=root, max_usd=st.get("max_usd")
            )
        steps = [s.get("step") for s in res.get("steps", []) if isinstance(s, dict)]
        with _runs_lock:
            st["steps"] = steps
            st["last_step"] = steps[-1] if steps else None
            st["pipeline_record"] = res.get("record")
            if res.get("stopped_at") or res.get("stopped_early"):
                st["state"] = "stopped"
                st["stopped_at"] = res.get("stopped_at") or st["last_step"]
            else:
                st["state"] = "done"
            for k in ("stopped", "spent_usd", "pending_events"):
                if k in res:
                    st[k] = res[k]
    except (Exception, SystemExit) as e:  # noqa: BLE001
        with _runs_lock:
            st["state"] = "error"
            st["error"] = f"{type(e).__name__}: {e}"
        log(f"pipeline {bid} エラー: {st['error']}")
    finally:
        with _runs_lock:
            st["finished_at"] = _now()
        try:
            app_data.write_snapshots(root, compute_retake=False)
        except Exception:  # noqa: BLE001
            pass


def api_start(root: Path, body: dict) -> dict:
    from . import agents

    blds = body.get("buildings") or []
    if isinstance(blds, str):
        blds = [blds]
    blds = list(dict.fromkeys(str(b).strip() for b in blds if str(b).strip()))
    if not blds:
        raise ValueError("対象の建物を 1 つ以上選んでください")
    bad = [b for b in blds if not _ID_RE.match(b) or b == UNSORTED]
    if bad:
        raise ValueError(f"不正な建物 ID: {bad}")

    has_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
    dry = bool(body.get("dry_run")) or not has_key
    max_usd = body.get("max_usd")
    max_usd = agents.DEFAULT_MAX_USD if max_usd in (None, "") else float(max_usd)
    if max_usd < 0:
        raise ValueError("max_usd は 0 以上にしてください")
    max_usd = max_usd or None

    with _runs_lock:
        busy = [b for b in blds if (RUNS.get(b) or {}).get("state") == "running"]
        if busy:
            raise Busy(busy)
        started = []
        for b in blds:
            mode = "continue" if (root / "data" / "buildings" / f"{b}.json").exists() else "new"
            RUNS[b] = {
                "building": b, "state": "running", "started_at": _now(), "finished_at": None,
                "dry_run": dry, "mode": mode, "max_usd": max_usd,
                "photos_folder": _last_folder.get(b), "steps": [], "last_step": None,
                "stopped_at": None, "error": None,
            }
            started.append(b)
    for b in started:
        threading.Thread(target=_pipeline_worker, args=(root, b), name=f"pipeline-{b}", daemon=True).start()
    out = {"started": started, "dry_run": dry, "modes": {b: RUNS[b]["mode"] for b in started}, "max_usd": max_usd}
    if not has_key:
        out["note"] = "ANTHROPIC_API_KEY が未設定のため dry-run（手順確認）で起動しました。環境変数にキーを入れればそのまま AI 係が動きます。"
    return out


def api_resume(root: Path, body: dict) -> dict:
    from . import agents

    bid = str(body.get("building") or "").strip()
    if not bid or not _ID_RE.match(bid):
        raise ValueError("building が要ります")
    has_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
    dry = bool(body.get("dry_run")) or not has_key
    state = agents.load_state(bid, root)
    if not isinstance(state, dict):
        raise Refused("no_state", f"{bid} の中断記録（pipeline_state.json）がありません")
    with _runs_lock:
        if (RUNS.get(bid) or {}).get("state") == "running":
            raise Busy([bid])
        RUNS[bid] = {
            "building": bid, "state": "running", "started_at": _now(), "finished_at": None,
            "dry_run": dry, "mode": "resume", "max_usd": body.get("max_usd"),
            "shinko": bool(body.get("shinko")), "redo_from": body.get("redo_from"),
            "decision_file": body.get("decision_file"), "steps": [], "last_step": None,
            "stopped_at": None, "error": None,
        }
    threading.Thread(target=_pipeline_worker, args=(root, bid), name=f"resume-{bid}", daemon=True).start()
    return {"started": True, "building": bid, "dry_run": dry, "shinko": bool(body.get("shinko"))}


def api_review(root: Path, body: dict) -> dict:
    from . import agents

    bid = str(body.get("building") or "").strip()
    verdict = str(body.get("verdict") or "").strip()
    n = int(body.get("n") or 1)
    note = str(body.get("note") or "").strip()
    if not bid or verdict not in ("approve", "revoke"):
        raise ValueError("building と verdict（approve / revoke）が要ります")
    res = agents.review_decision(bid, n, verdict, note=note, cwd=root)
    return {"ok": True, "result": res}


def api_progress(root: Path, blds: list[str]) -> dict:
    from . import agents

    out: dict[str, dict] = {}
    with _runs_lock:
        runs_copy = {k: dict(v) for k, v in RUNS.items()}
        jobs_copy = [_job_public(j) for j in reversed(list(JOBS.values()))][:15]
    for bid in blds:
        st = agents.load_state(bid, root)
        out[bid] = {
            "building": bid,
            "run": runs_copy.get(bid),
            "pipeline_state": st if isinstance(st, dict) else None,
        }
    return {"buildings": out, "jobs": jobs_copy, "api_key": bool(os.environ.get("ANTHROPIC_API_KEY"))}


def api_pipeline(root: Path, bid: str) -> dict:
    from . import agents

    if not bid or not _ID_RE.match(bid):
        raise ValueError("building が要ります")
    state = agents.load_state(bid, root)
    rec_files = sorted((root / "out" / bid).glob("pipeline_*.json")) if (root / "out" / bid).is_dir() else []
    latest = _jload(rec_files[-1]) if rec_files else None
    with _runs_lock:
        run = dict(RUNS[bid]) if bid in RUNS else None
    return {"building": bid, "run": run, "state": state, "latest_record": latest}


def api_decision(root: Path, rel: str) -> dict:
    rel = rel.strip().lstrip("/")
    p = (root / rel).resolve()
    rep_root = (root / "data" / "reports").resolve()
    if not str(p).startswith(str(rep_root)) or not p.is_file():
        raise ValueError("指定された決定ファイルは読めません")
    return {"file": rel, "text": p.read_text(encoding="utf-8", errors="replace")}


# --- multipart パーサ ---------------------------------------------------------------------------

def parse_multipart(content_type: str, body: bytes) -> tuple[list[tuple[str, bytes]], dict[str, str]]:
    if "multipart/form-data" not in content_type.lower():
        raise ValueError("multipart/form-data が必要です")
    raw = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8") + body
    msg = BytesParser(policy=policy.default).parsebytes(raw)
    files: list[tuple[str, bytes]] = []
    fields: dict[str, str] = {}
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        fname = part.get_filename()
        payload = part.get_payload(decode=True) or b""
        if fname:
            files.append((fname, payload))
        elif name:
            fields[str(name)] = payload.decode("utf-8", errors="replace")
    return files, fields


# --- HTTP ハンドラ ------------------------------------------------------------------------------

class Handler(SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    @property
    def root(self) -> Path:
        return self.server.root  # type: ignore[attr-defined]

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def _json(self, code: int, obj: dict) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _body(self) -> bytes:
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_BODY:
            raise ValueError("送信サイズが大きすぎます")
        return self.rfile.read(n) if n > 0 else b""

    def _guard(self, fn) -> None:
        try:
            fn()
        except Busy as e:
            self._json(HTTPStatus.CONFLICT, {"error": f"すでに実行中です: {e.args[0]}", "busy": e.args[0]})
        except Refused as e:
            self._json(HTTPStatus.CONFLICT, {"error": e.args[1], "code": e.args[0]})
        except ValueError as e:
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(e)})
        except Exception as e:  # noqa: BLE001
            log("API 例外:\n" + traceback.format_exc())
            self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"{type(e).__name__}: {e}"})

    def translate_path(self, path: str) -> str:
        clean = unquote(urlsplit(path).path).lstrip("/")
        if clean == "" or clean == "index.html":
            return str(self.root / "viewer" / "hub.html")
        if not any(clean.startswith(p) for p in STATIC_PREFIXES):
            return str(self.root / "__forbidden__")
        target = (self.root / clean).resolve()
        if not str(target).startswith(str(self.root.resolve())):
            return str(self.root / "__forbidden__")
        return str(target)

    def do_GET(self) -> None:  # noqa: N802
        u = urlsplit(self.path)
        if u.path == "/":
            self.send_response(HTTPStatus.FOUND)
            self.send_header("Location", "/viewer/hub.html")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if u.path == "/api/download/gml":
            return self._guard(self._download_gml)
        if u.path.startswith("/api/"):
            return self._guard(self._api_get)
        super().do_GET()

    def _download_gml(self) -> None:
        q = parse_qs(urlsplit(self.path).query)
        lod = (q.get("lod") or ["30"])[0].strip()
        if lod not in ("30", "31", "32"):
            raise ValueError("lod は 30 / 31 / 32 のいずれか")
        gmls = app_data._find_gml_files(self.root)
        info = gmls.get(lod)
        if not info:
            raise ValueError(f"LOD3.{lod[1]} の CityGML がまだ書き出されていません")
        p = self.root / info["path"]
        raw = p.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/gml+xml; charset=utf-8")
        self.send_header("Content-Disposition", f'attachment; filename="plateau_lod{lod}_{p.name}"')
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _api_get(self) -> None:
        u = urlsplit(self.path)
        q = parse_qs(u.query)
        if u.path == "/api/status":
            return self._json(200, api_status(self.root))
        if u.path == "/api/overview":
            return self._json(200, api_overview(self.root))
        if u.path == "/api/jobs":
            return self._json(200, api_jobs())
        if u.path == "/api/retake":
            bid = (q.get("building") or [""])[0].strip() or None
            return self._json(200, api_retake_get(self.root, bid))
        if u.path == "/api/slip":
            bid = (q.get("building") or [""])[0].strip() or None
            return self._json(200, api_slip_get(self.root, bid))
        if u.path == "/api/truth":
            return self._json(200, api_truth_get(self.root))
        if u.path == "/api/confirm":
            raw = (q.get("buildings") or [""])[0]
            blds = [x.strip() for x in raw.split(",") if x.strip()]
            if not blds:
                blds = [b["id"] for b in app_data.build_overview(self.root)["buildings"]]
            return self._json(200, api_confirm_get(self.root, blds))
        if u.path == "/api/steps":
            return self._json(200, api_steps(self.root))
        if u.path == "/api/progress":
            raw = (q.get("buildings") or [""])[0]
            blds = [x.strip() for x in raw.split(",") if x.strip()]
            if not blds:
                blds = [b["id"] for b in app_data.build_overview(self.root)["buildings"]]
            return self._json(200, api_progress(self.root, blds))
        if u.path == "/api/pipeline":
            return self._json(200, api_pipeline(self.root, (q.get("building") or [""])[0].strip()))
        if u.path == "/api/decision":
            return self._json(200, api_decision(self.root, (q.get("file") or [""])[0]))
        return self._json(404, {"error": "知らない API", "path": u.path})

    def do_POST(self) -> None:  # noqa: N802
        self._guard(self._api_post)

    def _api_post(self) -> None:
        u = urlsplit(self.path)
        if u.path == "/api/photos":
            files, fields = parse_multipart(self.headers.get("Content-Type") or "", self._body())
            assignments = json.loads(fields.get("assignments") or "[]")
            if not isinstance(assignments, list):
                raise ValueError("assignments は配列 JSON")
            return self._json(200, api_photos(self.root, files, assignments))
        if u.path == "/api/tape":
            files, fields = parse_multipart(self.headers.get("Content-Type") or "", self._body())
            return self._json(200, api_tape(self.root, files, fields))
        body = json.loads(self._body() or b"{}")
        if not isinstance(body, dict):
            raise ValueError("本文は JSON オブジェクト")
        routes = {
            "/api/campus": api_campus,
            "/api/campus/select": api_campus_select,
            "/api/site/build": api_site_build,
            "/api/building/new": api_building_new,
            "/api/photos/publish": api_photos_publish,
            "/api/confirm": api_confirm_post,
            "/api/truth": api_truth_post,
            "/api/tools/slip-check": api_tools_slip_check,
            "/api/tools/retake": api_tools_retake,
            "/api/tools/sfm-lite": api_tools_sfm_lite,
            "/api/tools/facade": api_tools_facade,
            "/api/tools/lod3-build": api_tools_lod3_build,
            "/api/start": api_start,
            "/api/resume": api_resume,
            "/api/review": api_review,
        }
        if u.path == "/api/snapshot":
            w = app_data.write_snapshots(self.root, compute_retake=bool(body.get("compute_retake")))
            return self._json(200, {"ok": True, "files": {k: str(v) for k, v in w.items()}})
        fn = routes.get(u.path)
        if fn is None:
            return self._json(404, {"error": "知らない API", "path": u.path})
        return self._json(200, fn(self.root, body))


def make_server(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, root: Path | None = None) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer((host, port), Handler)
    srv.daemon_threads = True
    srv.root = Path(root or Path.cwd()).resolve()  # type: ignore[attr-defined]
    return srv


def add_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"ポート（既定 {DEFAULT_PORT}）")
    p.add_argument("--host", default=DEFAULT_HOST, help="待ち受けホスト（既定 127.0.0.1）")
    p.add_argument("--campus", default=None, help="最初に選択するエリア（data/site/<campus>.json）")
    p.add_argument("--open", action="store_true", help="起動時にブラウザを開く")


def run_cli(a: argparse.Namespace) -> int:
    root = Path.cwd().resolve()
    if not (root / "viewer" / "hub.html").exists():
        print(f"viewer/hub.html がありません。リポジトリ直下で起動してください（今: {root}）")
        return 2
    if getattr(a, "campus", None):
        if not (root / "data" / "site" / f"{a.campus}.json").exists():
            print(f"data/site/{a.campus}.json がありません")
            return 2
        _select_campus(root, a.campus)
    # 起動時に最新のスナップショットも同期しておく
    try:
        app_data.write_snapshots(root, compute_retake=False)
    except Exception as e:  # noqa: BLE001
        log(f"スナップショット初期生成をスキップ: {e}")
    srv = make_server(a.host, a.port, root)
    host_disp = "localhost" if a.host in ("127.0.0.1", "0.0.0.0") else a.host
    url = f"http://{host_disp}:{srv.server_address[1]}/viewer/hub.html"
    log(
        f"PLATEAU Recorder アプリ起動: {url} "
        f"（API キー: {'あり' if os.environ.get('ANTHROPIC_API_KEY') else 'なし＝コード処理＋AI dry-run'}）"
    )
    if getattr(a, "open", False):
        import webbrowser
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        log("停止します")
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":  # pragma: no cover
    ap = argparse.ArgumentParser(prog="recorder serve")
    add_args(ap)
    sys.exit(run_cli(ap.parse_args()))

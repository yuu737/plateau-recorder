"""data/attributes.json の引用を、今のページの原文と照合して verified を書く。

  .venv/Scripts/python -I -X utf8 scripts/verify_attributes.py [--save DIR]

値ごとに次を確かめる（どちらもコード。AI は使わない）：
  1. 引用（quote）が、出どころのページ（url）の原文にある（scripts/verify_quote.py と同じ照合。空白と全角・半角の違いは除く）。
  2. year_heading がある値（建築年）は、引用の行から上へたどって最初に出る「年だけの行」（2002／1986年（昭和61年）など）が
     その年である。年表の別の年の行を引いていないかを見る。
両方通った値だけ verified.ok = true。書き出し（recorder lod3 build）は ok の値だけを CityGML に書く。

終了コード：0＝全部 ok、1＝ok でない値がある、2＝ページを取れなかった。
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import verify_quote as VQ  # noqa: E402

ATTR = ROOT / "data" / "attributes.json"
YEAR_LINE = re.compile(r"^\s*((?:18|19|20)\d\d)\s*(?:年.*)?$")


def year_heading_before(text: str, quote: str) -> str | None:
    """原文で、引用のある行から上へたどって最初の「年だけの行」の年。見つからなければ None。"""
    lines = text.splitlines()
    q = VQ.norm(quote)
    hit = next((i for i, ln in enumerate(lines) if q and q in VQ.norm(ln)), None)
    if hit is None:
        return None
    for i in range(hit, -1, -1):
        m = YEAR_LINE.match(unicodedata_nfkc(lines[i]))
        if m:
            return m.group(1)
    return None


def unicodedata_nfkc(s: str) -> str:
    import unicodedata
    return unicodedata.normalize("NFKC", s)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--save", help="取ってきた本文を保存するフォルダ（verify_quote.py と同じ形）")
    a = ap.parse_args(argv)
    doc = json.loads(ATTR.read_text(encoding="utf-8"))
    pages: dict[str, tuple[str, str]] = {}
    bad = unreachable = 0
    for bid, attrs in doc["buildings"].items():
        for key, m in attrs.items():
            url, quote = m.get("url"), m.get("quote")
            if not url or not quote:
                continue
            if url not in pages:
                try:
                    status, body, ctype = VQ.fetch(url)
                    text, _kind, _enc = VQ.to_text(body, ctype)
                    pages[url] = (text, hashlib.sha256(body).hexdigest())
                    if a.save:
                        d = Path(a.save)
                        d.mkdir(parents=True, exist_ok=True)
                        (d / (hashlib.sha256(url.encode()).hexdigest()[:12] + ".txt")).write_bytes(
                            f"url: {url}\nfetched: {dt.datetime.now().isoformat(timespec='seconds')}\nsha256: {pages[url][1]}\n---\n{text}".encode("utf-8"))
                except Exception as e:  # noqa: BLE001  ページが取れない時は ok にしない
                    pages[url] = ("", "")
                    unreachable += 1
                    print(f"取れない: {url}（{e}）", file=sys.stderr)
            text, sha = pages[url]
            found = bool(text) and VQ.check(VQ.norm(text), quote)["found"]
            ver = {"found": found, "checked_at": dt.datetime.now().isoformat(timespec="seconds"), "page_sha256": sha}
            ok = found
            if m.get("year_heading"):
                yh = year_heading_before(text, quote) if text else None
                ver["year_heading_found"] = yh
                ok = ok and yh == str(m["year_heading"]) and str(m.get("value")) == str(m["year_heading"])
            ver["ok"] = ok
            m["verified"] = ver
            bad += not ok
            print(f"{'ok ' if ok else 'NG '} {bid}.{key} = {m.get('value')}｜引用「{quote}」{'あり' if found else '無し'}"
                  + (f"｜年の見出し {ver.get('year_heading_found')}" if m.get("year_heading") else ""))
    ATTR.write_bytes((json.dumps(doc, ensure_ascii=False, indent=1) + "\n").encode("utf-8"))
    return 2 if unreachable else (1 if bad else 0)


if __name__ == "__main__":
    raise SystemExit(main())

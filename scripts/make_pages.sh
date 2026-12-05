#!/usr/bin/env bash
# GitHub Pages（gh-pages ブランチ）に置く表示画面を、書き出し済みの out/ から写す。
# 使い方: bash scripts/make_pages.sh [写し先]（既定は ../plateau-recorder_pages）
# 写すのは表示画面（viewer/）と、表示に要る生成物だけ（CityGML・質感・根拠の写真の切り抜き・3D Tiles）。
# 元の写真・棟 JSON・作業の記録は写さない。切り抜きと質感は塗りつぶし済みの公開版の写真から作った物。
set -euo pipefail
cd "$(dirname "$0")/.."
DEST="${1:-../plateau-recorder_pages}"
mkdir -p "$DEST"
# 前回の写しを消す（.git は残す）
find "$DEST" -mindepth 1 -maxdepth 1 ! -name .git -exec rm -rf {} +

mkdir -p "$DEST/viewer" "$DEST/out/lod3" "$DEST/out/lod3_converted" "$DEST/out/app"
# アプリ用静的スナップショット（out/app/*.json）を最新化してから写す
if [ -x .venv/Scripts/python.exe ]; then
  .venv/Scripts/python.exe -I -X utf8 -m recorder app snapshot
elif command -v python3 >/dev/null 2>&1; then
  python3 -I -X utf8 -m recorder app snapshot
fi
cp viewer/app.css viewer/app.js viewer/hub.html viewer/studio.html viewer/truth.html viewer/progress.html viewer/index.html viewer/tiles.html "$DEST/viewer/"
if [ -d out/app ]; then
  cp -r out/app/. "$DEST/out/app/"
fi
for d in dataset_lod30 dataset_lod31 dataset_lod32; do
  cp -r "out/lod3/$d" "$DEST/out/lod3/"
done
cp out/lod3/thumbs.json "$DEST/out/lod3/"
cp -r out/lod3/thumbs "$DEST/out/lod3/"
cp -r out/lod3_converted/3dtiles "$DEST/out/lod3_converted/"
# 作る流れの画面（viewer/flow.html）と、そのデータ（scripts/make_flow_data.py の出力。画像は公開版の写真から作った物だけ）
if [ -d out/flow ]; then
  cp viewer/flow.html "$DEST/viewer/"
  mkdir -p "$DEST/out/flow"
  cp -r out/flow/. "$DEST/out/flow/"
fi
touch "$DEST/.nojekyll"

cat > "$DEST/index.html" <<'HTML'
<!doctype html>
<html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PLATEAU Recorder</title>
<meta http-equiv="refresh" content="0; url=viewer/hub.html">
</head><body><p><a href="viewer/hub.html">PLATEAU Recorder の入口へ</a> / <a href="viewer/index.html?lod=30">LOD3 ビューアへ</a></p></body></html>
HTML

# 応募フォームの文では URL の直後に全角の「）」が続き、メールの自動リンクが表示画面とコードの 2 つの URL を
# 1 本のリンクにする。そうして壊れた URL で来た人に、404 で両方を選ばせる（中身は scripts/pages_404.html）
cp scripts/pages_404.html "$DEST/404.html"

cat > "$DEST/README.md" <<'MD'
# PLATEAU Recorder（表示画面）

https://github.com/yuu737/plateau-recorder の表示画面です。中身は `bash scripts/make_pages.sh` で書き出し済みの生成物から写した物です。

- 表示画面：`viewer/index.html?lod=30|31|32`、3D Tiles（PLATEAU 公式の変換ツール nusamai で変換）：`viewer/tiles.html`
- CityGML の建物は「3D 都市モデル（Project PLATEAU）名古屋市」（国土交通省）を引き継いで LOD を足した物です。屋根の質感は国土地理院「全国最新写真（シームレス）」。
- 写真の切り抜き・壁の質感は、名城大学（広報部門）の許可を得て公開している写真の公開版（掲示物・人名・電話番号・顔・ナンバーを塗りつぶし済み）から作りました。
- コードは MIT License、写真と生成物の条件は本体のリポジトリの `LICENSE-DATA.md` に従います。
MD
du -sh "$DEST"

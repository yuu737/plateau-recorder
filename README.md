# PLATEAU Recorder

スマホの写真と巻尺から、PLATEAU の仕様どおりの建築物 LOD3（CityGML 2.0＋i-UR 3.1）を作り、窓 1 枚ずつに「どこまで信じてよいか」と根拠の写真を付ける道具です。PLATEAU AWARD 2026 の応募作品です。

**デモ（表示画面）**：https://yuu737.github.io/plateau-recorder/
**90 秒紹介動画**：[`docs/demo/PLATEAU_Recorder_demo_90s.mp4`](docs/demo/PLATEAU_Recorder_demo_90s.mp4) ／ **発表・技術資料（PDF）**：[`docs/demo/PLATEAU_Recorder_slides_v6.pdf`](docs/demo/PLATEAU_Recorder_slides_v6.pdf)
窓を押すと、等級・確かさ（1σ）・出どころ・根拠の写真の切り抜きが出ます。「見た目」に切り替えると写真の質感、LOD は 2・3.0・3.1・3.2 を切り替えられます。

| | 中身 |
|---|---|
| 対象 | 名城大学 天白キャンパスの 4 棟（本部棟・附属図書館・タワー75・共通講義棟南） |
| 入力 | 自分で撮ったスマホの写真（公開版 407 枚）、巻尺、PLATEAU 名古屋市の建物（LOD0・LOD1・属性） |
| 出力 | 区画 52365768 の CityGML。LOD0・LOD1 と属性は PLATEAU のまま引き継ぎ、LOD2 と LOD3.0／3.1／3.2 を足す（`out/lod3/dataset_lod30`・`_lod31`・`_lod32`） |
| 検査 | i-UR 3.1 の XSD 検査に合格。4 棟とも立体が閉じている。PLATEAU 公式の変換ツール（nusamai 0.1.14）で 3D Tiles に変換できる |
| 窓の確かさ | 4 棟の窓 543 枚のうち、地図情報レベル 500 相当 11%、1000 以内 23%、2500 以内 38%。本部棟（118 枚）は 47%・84%・100%（LOD3.0。表示画面の「窓の確かさ」と同じ集計） |

## 何をしているか

1. **写真は貼り合わせず、1 枚ずつ測る。** 写真を 1 枚ずつ壁の面に正面化し、窓の縁を写真ごとに拾って、写真どうしで突き合わせます。写真どうしの食い違いと目印の寸法誤差を合わせて確かさ（1σ）にします（`recorder/facade.py`・`regsigma.py`）。
2. **縮尺は巻尺からつなぐ。** 巻尺で 1 回測れる物（タイル、柱型の幅、ドア幅など）を物差しにして、柱間・窓へ縮尺をつなぎます（`recorder measure tape|span|chain`）。
3. **等間隔でない壁（繰り返しなし）にも対応。** 柱の間隔に頼らない **四隅 4 点合わせ（PnP）＋鎖**（`recorder/registry.py`）と **純 Python の増分 SfM＋四隅／巻尺 1 か所合わせ**（`recorder/sfm_lite.py`）の 2 通りを実装し、不規則壁 3 棟（E・F・G）で比較検証しています（`docs/design/実験C_結果_続報_12-01.md`）。
4. **抜け漏れ・すべりを隠さず検出する。** 繰り返し壁の柱ずれを防ぐすべり検査（`recorder/slip.py`）、輪郭が合わない建物を偽の窓のまま出さない登録段階での停止、AI 読み係との照合による撮り足し依頼（`recorder/retake.py`）を備えています。
5. **値ごとに根拠を持ち、PLATEAU に戻せる形で書く。** 窓・扉・壁の値ごとに、σ、公共測量の地図情報レベル（500／1000／2500）での等級、出どころ（PLATEAU のデータ品質のコード 801／802／000 に対応）、根拠の写真と範囲を持ちます。元の PLATEAU の建物を引き継ぎ、多角形・斜めの段差・彫り込みなどを含めて閉じた立体として CityGML 2.0＋i-UR 3.1 を書き出します（`recorder/lod3/`）。
6. **見た目は遮蔽除去テクスチャで。** 壁・窓・扉は公開版の写真から複数枚の中央値合成で木や車を消した質感、屋根は国土地理院の航空写真です。質感は見た目だけに使い、寸法の根拠にはしません（`recorder/lod3/wall_texture.py`・`atlas.py`）。
7. **ローカル Web アプリ（7 画面）で一気通貫。** `recorder serve`（Windows は `start_app.bat`）で、写真投入・すべり検査・増分 SfM・LOD3 書き出し・撮り足し・地上からの実測答え合わせ（`viewer/truth.html`）までブラウザから操作できます。

## Claude（AI）と決定論コードの役割分担

- **外壁の読み係**（`.claude/agents/gaiheki.md`）：窓はくり返すので、写真の位置合わせが柱何本分かずれても検出器は気づけません。読み係は垂れ幕などを手がかりにずれた写真を見つけて外し、外装材や扉の位置を読みます（`docs/実験_外壁の読み係_Sonnet対Opus_11-17.md`）。
- **保護係**（`.claude/agents/hogo.md`）：公開版の写真で、掲示物・人名・電話番号・顔・ナンバーの位置を指します。塗りつぶしはコード（`recorder/privacy.py`）が行います。
- **位置・寸法・誤差（1σ）・CityGML 書き出しはすべて決定論の Python コード**が行います（窓検出の Grounding DINO はローカル実行）。
- **建築年・名称の補完**：公開資料の原文照合（`scripts/verify_quote.py`）を通過した建築年（`bldg:yearOfConstruction`）と名称（`gml:name`）は、根拠・引用とともに CityGML へ書き出す処理を実装済みです（`recorder/lod3/build.py`）。構造種別は試行段階（`docs/試行_構造と名称_11-19.md`）です。

## 動かし方（作者の環境）

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]" opencv-python-headless shapely pyproj requests
# LOD2・LOD3.0〜3.2 の書き出し（質感つき）
.venv/Scripts/python -I -X utf8 -m recorder lod3 build --windows photos --lod 3.0 3.1 3.2 --wall-texture --roof-texture
# ローカル Web アプリの起動（入口・写真投入・すべり検査・増分 SfM・LOD3 書き出し・撮り足し・実測答え合わせ）
.venv/Scripts/python -I -X utf8 -m recorder serve --port 8767 --open
# Windows は start_app.bat のダブルクリックでも起動できます（ANTHROPIC_API_KEY を設定すると AI 係も自動実行可能）
# GitHub Pages 等の静的公開向けスナップショット（out/app/*.json）の更新
.venv/Scripts/python -I -X utf8 -m recorder app snapshot
# 表示画面（静的配信のみ）
python -m http.server 8771   # http://localhost:8771/viewer/hub.html または viewer/index.html?lod=30
# テスト
.venv/Scripts/python -X utf8 -m pytest -q -m "not blender and not browser and not gpu"
```

元の写真はリポジトリに入れていません（公開版だけ）。書き出しの手順は作者の環境で確かめた物で、まっさらな環境で公開版の写真から作り直せるかは確かめていません。PLATEAU 公式の変換ツールでの確認は `scripts/check_plateau_converter.sh` と `docs/確認_PLATEAU変換ツール_11-17.md` にあります。

## 正直な限界

- 申告した σ が当たっているかの答え合わせは、国の公式 LOD3（港区 4 棟）の模擬写真によるブラインド検証（純度 94.9%・縁ずれ中央値 13.0 cm・2σ 内 100%）と、不規則壁 3 棟（E・F・G）での A/B 比較までは完了していますが、**実物の建物（名城大学）での巻尺・レーザー距離計による独立計測はまだ**です（実測シート `viewer/truth.html` を用意済み）。
- 名城大学 4 棟で写真から拾った窓にそのまま置き換えたのは本部棟の正面（f6）だけです。ほかの面は 11/17 時点の目視ゲート（`data/window_source.json`）で棟記録の窓を残し、写真は検算に使いました。
- タワー75（高さ約 72 m）の縦に連なる細いスリット窓はゼロショット検出器で取れておらず、地上からの急な見上げ角による解像度劣化・視差ズレも重なるため、等級が 2500 に届かない窓の多くはタワー75 です。
- 公式の変換ツール（nusamai）で 3D Tiles にすると、窓・壁ごとの属性は建物にまとまって消えます（元データの CityGML と専用 Three.js ビューアを併用）。
- 実物対象は 4 棟だけです。

## 今後の課題（これから取り組む案）

- **自由ポリゴンとの CityGML ハイブリッド統合**：骨格・壁・窓・扉（建物本体）は数値設計図で意味と 1σ を保ちつつ、複雑な装飾や曲面パーツだけをフォトグラメトリやスマホ LiDAR の自由ポリゴンとして付属物（`BuildingInstallation`）へ差し込む構成（寺社仏閣など全体が自由造形の建物はポリゴン手法に任せる）。
- **不規則な壁の自動切り替えと凹凸壁対策**：現状はアプリから手動選択している四隅 4 点合わせ（A）と増分 SfM（B）の自動切り替えと、E 棟で見えた深い凹凸壁での基準面ずれ対策。
- **窓・扉検出器の強化**：細い縦窓や腰壁・影への誤反応を減らす建築向け検出モデルの導入と、名城大の他面への全面適用。
- **ローカル AI への切り替え対応**：窓検出（Grounding DINO）はすでにローカル実行だが、AI 係（読み係・保護係）は現状 Claude API 実装のため、手元 PC のローカル AI でも動かせる接続先を追加予定。

## データと出典・ライセンス

- **コード**：MIT License（[`LICENSE`](LICENSE)）。
- **写真・棟 JSON・生成物**：MIT ではありません。[`LICENSE-DATA.md`](LICENSE-DATA.md) の条件に従ってください。
- **自分で撮った写真**：名城大学（広報部門）の許可（2026-11-04）を得て公開しています。元の写真は入れず、縮小した公開版だけを入れています。掲示物・人名・電話番号・顔・ナンバーは灰色の箱で塗りつぶしています（記録は `data/reference/index.json`）。研究・研究室が分かる写真は公開していません。
- **3D 都市モデル（Project PLATEAU）名古屋市**（国土交通省）：建物の足元・高さ・属性。LOD0・LOD1 と属性はそのまま引き継いでいます。
- **国土地理院**：屋根の質感に「全国最新写真（シームレス）」を使っています（出典：国土地理院）。
- **OpenStreetMap**：© OpenStreetMap contributors（ODbL 1.0）。

前作 campus-recorder（Built with Claude: Japan 2026、https://github.com/yuu737/campus-recorder ）をもとに、PLATEAU 向けに作り直しました。歩く画面・Blender の模型などは外し、代わりに **写真を貼り合わせず 1 枚ずつ測って 1σ を出す計測・すべり検査・不規則壁向けの増分 SfM・撮り足し依頼・CityGML（XSD 合格）書き出しと建築年補完** を新たに開発しています（`docs/設計_PLATEAU版.md`）。

/* PLATEAU Recorder 共通ナビ＆API/静的フォールバックヘルパー */
window.PRApp = (() => {
  const NAV_ITEMS = [
    { id: "hub", href: "hub.html", label: "入口" },
    { id: "studio", href: "studio.html", label: "つくる・なおす" },
    { id: "viewer", href: "index.html?lod=30", label: "LOD3 ビューア" },
    { id: "truth", href: "truth.html", label: "実測・答え合わせ" },
    { id: "progress", href: "progress.html", label: "実行状況" },
    { id: "flow", href: "flow.html", label: "出来るまで" },
    { id: "tiles", href: "tiles.html", label: "3D Tiles" },
  ];

  let _serverInfo = null;
  let _checked = false;

  function esc(s) {
    return String(s ?? "").replace(/[&<>"']/g, c => (
      { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
    ));
  }

  async function fetchJson(url, opts) {
    const r = await fetch(url, { cache: "no-store", ...opts });
    const txt = await r.text();
    let j = null;
    try { j = JSON.parse(txt); } catch { j = { raw: txt }; }
    return { ok: r.ok, status: r.status, data: j };
  }

  async function detectServer() {
    if (_checked) return _serverInfo;
    _checked = true;
    try {
      const r = await fetch("/api/status", { cache: "no-store" });
      if (r.ok) {
        const j = await r.json();
        if (j && j.ok) _serverInfo = j;
      }
    } catch {
      _serverInfo = null;
    }
    return _serverInfo;
  }

  async function getOverview() {
    const srv = await detectServer();
    if (srv) {
      const r = await fetchJson("/api/overview");
      if (r.ok) return { server: srv, data: r.data };
    }
    const r = await fetchJson("../out/app/overview.json");
    if (r.ok) return { server: null, data: r.data };
    throw new Error("集計データ（out/app/overview.json）が読めませんでした。`python -m recorder app snapshot` を実行してください。");
  }

  async function getRetake() {
    const srv = await detectServer();
    if (srv) {
      const r = await fetchJson("/api/retake");
      if (r.ok) return { server: srv, data: r.data };
    }
    const r = await fetchJson("../out/app/retake.json");
    if (r.ok) return { server: null, data: r.data };
    return { server: null, data: { buildings: {}, requests: [] } };
  }

  async function getSlip() {
    const srv = await detectServer();
    if (srv) {
      const r = await fetchJson("/api/slip");
      if (r.ok) return { server: srv, data: r.data };
    }
    const r = await fetchJson("../out/app/slip.json");
    if (r.ok) return { server: null, data: r.data };
    return { server: null, data: { buildings: {} } };
  }

  function gradeBarHtml(g) {
    if (!g || !g.total) return `<div class="gbar" title="データなし"></div>`;
    const t = g.total;
    const seg = (cls, k, lbl) => {
      const n = g[k] || 0;
      if (!n) return "";
      const pct = (100 * n / t).toFixed(2);
      return `<span class="${cls}" style="width:${pct}%" title="${lbl}: ${n} 枚 (${Math.round(100 * n / t)}%)"></span>`;
    };
    return `<div class="gbar">${
      seg("g500", "500", "地図情報レベル500相当") +
      seg("g1000", "1000", "1000相当") +
      seg("g2500", "2500", "2500相当") +
      seg("gout", "2500外", "2500に届かない") +
      seg("gunk", "不明", "±の記録なし")
    }</div>`;
  }

  async function mountNav(activeId, opts = {}) {
    const header = document.createElement("header");
    header.className = "pr-nav";
    if (opts.compact) header.style.minHeight = "42px";
    header.innerHTML = `
      <a class="pr-brand" href="hub.html"><span class="dot"></span>PLATEAU Recorder</a>
      <nav class="pr-links" aria-label="画面切り替え">
        ${NAV_ITEMS.map(it => `<a href="${it.href}" class="${it.id === activeId ? "active" : ""}">${esc(it.label)}</a>`).join("")}
      </nav>
      <span class="pr-mode" id="prModeBadge">接続確認中…</span>
    `;
    document.body.prepend(header);

    const badge = header.querySelector("#prModeBadge");
    const srv = await detectServer();
    if (srv && srv.api_key) {
      badge.className = "pr-mode ai";
      badge.textContent = "ローカル実行（AI 係あり）";
      badge.title = "ANTHROPIC_API_KEY が設定されています。コード処理・AI 係とも実行できます。";
    } else if (srv) {
      badge.className = "pr-mode server";
      badge.textContent = "ローカル実行（コード処理＋AI dry-run）";
      badge.title = "コード処理はすべて実行できます。ANTHROPIC_API_KEY を設定すると AI 係も自動で動きます。";
    } else {
      badge.className = "pr-mode";
      badge.textContent = "閲覧モード（静的公開）";
      badge.title = "GitHub Pages などの静的閲覧モードです。ローカルで python -m recorder serve を起動すると全操作が有効になります。";
    }
    return srv;
  }

  return { esc, fetchJson, detectServer, getOverview, getRetake, getSlip, gradeBarHtml, mountNav };
})();

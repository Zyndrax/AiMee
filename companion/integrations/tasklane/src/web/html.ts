import { config } from "../config.js";

/** Escape for HTML text and attribute values. Every dynamic value goes through this. */
export const h = (v: unknown) => String(v ?? "").replace(/[&<>"'`]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;", "`": "&#96;" })[c]!);

export interface PageUser { id: string; username: string; csrf: string }

const CSS = `
:root{--bg:#f6f7fb;--card:#fff;--text:#1d2330;--muted:#5d6577;--line:#e3e6ee;--brand:#4f5bd5;--ok:#1f9d55;--warn:#b7791f;--bad:#c53030}
@media (prefers-color-scheme:dark){:root{--bg:#14161c;--card:#1c1f27;--text:#e8eaf0;--muted:#9aa2b4;--line:#2c3140;--brand:#8b93ff}}
*{box-sizing:border-box}body{margin:0;font:15px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--text)}
header{display:flex;align-items:center;gap:16px;padding:14px 24px;border-bottom:1px solid var(--line);background:var(--card)}
header a.brand{font-weight:700;color:var(--text);text-decoration:none;font-size:17px}header nav{margin-left:auto;display:flex;gap:14px;align-items:center}
main{max-width:1040px;margin:0 auto;padding:24px}a{color:var(--brand)}h1{font-size:24px;margin:0 0 16px}h2{font-size:18px;margin:24px 0 10px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px;margin-bottom:14px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:14px}.muted{color:var(--muted)}.small{font-size:13px}
table{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line);vertical-align:top}th{font-size:12px;text-transform:uppercase;color:var(--muted)}
.pill{display:inline-block;padding:1px 8px;border-radius:99px;font-size:12px;border:1px solid var(--line)}
.s-done{color:var(--ok)}.s-blocked{color:var(--bad)}.late{color:var(--warn);font-weight:600}
button,.btn{font:inherit;padding:7px 14px;border-radius:8px;border:1px solid var(--brand);background:var(--brand);color:#fff;cursor:pointer;text-decoration:none;display:inline-block}
button.secondary,.btn.secondary{background:transparent;color:var(--brand)}button.danger{background:var(--bad);border-color:var(--bad)}
input,select,textarea{font:inherit;padding:7px 9px;border-radius:8px;border:1px solid var(--line);background:var(--bg);color:var(--text)}
form.inline{display:inline}.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center}.bar{height:8px;background:var(--line);border-radius:99px;overflow:hidden}.bar>i{display:block;height:100%;background:var(--ok)}
.notice{padding:12px 14px;border-radius:8px;background:color-mix(in srgb,var(--brand) 12%,transparent);margin-bottom:14px}
code,.token{font-family:ui-monospace,Menlo,monospace;font-size:13px}.token{word-break:break-all;padding:10px;background:var(--bg);border:1px dashed var(--line);border-radius:8px;display:block}
footer{max-width:1040px;margin:30px auto;padding:0 24px;color:var(--muted);font-size:13px}
img.icon{width:32px;height:32px;border-radius:50%;vertical-align:middle;margin-right:8px}`;

export function page(title: string, body: string, user?: PageUser | null): string {
  return `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>${h(title)} · ${h(config.botName)}</title><style>${CSS}</style></head><body>
<header><a class="brand" href="/">${h(config.botName)}</a><nav>${user
    ? `<a href="/">Servers</a><a href="/tokens">AI connector</a><span class="muted small">${h(user.username)}</span>
       <form class="inline" method="post" action="/logout">${csrfField(user)}<button class="secondary">Log out</button></form>`
    : `<a class="btn" href="/login">Log in with Discord</a>`}</nav></header>
<main>${body}</main>
<footer><a href="/privacy">Privacy</a> · <a href="/terms">Terms</a>${config.supportUrl ? ` · <a href="${h(config.supportUrl)}">Support</a>` : ""}</footer></body></html>`;
}

export const csrfField = (u: PageUser) => `<input type="hidden" name="_csrf" value="${h(u.csrf)}">`;

export const fmtDate = (ms: number | null) => (ms ? new Date(ms).toISOString().replace("T", " ").slice(0, 16) + " UTC" : "");

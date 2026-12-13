import fs from "node:fs";
import path from "node:path";
import express, { type NextFunction, type Request, type Response } from "express";
import type { Client } from "discord.js";
import { OAuth2Scopes, PermissionFlagsBits } from "discord.js";
import { config, features } from "../config.js";
import { callback, loadSession, login, logout, MANAGE_GUILD, requireCsrf, requireLogin, userGuilds } from "./auth.js";
import { csrfField, h, page } from "./html.js";
import { resolveActor } from "../bot/actor.js";
import { noteMembership, tzFor } from "../services/guilds.js";
import { getProject, listProjects, projectStats } from "../services/projects.js";
import { createTask, listTasks, updateTask } from "../services/tasks.js";
import { createToken, listTokens, revokeToken } from "../services/tokens.js";
import { limitsOf, requireFeature, tierOf } from "../services/entitlements.js";
import { projectCsv } from "../services/summary.js";
import { UserError } from "../services/errors.js";
import { PLANS, type Tier } from "../billing/plans.js";
import { createCheckout, createPortal, handleStripeWebhook } from "../billing/stripe.js";
import { mcpHandler } from "../mcp/server.js";
import { labelsOf, PRIORITIES, STATUSES, STATUS_LABEL, type Actor, type Priority, type Status } from "../services/types.js";
import { parseDue } from "../util/time.js";

/** Bot invite link with only the permissions it needs. */
export function inviteUrl(guildId?: string): string {
  const perms = PermissionFlagsBits.ViewChannel | PermissionFlagsBits.SendMessages | PermissionFlagsBits.SendMessagesInThreads |
    PermissionFlagsBits.EmbedLinks | PermissionFlagsBits.AttachFiles | PermissionFlagsBits.ReadMessageHistory;
  const u = new URL("https://discord.com/oauth2/authorize");
  u.search = new URLSearchParams({
    client_id: config.discordClientId, scope: [OAuth2Scopes.Bot, OAuth2Scopes.ApplicationsCommands].join(" "), permissions: perms.toString(),
    ...(guildId ? { guild_id: guildId, disable_guild_select: "true" } : {}),
  }).toString();
  return u.toString();
}

const fmt = (ms: number | null, tz: string) => (ms ? new Intl.DateTimeFormat("en-GB", { timeZone: tz, dateStyle: "medium", timeStyle: "short" }).format(ms) : "");

type AsyncHandler = (req: Request, res: Response) => Promise<void> | void;
const route = (fn: AsyncHandler) => (req: Request, res: Response, next: NextFunction) => Promise.resolve(fn(req, res)).catch(next);

export function createWebServer(client: Client) {
  const app = express();
  app.disable("x-powered-by");
  app.set("trust proxy", 1);

  app.use((_req, res, next) => {
    res.set({
      "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; img-src 'self' https://cdn.discordapp.com; form-action 'self' https://checkout.stripe.com https://billing.stripe.com https://discord.com; frame-ancestors 'none'; base-uri 'none'",
      "X-Content-Type-Options": "nosniff", "Referrer-Policy": "same-origin",
      ...(config.publicUrl.startsWith("https://") ? { "Strict-Transport-Security": "max-age=31536000; includeSubDomains" } : {}),
    });
    next();
  });

  // Stripe needs the raw body for signature checks: register before body parsers.
  app.post("/webhooks/stripe", express.raw({ type: "application/json", limit: "1mb" }), route(async (req, res) => {
    try {
      await handleStripeWebhook(req.body as Buffer, req.header("stripe-signature"));
      res.json({ received: true });
    } catch (e) {
      console.warn("[stripe] webhook rejected:", (e as Error).message);
      res.status(400).send("Invalid webhook");
    }
  }));

  // MCP connector (Bearer token auth, JSON body).
  app.all("/mcp", express.json({ limit: "1mb" }), mcpHandler(client));

  app.use(express.urlencoded({ extended: false, limit: "64kb" }));
  app.use(loadSession);

  app.get("/healthz", (_req, res) => { res.json({ ok: true, discord: client.isReady() }); });

  const legal = (file: string, title: string) => (req: Request, res: Response) => {
    const p = path.resolve("docs/legal", file);
    const text = fs.existsSync(p) ? fs.readFileSync(p, "utf8") : "Not published yet.";
    res.send(page(title, `<div class="card"><pre style="white-space:pre-wrap;font:inherit">${h(text)}</pre></div>`, req.session));
  };
  app.get("/privacy", legal("PRIVACY.md", "Privacy Policy"));
  app.get("/terms", legal("TERMS.md", "Terms of Service"));

  app.get("/login", (req, res) => {
    if (!features.oauth) { res.status(503).send(page("Not configured", `<div class="card">Discord login isn't configured yet (DISCORD_CLIENT_SECRET).</div>`)); return; }
    login(req, res);
  });
  app.get("/auth/callback", route(callback));
  app.post("/logout", requireCsrf, logout);

  /** Membership check for every server page. */
  async function actorOr404(req: Request, res: Response): Promise<Actor | null> {
    const actor = await resolveActor(client, String(req.params.guildId), req.session!.id);
    if (!actor) { res.status(404).send(page("Not found", `<div class="card">That server isn't available to you.</div>`, req.session)); return null; }
    return actor;
  }

  app.get("/", route(async (req, res) => {
    if (!req.session) {
      res.send(page("Project management for Discord", `
        <h1>Project management, inside Discord.</h1>
        <div class="card"><p>Projects, tasks, due dates, reminders, standups and summaries, with DM alerts so nothing slips.
        Optional AI: connect Claude to summarise and plan, or manage your projects from Claude and other AI assistants.</p>
        <div class="row">${features.discord ? `<a class="btn" href="${h(inviteUrl())}">Add to Discord</a>` : ""}<a class="btn secondary" href="/login">Log in with Discord</a></div>
        <p class="muted small">Logging in shares only your Discord name and the list of servers you're in, so we can show you your own servers and projects.</p></div>`));
      return;
    }
    const guilds = await userGuilds(req.session);
    const withBot = guilds.filter((g) => client.guilds.cache.has(g.id));
    for (const g of withBot) noteMembership(req.session.id, g.id);
    const manageable = guilds.filter((g) => !client.guilds.cache.has(g.id) && (g.owner || (BigInt(g.permissions) & MANAGE_GUILD) === MANAGE_GUILD));
    const icon = (g: { id: string; icon: string | null }) => (g.icon ? `<img class="icon" alt="" src="https://cdn.discordapp.com/icons/${h(g.id)}/${h(g.icon)}.png?size=64">` : "");
    res.send(page("Your servers", `
      <h1>Your servers</h1>
      ${withBot.length ? `<div class="grid">${withBot.map((g) => `<a class="card" style="text-decoration:none;color:inherit" href="/g/${h(g.id)}">${icon(g)}<b>${h(g.name)}</b><div class="muted small">${h(PLANS[tierOf(g.id)].label)} plan</div></a>`).join("")}</div>`
        : `<div class="card">${h(config.botName)} isn't in any of your servers yet.</div>`}
      ${manageable.length ? `<h2>Add ${h(config.botName)} to a server you manage</h2><div class="grid">${manageable.slice(0, 24).map((g) => `<a class="card" style="text-decoration:none;color:inherit" href="${h(inviteUrl(g.id))}">${icon(g)}${h(g.name)} <span class="muted small">→ add</span></a>`).join("")}</div>` : ""}`, req.session));
  }));

  app.get("/g/:guildId", requireLogin, route(async (req, res) => {
    const actor = await actorOr404(req, res); if (!actor) return;
    const g = client.guilds.cache.get(actor.guildId)!;
    const projects = listProjects(actor, { includeArchived: true });
    const limits = limitsOf(actor.guildId);
    res.send(page(g.name, `
      <h1>${h(g.name)}</h1>
      <div class="row muted small" style="margin-bottom:14px">${h(limits.label)} plan · <a href="/billing/${h(g.id)}">Plans &amp; billing</a> · <a href="/g/${h(g.id)}/mine">My tasks here</a></div>
      ${projects.length ? `<div class="grid">${projects.map((p) => {
        const s = projectStats(p.id);
        return `<a class="card" style="text-decoration:none;color:inherit" href="/g/${h(g.id)}/p/${p.id}"><b>${p.archived ? "🗄️ " : ""}${h(p.name)}</b>
          <div class="bar" style="margin:8px 0"><i style="width:${s.progress}%"></i></div>
          <div class="muted small">${s.open} open · ${s.done} done${s.overdue ? ` · <span class="late">${s.overdue} overdue</span>` : ""}</div></a>`;
      }).join("")}</div>` : `<div class="card">No projects yet. Create one in Discord with <code>/project create</code>.</div>`}`, req.session));
  }));

  function taskTable(actor: Actor, tasks: ReturnType<typeof listTasks>, showActions: boolean, tz: string, guildId: string, csrf: string) {
    const names = (id: string | null) => {
      if (!id) return "—";
      const m = client.guilds.cache.get(guildId)?.members.cache.get(id);
      return h(m?.displayName ?? client.users.cache.get(id)?.username ?? `user ${id}`);
    };
    return `<table><thead><tr><th>#</th><th>Task</th><th>Status</th><th>Priority</th><th>Assignee</th><th>Due</th>${showActions ? "<th></th>" : ""}</tr></thead><tbody>
      ${tasks.map((t) => `<tr><td>${t.number}</td><td><b>${h(t.title)}</b>${t.description ? `<div class="muted small">${h(t.description.slice(0, 160))}</div>` : ""}${labelsOf(t).map((l) => ` <span class="pill">${h(l)}</span>`).join("")}</td>
        <td class="s-${h(t.status)}">${h(STATUS_LABEL[t.status])}</td><td>${h(t.priority)}</td><td>${names(t.assignee_id)}</td>
        <td class="${t.due_at && t.due_at < Date.now() && t.status !== "done" ? "late" : ""}">${h(fmt(t.due_at, tz))}</td>
        ${showActions ? `<td><form method="post" action="/g/${h(guildId)}/t/${t.number}/status" class="row">${`<input type="hidden" name="_csrf" value="${h(csrf)}">`}
          <select name="status">${STATUSES.map((s) => `<option value="${s}" ${s === t.status ? "selected" : ""}>${h(STATUS_LABEL[s])}</option>`).join("")}</select><button class="secondary">Set</button></form></td>` : ""}</tr>`).join("") || `<tr><td colspan="7" class="muted">No tasks.</td></tr>`}
    </tbody></table>`;
  }

  app.get("/g/:guildId/mine", requireLogin, route(async (req, res) => {
    const actor = await actorOr404(req, res); if (!actor) return;
    const tz = tzFor(actor.userId, actor.guildId);
    res.send(page("My tasks", `<h1>My open tasks</h1>${taskTable(actor, listTasks(actor, { assigneeId: actor.userId, limit: 200 }), true, tz, actor.guildId, req.session!.csrf)}`, req.session));
  }));

  app.get("/g/:guildId/p/:projectId", requireLogin, route(async (req, res) => {
    const actor = await actorOr404(req, res); if (!actor) return;
    const p = getProject(actor, Number(req.params.projectId));
    const status = (STATUSES as readonly string[]).includes(String(req.query.status)) || req.query.status === "all" ? (req.query.status as Status | "all") : "open";
    const tz = tzFor(actor.userId, actor.guildId);
    const s = projectStats(p.id);
    const u = req.session!;
    res.send(page(p.name, `
      <h1>${h(p.name)}</h1>${p.description ? `<p>${h(p.description)}</p>` : ""}
      <div class="card"><div class="bar"><i style="width:${s.progress}%"></i></div>
        <div class="muted small" style="margin-top:6px">${s.progress}% done · ${s.open} open · ${s.overdue} overdue · ${s.blocked} blocked</div></div>
      <div class="row" style="margin-bottom:12px">${["open", "all", ...STATUSES].map((st) => `<a class="pill" href="?status=${st}" ${st === status ? 'style="font-weight:700"' : ""}>${h(st === "open" || st === "all" ? st : STATUS_LABEL[st as Status])}</a>`).join("")}
        ${limitsOf(actor.guildId).csvExport ? `<a class="pill" href="/g/${h(actor.guildId)}/p/${p.id}/export.csv">Export CSV</a>` : ""}</div>
      ${taskTable(actor, listTasks(actor, { project: p.id, status, limit: 500 }), true, tz, actor.guildId, u.csrf)}
      ${p.archived ? "" : `<h2>Add a task</h2><form class="card row" method="post" action="/g/${h(actor.guildId)}/p/${p.id}/tasks">${csrfField(u)}
        <input name="title" placeholder="Title" required maxlength="200" style="flex:2">
        <input name="due" placeholder='Due, e.g. "fri 5pm"' style="flex:1">
        <select name="priority">${PRIORITIES.map((x) => `<option ${x === "normal" ? "selected" : ""}>${x}</option>`).join("")}</select>
        <label class="small"><input type="checkbox" name="mine" value="1"> assign to me</label><button>Add</button></form>`}`, u));
  }));

  app.post("/g/:guildId/p/:projectId/tasks", requireLogin, requireCsrf, route(async (req, res) => {
    const actor = await actorOr404(req, res); if (!actor) return;
    const b = req.body as Record<string, string>;
    const dueAt = b.due ? parseDue(b.due, tzFor(actor.userId, actor.guildId)) : null;
    if (b.due && dueAt === null) throw new UserError(`Couldn't read the date "${b.due}".`);
    createTask(actor, Number(req.params.projectId), { title: b.title ?? "", dueAt, priority: (b.priority as Priority) || "normal", assigneeId: b.mine ? actor.userId : null });
    res.redirect(303, `/g/${actor.guildId}/p/${Number(req.params.projectId)}`);
  }));

  app.post("/g/:guildId/t/:num/status", requireLogin, requireCsrf, route(async (req, res) => {
    const actor = await actorOr404(req, res); if (!actor) return;
    const { project } = updateTask(actor, String(req.params.num), { status: (req.body as Record<string, string>).status as Status });
    res.redirect(303, req.get("referer")?.startsWith(config.publicUrl) ? req.get("referer")! : `/g/${actor.guildId}/p/${project.id}`);
  }));

  app.get("/g/:guildId/p/:projectId/export.csv", requireLogin, route(async (req, res) => {
    const actor = await actorOr404(req, res); if (!actor) return;
    requireFeature(actor.guildId, "csvExport", "CSV export");
    const p = getProject(actor, Number(req.params.projectId));
    res.set({ "Content-Type": "text/csv; charset=utf-8", "Content-Disposition": `attachment; filename="project-${p.id}.csv"` }).send(projectCsv(p.id));
  }));

  // ── AI connector tokens ──
  const tokensPage = (u: NonNullable<Request["session"]>, fresh = "") => {
    const tokens = listTokens(u.id);
    return page("AI connector", `
      <h1>Connect Claude or another AI</h1>
      <div class="card"><p>Create a personal token and add this MCP server to your AI assistant. It can then read and manage your projects <b>as you</b>, with the same permissions you have in Discord. Revoke a token any time.</p>
      <p>Server URL: <code>${h(config.publicUrl)}/mcp</code> · Header: <code>Authorization: Bearer &lt;token&gt;</code></p>
      <p class="muted small">For Claude Code: <code>claude mcp add --transport http ${h(config.botName.toLowerCase())} ${h(config.publicUrl)}/mcp --header "Authorization: Bearer &lt;token&gt;"</code>, or install the plugin from the project's <code>plugin/</code> folder.</p></div>
      ${fresh ? `<div class="notice"><b>Copy your token now.</b> It won't be shown again.<span class="token">${h(fresh)}</span></div>` : ""}
      <h2>Your tokens</h2>
      <table><thead><tr><th>Name</th><th>Created</th><th>Last used</th><th>Expires</th><th></th></tr></thead><tbody>
      ${tokens.map((t) => `<tr><td>${h(t.name)}</td><td>${h(fmt(t.created_at, tzFor(u.id)))}</td><td>${h(fmt(t.last_used_at, tzFor(u.id))) || "never"}</td><td>${h(fmt(t.expires_at, tzFor(u.id))) || "never"}</td>
        <td><form method="post" action="/tokens/${t.id}/revoke">${csrfField(u)}<button class="danger">Revoke</button></form></td></tr>`).join("") || `<tr><td colspan="5" class="muted">No tokens.</td></tr>`}
      </tbody></table>
      <h2>New token</h2><form class="card row" method="post" action="/tokens">${csrfField(u)}
        <input name="name" placeholder="e.g. Claude on my laptop" maxlength="60" required>
        <select name="expires"><option value="30">30 days</option><option value="90" selected>90 days</option><option value="365">1 year</option><option value="">never</option></select>
        <button>Create token</button></form>`, u);
  };
  app.get("/tokens", requireLogin, (req, res) => { res.send(tokensPage(req.session!)); });

  app.post("/tokens", requireLogin, requireCsrf, (req, res) => {
    const b = req.body as Record<string, string>;
    const { token } = createToken(req.session!.id, b.name ?? "", b.expires ? Number(b.expires) : null);
    // Shown once, in this response only (never in a URL), and not cached.
    res.set("Cache-Control", "no-store").send(tokensPage(req.session!, token));
  });

  app.post("/tokens/:id/revoke", requireLogin, requireCsrf, (req, res) => {
    revokeToken(req.session!.id, Number(req.params.id));
    res.redirect(303, "/tokens");
  });

  // ── Billing ──
  app.get("/billing/:guildId", requireLogin, route(async (req, res) => {
    const actor = await actorOr404(req, res); if (!actor) return;
    const tier = tierOf(actor.guildId);
    const status = req.query.status === "success" ? `<div class="notice">Thanks! Your upgrade will show here within a minute.</div>` : "";
    const fmtN = (n: number) => (Number.isFinite(n) ? n.toLocaleString("en-US") : "Unlimited");
    const plan = (t: Tier) => {
      const p = PLANS[t];
      const btn = t === "free" || t === tier ? "" : !features.stripe ? `<p class="muted small">Coming soon</p>`
        : actor.isAdmin ? `<form method="post" action="/billing/${h(actor.guildId)}/checkout">${csrfField(req.session!)}<input type="hidden" name="tier" value="${t}"><button>Choose ${h(p.label)}</button></form>`
        : `<p class="muted small">Ask someone with Manage Server to upgrade.</p>`;
      return `<div class="card"><h2 style="margin-top:0">${h(p.label)} ${t === tier ? '<span class="pill">current</span>' : ""}</h2><p><b>${h(p.priceHint)}</b></p>
        <ul class="small"><li>${fmtN(p.activeProjects)} active projects</li><li>${fmtN(p.openTasks)} open tasks</li><li>${fmtN(p.standups)} standups</li>
        <li>${p.dailyDigest ? "Daily" : "Weekly"} DM digests</li><li>${p.recurringTasks ? "Recurring tasks" : "No recurring tasks"}</li><li>${p.csvExport ? "CSV export" : "No CSV export"}</li>
        <li>${p.hostedAiPerMonth ? `${p.hostedAiPerMonth} hosted AI requests / month` : "AI with your own key"}</li><li>${fmtN(p.mcpCallsPerDay)} AI-connector calls / day per person</li></ul>${btn}</div>`;
    };
    res.send(page("Plans", `${status}<h1>Plans for ${h(client.guilds.cache.get(actor.guildId)?.name ?? "this server")}</h1>
      <div class="grid">${(["free", "pro", "team"] as Tier[]).map(plan).join("")}</div>
      ${actor.isAdmin && tier !== "free" && features.stripe ? `<form method="post" action="/billing/${h(actor.guildId)}/portal">${csrfField(req.session!)}<button class="secondary">Manage or cancel subscription</button></form>` : ""}
      <p class="muted small">Plans are per server. Subscriptions bought inside Discord are managed in Discord (User Settings → Subscriptions).</p>`, req.session));
  }));

  app.post("/billing/:guildId/checkout", requireLogin, requireCsrf, route(async (req, res) => {
    const actor = await actorOr404(req, res); if (!actor) return;
    if (!actor.isAdmin) throw new UserError("You need the Manage Server permission to change this server's plan.");
    const tier = (req.body as Record<string, string>).tier === "team" ? "team" : "pro";
    res.redirect(303, await createCheckout(actor.guildId, tier, actor.userId));
  }));

  app.post("/billing/:guildId/portal", requireLogin, requireCsrf, route(async (req, res) => {
    const actor = await actorOr404(req, res); if (!actor) return;
    if (!actor.isAdmin) throw new UserError("You need the Manage Server permission to manage billing.");
    res.redirect(303, await createPortal(actor.guildId));
  }));

  app.use((err: unknown, req: Request, res: Response, _next: NextFunction) => {
    if (err instanceof UserError) {
      res.status(err.code === "not_found" ? 404 : err.code === "forbidden" ? 403 : 400).send(page("Can't do that", `<div class="card">${h(err.message)}</div><p><a href="/">Back to your servers</a></p>`, req.session));
      return;
    }
    console.error("[web] error:", err);
    res.status(500).send(page("Error", `<div class="card">Something went wrong. Please try again.</div>`, req.session));
  });

  return app;
}

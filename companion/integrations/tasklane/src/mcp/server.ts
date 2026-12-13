import type { Client } from "discord.js";
import type { Request, Response } from "express";
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StreamableHTTPServerTransport } from "@modelcontextprotocol/sdk/server/streamableHttp.js";
import { z } from "zod";
import { config } from "../config.js";
import { verifyToken } from "../services/tokens.js";
import { resolveActor, sharedGuilds } from "../bot/actor.js";
import { knownGuildsOf, tzFor } from "../services/guilds.js";
import { createProject, getProject, listProjects, projectStats } from "../services/projects.js";
import { addComment, completeTask, createTask, getTask, listComments, listTasks, tasksAssignedTo, updateTask } from "../services/tasks.js";
import { buildSummary } from "../services/summary.js";
import { consumeQuota, dayKey, limitsOf } from "../services/entitlements.js";
import { UserError } from "../services/errors.js";
import { type Actor, labelsOf, PRIORITIES, type Project, STATUSES, type Task } from "../services/types.js";
import { parseDue } from "../util/time.js";

/**
 * Hosted MCP connector. A person creates a personal access token on the dashboard; an AI
 * client sends it as a Bearer token and then acts as that person, with their permissions,
 * in the servers they share with the bot. Stateless Streamable HTTP: one server per request.
 */

const iso = (ms: number | null) => (ms ? new Date(ms).toISOString() : null);
const taskOut = (t: Task, p?: Pick<Project, "name">) => ({
  number: t.number, title: t.title, description: t.description, status: t.status, priority: t.priority,
  assignee_id: t.assignee_id, due: iso(t.due_at), labels: labelsOf(t), recurrence: t.recurrence,
  project_id: t.project_id, ...(p ? { project: p.name } : {}), created_by: t.created_by, completed: iso(t.completed_at),
});
const projectOut = (p: Project) => ({ id: p.id, name: p.name, description: p.description, archived: !!p.archived, lead_id: p.lead_id, restricted_to_role: p.access_role_id, stats: projectStats(p.id) });

const ok = (data: unknown) => ({ content: [{ type: "text" as const, text: JSON.stringify(data, null, 2) }] });
const err = (message: string) => ({ content: [{ type: "text" as const, text: message }], isError: true });

function buildServer(client: Client, userId: string): McpServer {
  const server = new McpServer({ name: config.botName.toLowerCase(), version: "0.1.0" }, {
    instructions: `${config.botName} is a project-management bot for Discord. You act as the signed-in Discord user. ` +
      "Call list_servers first to get server ids. Tasks are referenced by their per-server number (#12). " +
      "Dates accept ISO 8601 or phrases like 'tomorrow 5pm' in the user's time zone. Confirm before deleting or bulk-changing work.",
  });

  const actorFor = async (serverId: string): Promise<Actor> => {
    const a = await resolveActor(client, serverId, userId);
    if (!a) throw new UserError("You're not a member of that server, or the bot isn't in it. Call list_servers for valid ids.");
    return a;
  };
  const due = (v: string | null | undefined, guildId: string) => {
    if (v === undefined) return undefined;
    if (v === null || v === "" || v === "none") return null;
    const ms = /^\d{4}-\d{2}-\d{2}T/.test(v) ? Date.parse(v) : parseDue(v, tzFor(userId, guildId));
    if (ms === null || Number.isNaN(ms)) throw new UserError(`Couldn't read the date "${v}". Use ISO 8601 or e.g. "fri 5pm".`);
    return ms;
  };
  const wrap = <A>(fn: (args: A) => Promise<unknown>) => async (args: A) => {
    try { return ok(await fn(args)); } catch (e) {
      if (e instanceof UserError) return err(e.message);
      console.error("[mcp] tool error:", e);
      return err("Internal error.");
    }
  };

  const serverId = z.string().describe("Discord server id from list_servers");
  const taskRef = z.union([z.string(), z.number()]).describe("Task number, e.g. 12");
  const status = z.enum(STATUSES);
  const priority = z.enum(PRIORITIES);

  server.registerTool("list_servers", {
    description: "List the Discord servers you share with the bot, with their plan.",
    inputSchema: {}, annotations: { readOnlyHint: true },
  }, wrap(async () => {
    const list = (await sharedGuilds(client, userId, knownGuildsOf(userId)))
      .map((g) => ({ id: g.id, name: g.name, plan: limitsOf(g.id).label, can_manage_projects: g.actor.isAdmin }));
    return list.length ? list : { servers: [], hint: `No servers yet. Use any ${config.botName} command in a server, or sign in at ${config.publicUrl} once, so it knows which servers you're in.` };
  }));

  server.registerTool("list_projects", {
    description: "List projects in a server that you can see, with progress stats.",
    inputSchema: { server_id: serverId, include_archived: z.boolean().optional() }, annotations: { readOnlyHint: true },
  }, wrap(async ({ server_id, include_archived }: { server_id: string; include_archived?: boolean }) =>
    listProjects(await actorFor(server_id), { includeArchived: include_archived }).map(projectOut)));

  server.registerTool("get_project", {
    description: "Get one project with stats and its recent summary (completed, overdue, blocked, due soon, workload).",
    inputSchema: { server_id: serverId, project: z.string().describe("Project name or id"), days: z.number().int().min(1).max(90).optional() },
    annotations: { readOnlyHint: true },
  }, wrap(async ({ server_id, project, days }: { server_id: string; project: string; days?: number }) => {
    const p = getProject(await actorFor(server_id), project);
    const s = buildSummary(p, days ?? 7);
    return { ...projectOut(p), period_days: s.days, completed: s.completed.map((t) => taskOut(t)), overdue: s.overdue.map((t) => taskOut(t)),
      blocked: s.blocked.map((t) => taskOut(t)), due_soon: s.dueSoon.map((t) => taskOut(t)), workload: s.workload };
  }));

  server.registerTool("create_project", {
    description: "Create a project (requires Manage Server or the server's PM role).",
    inputSchema: { server_id: serverId, name: z.string().max(80), description: z.string().max(1000).optional() },
  }, wrap(async ({ server_id, name, description }: { server_id: string; name: string; description?: string }) =>
    projectOut(createProject(await actorFor(server_id), { name, description }))));

  server.registerTool("list_tasks", {
    description: "List tasks in a server with optional filters. Default: open tasks.",
    inputSchema: {
      server_id: serverId, project: z.string().optional(), assignee_id: z.string().optional().describe("Discord user id; 'me' for yourself"),
      status: z.union([status, z.enum(["open", "all"])]).optional(), overdue: z.boolean().optional(), label: z.string().optional(),
      search: z.string().optional(), limit: z.number().int().min(1).max(200).optional(),
    },
    annotations: { readOnlyHint: true },
  }, wrap(async (a: { server_id: string; project?: string; assignee_id?: string; status?: z.infer<typeof status> | "open" | "all"; overdue?: boolean; label?: string; search?: string; limit?: number }) => {
    const actor = await actorFor(a.server_id);
    return listTasks(actor, { project: a.project, assigneeId: a.assignee_id === "me" ? userId : a.assignee_id, status: a.status, overdue: a.overdue, label: a.label, search: a.search, limit: a.limit ?? 50 }).map((t) => taskOut(t));
  }));

  server.registerTool("my_tasks", {
    description: "Your open tasks across all servers, soonest due first.",
    inputSchema: {}, annotations: { readOnlyHint: true },
  }, wrap(async () => {
    const shared = new Set((await sharedGuilds(client, userId, knownGuildsOf(userId))).map((g) => g.id));
    return tasksAssignedTo(userId, { limit: 100 }).filter((t) => shared.has(t.guild_id)).map((t) => ({ server_id: t.guild_id, ...taskOut(t, { name: t.project_name }) }));
  }));

  server.registerTool("get_task", {
    description: "Get a task with its recent comments.",
    inputSchema: { server_id: serverId, task: taskRef }, annotations: { readOnlyHint: true },
  }, wrap(async ({ server_id, task }: { server_id: string; task: string | number }) => {
    const { task: t, project: p } = getTask(await actorFor(server_id), task);
    return { ...taskOut(t, p), comments: listComments(t.id, 20).map((c) => ({ author_id: c.author_id, body: c.body, at: iso(c.created_at) })) };
  }));

  server.registerTool("create_task", {
    description: "Create a task. The assignee gets a DM from the bot.",
    inputSchema: {
      server_id: serverId, project: z.string().describe("Project name or id"), title: z.string().max(200), description: z.string().max(4000).optional(),
      assignee_id: z.string().optional().describe("Discord user id; 'me' for yourself"), due: z.string().optional(), priority: priority.optional(),
      labels: z.array(z.string()).max(10).optional(),
    },
  }, wrap(async (a: { server_id: string; project: string; title: string; description?: string; assignee_id?: string; due?: string; priority?: z.infer<typeof priority>; labels?: string[] }) => {
    const actor = await actorFor(a.server_id);
    const { task, project } = createTask(actor, a.project, {
      title: a.title, description: a.description, assigneeId: a.assignee_id === "me" ? userId : a.assignee_id ?? null,
      dueAt: due(a.due, a.server_id) ?? null, priority: a.priority, labels: a.labels,
    });
    return taskOut(task, project);
  }));

  server.registerTool("update_task", {
    description: "Change a task's fields. Omit a field to leave it unchanged; due: \"none\" clears it; assignee_id: \"none\" unassigns.",
    inputSchema: {
      server_id: serverId, task: taskRef, title: z.string().max(200).optional(), description: z.string().max(4000).optional(), status: status.optional(),
      priority: priority.optional(), assignee_id: z.string().optional(), due: z.string().optional(), labels: z.array(z.string()).max(10).optional(),
      move_to_project: z.string().optional(),
    },
  }, wrap(async (a: { server_id: string; task: string | number; title?: string; description?: string; status?: z.infer<typeof status>; priority?: z.infer<typeof priority>; assignee_id?: string; due?: string; labels?: string[]; move_to_project?: string }) => {
    const actor = await actorFor(a.server_id);
    const { task, project } = updateTask(actor, a.task, {
      title: a.title, description: a.description, status: a.status, priority: a.priority, labels: a.labels, projectRef: a.move_to_project,
      assigneeId: a.assignee_id === undefined ? undefined : a.assignee_id === "none" ? null : a.assignee_id === "me" ? userId : a.assignee_id,
      dueAt: due(a.due, a.server_id),
    });
    return taskOut(task, project);
  }));

  server.registerTool("complete_task", {
    description: "Mark a task done.",
    inputSchema: { server_id: serverId, task: taskRef },
  }, wrap(async ({ server_id, task }: { server_id: string; task: string | number }) => {
    const { task: t, project } = completeTask(await actorFor(server_id), task);
    return taskOut(t, project);
  }));

  server.registerTool("add_comment", {
    description: "Comment on a task. The assignee and creator are notified by DM.",
    inputSchema: { server_id: serverId, task: taskRef, body: z.string().max(2000) },
  }, wrap(async ({ server_id, task, body }: { server_id: string; task: string | number; body: string }) => {
    const c = addComment(await actorFor(server_id), task, body);
    return { id: c.id, at: iso(c.created_at) };
  }));

  return server;
}

/** Highest MCP allowance among the person's servers. */
function mcpLimit(userId: string): number {
  const ids = knownGuildsOf(userId);
  return Math.max(limitsOf("none").mcpCallsPerDay, ...ids.map((g) => limitsOf(g).mcpCallsPerDay));
}

export function mcpHandler(client: Client) {
  return async (req: Request, res: Response) => {
    const auth = req.headers.authorization ?? "";
    const userId = auth.startsWith("Bearer ") ? verifyToken(auth.slice(7).trim()) : null;
    if (!userId) {
      res.status(401).set("WWW-Authenticate", 'Bearer realm="mcp"').json({ jsonrpc: "2.0", error: { code: -32001, message: `Missing or invalid token. Create one at ${config.publicUrl}/tokens` }, id: null });
      return;
    }
    if (req.method !== "POST") {
      res.status(405).set("Allow", "POST").json({ jsonrpc: "2.0", error: { code: -32000, message: "Method not allowed (stateless server)." }, id: null });
      return;
    }
    const body = req.body as { method?: string } | { method?: string }[];
    const calls = (Array.isArray(body) ? body : [body]).filter((m) => m?.method === "tools/call").length;
    try {
      for (let n = 0; n < calls; n++) consumeQuota(`user:${userId}`, "mcp_calls", dayKey(), mcpLimit(userId), "AI connector calls");
    } catch (e) {
      res.status(429).json({ jsonrpc: "2.0", error: { code: -32002, message: (e as Error).message }, id: null });
      return;
    }
    const server = buildServer(client, userId);
    const transport = new StreamableHTTPServerTransport({ sessionIdGenerator: undefined });
    res.on("close", () => { void transport.close(); void server.close(); });
    try {
      await server.connect(transport);
      await transport.handleRequest(req, res, req.body);
    } catch (e) {
      console.error("[mcp] request failed:", e);
      if (!res.headersSent) res.status(500).json({ jsonrpc: "2.0", error: { code: -32603, message: "Internal error" }, id: null });
    }
  };
}

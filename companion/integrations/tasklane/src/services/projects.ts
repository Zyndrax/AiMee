import { getDb, now } from "../db/index.js";
import type { Actor, Project, Status } from "./types.js";
import { canManageProject, canManageProjects, canSeeProject, ensure } from "./access.js";
import { notFound, UserError } from "./errors.js";
import { ensureGuild } from "./guilds.js";
import { limitsOf } from "./entitlements.js";
import { logActivity } from "./activity.js";

const clean = (s: string, max: number) => s.trim().slice(0, max);

export function createProject(actor: Actor, input: { name: string; description?: string; updatesChannelId?: string | null; accessRoleId?: string | null; leadId?: string | null }): Project {
  ensure(canManageProjects(actor), "Only server managers or the PM role can create projects.");
  ensureGuild(actor.guildId);
  const name = clean(input.name, 80);
  if (!name) throw new UserError("A project needs a name.");
  const active = (getDb().prepare("SELECT COUNT(*) AS n FROM projects WHERE guild_id = ? AND archived = 0").get(actor.guildId) as { n: number }).n;
  const limit = limitsOf(actor.guildId).activeProjects;
  if (active >= limit) throw new UserError(`This server has reached its limit of ${limit} active projects. Archive one, or use /premium to upgrade.`, "limit");
  if (findProjectByName(actor.guildId, name)) throw new UserError(`A project called "${name}" already exists.`);
  const t = now();
  const r = getDb().prepare(
    `INSERT INTO projects (guild_id, name, description, updates_channel_id, access_role_id, lead_id, created_by, created_at, updated_at)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
  ).run(actor.guildId, name, clean(input.description ?? "", 1000), input.updatesChannelId ?? null, input.accessRoleId ?? null, input.leadId ?? null, actor.userId, t, t);
  const p = getProjectRaw(Number(r.lastInsertRowid))!;
  logActivity(actor.guildId, p.id, null, actor.userId, "project.created", { name });
  return p;
}

export function getProjectRaw(id: number): Project | undefined {
  return getDb().prepare("SELECT * FROM projects WHERE id = ?").get(id) as Project | undefined;
}

export function findProjectByName(guildId: string, name: string): Project | undefined {
  return getDb().prepare("SELECT * FROM projects WHERE guild_id = ? AND name = ? COLLATE NOCASE").get(guildId, name.trim()) as Project | undefined;
}

/** Look up a project by id or name, enforcing visibility. */
export function getProject(actor: Actor, ref: string | number): Project {
  const p = typeof ref === "number" || /^\d+$/.test(String(ref))
    ? getProjectRaw(Number(ref)) ?? findProjectByName(actor.guildId, String(ref))
    : findProjectByName(actor.guildId, String(ref));
  if (!p || !canSeeProject(actor, p)) throw notFound("Project");
  return p;
}

export function listProjects(actor: Actor, opts: { includeArchived?: boolean } = {}): Project[] {
  const rows = getDb().prepare(
    `SELECT * FROM projects WHERE guild_id = ? ${opts.includeArchived ? "" : "AND archived = 0"} ORDER BY archived, name COLLATE NOCASE`,
  ).all(actor.guildId) as unknown as Project[];
  return rows.filter((p) => canSeeProject(actor, p));
}

export function updateProject(actor: Actor, ref: string | number, patch: Partial<Pick<Project, "name" | "description" | "updates_channel_id" | "access_role_id" | "lead_id" | "archived">>): Project {
  const p = getProject(actor, ref);
  ensure(canManageProject(actor, p), "Only the project lead, PM role or server managers can change this project.");
  if (patch.name !== undefined) {
    patch.name = clean(patch.name, 80);
    if (!patch.name) throw new UserError("A project needs a name.");
    const other = findProjectByName(actor.guildId, patch.name);
    if (other && other.id !== p.id) throw new UserError(`A project called "${patch.name}" already exists.`);
  }
  if (patch.description !== undefined) patch.description = clean(patch.description, 1000);
  if (patch.archived === 0 && p.archived) {
    const active = (getDb().prepare("SELECT COUNT(*) AS n FROM projects WHERE guild_id = ? AND archived = 0").get(actor.guildId) as { n: number }).n;
    if (active >= limitsOf(actor.guildId).activeProjects) throw new UserError("Active project limit reached. Use /premium to upgrade.", "limit");
  }
  const keys = Object.keys(patch) as (keyof typeof patch)[];
  if (keys.length) {
    getDb().prepare(`UPDATE projects SET ${keys.map((k) => `${k} = ?`).join(", ")}, updated_at = ? WHERE id = ?`)
      .run(...keys.map((k) => patch[k] ?? null), now(), p.id);
    logActivity(actor.guildId, p.id, null, actor.userId, "project.updated", patch);
  }
  return getProjectRaw(p.id)!;
}

export interface ProjectStats {
  total: number; open: number; done: number; overdue: number; blocked: number;
  byStatus: Record<Status, number>; progress: number;
}

export function projectStats(projectId: number, at = now()): ProjectStats {
  const rows = getDb().prepare("SELECT status, COUNT(*) AS n FROM tasks WHERE project_id = ? GROUP BY status").all(projectId) as { status: Status; n: number }[];
  const byStatus = { todo: 0, in_progress: 0, review: 0, blocked: 0, done: 0 } as Record<Status, number>;
  for (const r of rows) byStatus[r.status] = r.n;
  const total = rows.reduce((a, r) => a + r.n, 0);
  const overdue = (getDb().prepare("SELECT COUNT(*) AS n FROM tasks WHERE project_id = ? AND status != 'done' AND due_at IS NOT NULL AND due_at < ?").get(projectId, at) as { n: number }).n;
  return {
    total, done: byStatus.done, open: total - byStatus.done, overdue, blocked: byStatus.blocked, byStatus,
    progress: total ? Math.round((byStatus.done / total) * 100) : 0,
  };
}

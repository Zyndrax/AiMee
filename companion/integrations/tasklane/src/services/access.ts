import type { Actor, Guild, Project, Task } from "./types.js";
import { getGuild } from "./guilds.js";
import { forbidden } from "./errors.js";

/** One place for every permission rule. The bot, dashboard and MCP all call these. */

function isPm(actor: Actor, guild?: Guild) {
  const g = guild ?? getGuild(actor.guildId);
  return !!g?.pm_role_id && actor.roleIds.includes(g.pm_role_id);
}

export function canManageServer(actor: Actor) {
  return actor.isAdmin;
}

export function canManageProjects(actor: Actor) {
  return actor.isAdmin || isPm(actor);
}

export function canManageProject(actor: Actor, p: Project) {
  return canManageProjects(actor) || p.lead_id === actor.userId;
}

export function canSeeProject(actor: Actor, p: Project) {
  if (p.guild_id !== actor.guildId) return false;
  if (!p.access_role_id) return true;
  return canManageProject(actor, p) || actor.roleIds.includes(p.access_role_id);
}

export function canEditTask(actor: Actor, t: Task, p: Project) {
  if (!canSeeProject(actor, p)) return false;
  return t.assignee_id === actor.userId || t.created_by === actor.userId || canManageProject(actor, p);
}

export function canDeleteTask(actor: Actor, t: Task, p: Project) {
  if (!canSeeProject(actor, p)) return false;
  return t.created_by === actor.userId || canManageProject(actor, p);
}

export function ensure(ok: boolean, msg?: string) {
  if (!ok) throw forbidden(msg);
}

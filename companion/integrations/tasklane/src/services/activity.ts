import { getDb, now } from "../db/index.js";

export function logActivity(guildId: string, projectId: number | null, taskId: number | null, actorId: string, action: string, detail: unknown = {}) {
  getDb().prepare("INSERT INTO activity (guild_id, project_id, task_id, actor_id, action, detail, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)")
    .run(guildId, projectId, taskId, actorId, action, JSON.stringify(detail ?? {}), now());
}

export interface ActivityRow { id: number; project_id: number | null; task_id: number | null; actor_id: string; action: string; detail: string; created_at: number }

export function recentActivity(projectId: number, sinceMs: number, limit = 200): ActivityRow[] {
  return getDb().prepare("SELECT * FROM activity WHERE project_id = ? AND created_at >= ? ORDER BY created_at DESC LIMIT ?").all(projectId, sinceMs, limit) as unknown as ActivityRow[];
}

/** Retention: drop activity older than each guild's plan allows. */
export function pruneActivity(retentionDaysFor: (guildId: string) => number) {
  const guilds = getDb().prepare("SELECT DISTINCT guild_id FROM activity").all() as { guild_id: string }[];
  for (const { guild_id } of guilds) {
    getDb().prepare("DELETE FROM activity WHERE guild_id = ? AND created_at < ?").run(guild_id, now() - retentionDaysFor(guild_id) * 86_400_000);
  }
}

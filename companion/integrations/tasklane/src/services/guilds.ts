import { getDb, now } from "../db/index.js";
import type { Guild, User } from "./types.js";
import { isValidTimeZone } from "../util/time.js";
import { UserError } from "./errors.js";

export function ensureGuild(id: string, name = ""): Guild {
  const db = getDb();
  db.prepare(
    `INSERT INTO guilds (id, name, created_at) VALUES (?, ?, ?)
     ON CONFLICT(id) DO UPDATE SET name = CASE WHEN excluded.name != '' THEN excluded.name ELSE guilds.name END, left_at = NULL`,
  ).run(id, name, now());
  return getGuild(id)!;
}

export function getGuild(id: string): Guild | undefined {
  return getDb().prepare("SELECT * FROM guilds WHERE id = ?").get(id) as Guild | undefined;
}

export function updateGuild(id: string, patch: Partial<Pick<Guild, "timezone" | "pm_role_id" | "default_updates_channel_id" | "digest_channel_id" | "ai_mode" | "ai_key_enc">>) {
  if (patch.timezone !== undefined && !isValidTimeZone(patch.timezone)) throw new UserError(`Unknown time zone "${patch.timezone}". Use a name like Europe/London or America/New_York.`);
  const keys = Object.keys(patch) as (keyof typeof patch)[];
  if (!keys.length) return;
  getDb().prepare(`UPDATE guilds SET ${keys.map((k) => `${k} = ?`).join(", ")} WHERE id = ?`).run(...keys.map((k) => patch[k] ?? null), id);
}

/** The bot was removed: schedule deletion (see purgeLeftGuilds). */
export function markGuildLeft(id: string) {
  getDb().prepare("UPDATE guilds SET left_at = ? WHERE id = ?").run(now(), id);
}

export const GUILD_RETENTION_AFTER_LEAVE_MS = 30 * 86_400_000;

export function purgeLeftGuilds(): number {
  const cutoff = now() - GUILD_RETENTION_AFTER_LEAVE_MS;
  const ids = getDb().prepare("SELECT id FROM guilds WHERE left_at IS NOT NULL AND left_at < ?").all(cutoff) as { id: string }[];
  for (const { id } of ids) {
    getDb().prepare("DELETE FROM reminders WHERE guild_id = ?").run(id);
    getDb().prepare("DELETE FROM guilds WHERE id = ?").run(id); // cascades to projects, tasks, standups...
  }
  return ids.length;
}

export function ensureUser(id: string, username = ""): User {
  getDb().prepare(
    `INSERT INTO users (id, username, created_at) VALUES (?, ?, ?)
     ON CONFLICT(id) DO UPDATE SET username = CASE WHEN excluded.username != '' THEN excluded.username ELSE users.username END`,
  ).run(id, username, now());
  return getUser(id)!;
}

export function getUser(id: string): User | undefined {
  return getDb().prepare("SELECT * FROM users WHERE id = ?").get(id) as User | undefined;
}

export type UserSettings = Partial<Pick<User,
  "timezone" | "alert_assigned" | "alert_due_soon" | "alert_overdue" | "alert_comments" | "alert_status" |
  "due_soon_hours" | "digest_frequency" | "digest_hour" | "quiet_start" | "quiet_end" | "dm_failed_at">>;

export function updateUser(id: string, patch: UserSettings) {
  if (patch.timezone && !isValidTimeZone(patch.timezone)) throw new UserError(`Unknown time zone "${patch.timezone}". Use a name like Europe/London or America/New_York.`);
  for (const k of ["digest_hour", "quiet_start", "quiet_end"] as const) {
    const v = patch[k];
    if (v !== undefined && v !== null && (v < 0 || v > 23)) throw new UserError(`${k.replace("_", " ")} must be an hour from 0 to 23.`);
  }
  if (patch.due_soon_hours !== undefined && (patch.due_soon_hours < 1 || patch.due_soon_hours > 168)) throw new UserError("Due-soon lead time must be 1–168 hours.");
  ensureUser(id);
  const keys = Object.keys(patch) as (keyof UserSettings)[];
  if (!keys.length) return;
  getDb().prepare(`UPDATE users SET ${keys.map((k) => `${k} = ?`).join(", ")} WHERE id = ?`).run(...keys.map((k) => patch[k] ?? null), id);
}

/** Time zone for a person: their own, else the server's, else UTC. */
export function tzFor(userId: string | null, guildId?: string | null): string {
  const u = userId ? getUser(userId) : undefined;
  if (u?.timezone) return u.timezone;
  const g = guildId ? getGuild(guildId) : undefined;
  return g?.timezone ?? "UTC";
}

/** Remember that a person is in a server (a hint only: access is always re-checked live). */
export function noteMembership(userId: string, guildId: string) {
  getDb().prepare("INSERT INTO user_guilds (user_id, guild_id, seen_at) VALUES (?, ?, ?) ON CONFLICT(user_id, guild_id) DO UPDATE SET seen_at = excluded.seen_at").run(userId, guildId, now());
}

export function knownGuildsOf(userId: string): string[] {
  return (getDb().prepare("SELECT guild_id FROM user_guilds WHERE user_id = ? ORDER BY seen_at DESC LIMIT 200").all(userId) as { guild_id: string }[]).map((r) => r.guild_id);
}

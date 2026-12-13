import { getDb, now } from "../db/index.js";
import { UserError } from "./errors.js";

export interface Reminder { id: number; user_id: string; guild_id: string | null; task_id: number | null; text: string; remind_at: number; sent_at: number | null; created_at: number }

const MAX_OPEN_REMINDERS = 50;

export function createReminder(userId: string, input: { text: string; remindAt: number; guildId?: string | null; taskId?: number | null }): Reminder {
  const text = input.text.trim().slice(0, 500);
  if (!text) throw new UserError("What should I remind you about?");
  if (input.remindAt < now() - 60_000) throw new UserError("That time is in the past.");
  if (input.remindAt > now() + 366 * 86_400_000) throw new UserError("Reminders can be at most a year ahead.");
  const open = (getDb().prepare("SELECT COUNT(*) AS n FROM reminders WHERE user_id = ? AND sent_at IS NULL").get(userId) as { n: number }).n;
  if (open >= MAX_OPEN_REMINDERS) throw new UserError(`You have ${open} pending reminders, which is the maximum. Cancel some with /remind list.`);
  const r = getDb().prepare("INSERT INTO reminders (user_id, guild_id, task_id, text, remind_at, created_at) VALUES (?, ?, ?, ?, ?, ?)")
    .run(userId, input.guildId ?? null, input.taskId ?? null, text, input.remindAt, now());
  return getDb().prepare("SELECT * FROM reminders WHERE id = ?").get(Number(r.lastInsertRowid)) as unknown as Reminder;
}

export function listReminders(userId: string): Reminder[] {
  return getDb().prepare("SELECT * FROM reminders WHERE user_id = ? AND sent_at IS NULL ORDER BY remind_at LIMIT 25").all(userId) as unknown as Reminder[];
}

export function cancelReminder(userId: string, id: number): boolean {
  return Number(getDb().prepare("DELETE FROM reminders WHERE id = ? AND user_id = ? AND sent_at IS NULL").run(id, userId).changes) > 0;
}

export function snoozeReminder(userId: string, id: number, untilMs: number): boolean {
  return Number(getDb().prepare("UPDATE reminders SET remind_at = ?, sent_at = NULL WHERE id = ? AND user_id = ?").run(untilMs, id, userId).changes) > 0;
}

export function dueReminders(at = now()): Reminder[] {
  return getDb().prepare("SELECT * FROM reminders WHERE sent_at IS NULL AND remind_at <= ? ORDER BY remind_at LIMIT 200").all(at) as unknown as Reminder[];
}

export function markReminderSent(id: number) {
  getDb().prepare("UPDATE reminders SET sent_at = ? WHERE id = ?").run(now(), id);
}

/** Dedupe helper for alerts: returns true the first time a key is claimed. */
export function claimAlert(key: string): boolean {
  return Number(getDb().prepare("INSERT INTO alerts_sent (key, sent_at) VALUES (?, ?) ON CONFLICT(key) DO NOTHING").run(key, now()).changes) > 0;
}

export function pruneAlerts(olderThanMs = 60 * 86_400_000) {
  getDb().prepare("DELETE FROM alerts_sent WHERE sent_at < ?").run(now() - olderThanMs);
  getDb().prepare("DELETE FROM reminders WHERE sent_at IS NOT NULL AND sent_at < ?").run(now() - olderThanMs);
}

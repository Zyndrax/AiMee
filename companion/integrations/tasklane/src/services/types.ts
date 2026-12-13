export const STATUSES = ["todo", "in_progress", "review", "blocked", "done"] as const;
export const PRIORITIES = ["low", "normal", "high", "urgent"] as const;
export const RECURRENCES = ["daily", "weekly", "monthly"] as const;
export type Status = (typeof STATUSES)[number];
export type Priority = (typeof PRIORITIES)[number];
export type Recurrence = (typeof RECURRENCES)[number];

export const STATUS_LABEL: Record<Status, string> = {
  todo: "To do", in_progress: "In progress", review: "In review", blocked: "Blocked", done: "Done",
};
export const STATUS_EMOJI: Record<Status, string> = {
  todo: "⬜", in_progress: "🔵", review: "🟣", blocked: "🟥", done: "✅",
};
export const PRIORITY_EMOJI: Record<Priority, string> = { low: "▫️", normal: "🔹", high: "🔸", urgent: "🔺" };

/**
 * Who is acting, as seen by Discord. Adapters build this from a live guild member, so
 * permission checks always reflect current roles.
 */
export interface Actor {
  userId: string;
  guildId: string;
  /** Has Manage Server (or Administrator) in this guild. */
  isAdmin: boolean;
  roleIds: string[];
}

export interface Guild {
  id: string; name: string; timezone: string; pm_role_id: string | null;
  default_updates_channel_id: string | null; digest_channel_id: string | null;
  ai_mode: "off" | "byok" | "hosted"; ai_key_enc: string | null; left_at: number | null; created_at: number;
}

export interface User {
  id: string; username: string; timezone: string | null;
  alert_assigned: number; alert_due_soon: number; alert_overdue: number; alert_comments: number; alert_status: number;
  due_soon_hours: number; digest_frequency: "off" | "daily" | "weekly"; digest_hour: number;
  quiet_start: number | null; quiet_end: number | null; dm_failed_at: number | null; created_at: number;
}

export interface Project {
  id: number; guild_id: string; name: string; description: string;
  updates_channel_id: string | null; access_role_id: string | null; lead_id: string | null;
  archived: number; created_by: string; created_at: number; updated_at: number;
}

export interface Task {
  id: number; guild_id: string; project_id: number; number: number; title: string; description: string;
  status: Status; priority: Priority; assignee_id: string | null; due_at: number | null; labels: string;
  recurrence: Recurrence | null; created_by: string; completed_at: number | null; created_at: number; updated_at: number;
}

export interface Comment { id: number; task_id: number; author_id: string; body: string; created_at: number }

export const labelsOf = (t: Task): string[] => {
  try { return JSON.parse(t.labels); } catch { return []; }
};

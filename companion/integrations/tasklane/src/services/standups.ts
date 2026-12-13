import { getDb, now } from "../db/index.js";
import type { Actor } from "./types.js";
import { canManageProjects, ensure } from "./access.js";
import { UserError } from "./errors.js";
import { limitsOf } from "./entitlements.js";
import { getProject } from "./projects.js";
import { ensureGuild, getGuild } from "./guilds.js";
import { localDate, localParts } from "../util/time.js";

export interface Standup {
  id: number; guild_id: string; project_id: number | null; channel_id: string; time: string; days: number;
  questions: string; participants: string; role_id: string | null; active: number; created_by: string; created_at: number;
}
export interface StandupRun { id: number; standup_id: number; run_date: string; opened_at: number; closes_at: number; summarized_at: number | null }

export const DEFAULT_QUESTIONS = ["What did you finish since last time?", "What are you working on next?", "Anything blocking you?"];
export const WEEKDAY_NAMES = ["sun", "mon", "tue", "wed", "thu", "fri", "sat"];
/** How long a standup stays open for answers. */
export const STANDUP_WINDOW_MS = 4 * 3_600_000;

export function parseDays(input: string): number {
  const s = input.trim().toLowerCase();
  if (s === "weekdays") return 0b0111110;
  if (s === "daily" || s === "every day" || s === "everyday") return 0b1111111;
  let mask = 0;
  for (const part of s.split(/[\s,]+/).filter(Boolean)) {
    const i = WEEKDAY_NAMES.indexOf(part.slice(0, 3));
    if (i < 0) throw new UserError(`Unknown day "${part}". Use e.g. "weekdays", "daily" or "mon,wed,fri".`);
    mask |= 1 << i;
  }
  if (!mask) throw new UserError("Pick at least one day.");
  return mask;
}

export const daysLabel = (mask: number) =>
  mask === 0b0111110 ? "weekdays" : mask === 0b1111111 ? "every day" : WEEKDAY_NAMES.filter((_, i) => mask & (1 << i)).join(", ");

export function createStandup(actor: Actor, input: {
  channelId: string; time: string; days: string; projectRef?: string | null; questions?: string[]; participantIds?: string[]; roleId?: string | null;
}): Standup {
  ensure(canManageProjects(actor), "Only server managers or the PM role can set up standups.");
  ensureGuild(actor.guildId);
  if (!/^([01]?\d|2[0-3]):[0-5]\d$/.test(input.time)) throw new UserError('Time must be HH:MM in 24-hour form, e.g. "09:30".');
  const count = (getDb().prepare("SELECT COUNT(*) AS n FROM standups WHERE guild_id = ? AND active = 1").get(actor.guildId) as { n: number }).n;
  const limit = limitsOf(actor.guildId).standups;
  if (count >= limit) throw new UserError(`This server's plan allows ${limit} standup${limit === 1 ? "" : "s"}. Use /premium for more.`, "limit");
  const participants = [...new Set(input.participantIds ?? [])].slice(0, 50);
  if (!participants.length && !input.roleId) throw new UserError("Choose who takes part: some people, a role, or both.");
  const questions = (input.questions?.length ? input.questions : DEFAULT_QUESTIONS).map((q) => q.trim().slice(0, 45)).filter(Boolean).slice(0, 5);
  const projectId = input.projectRef ? getProject(actor, input.projectRef).id : null;
  const [h, m] = input.time.split(":").map(Number);
  const r = getDb().prepare(
    `INSERT INTO standups (guild_id, project_id, channel_id, time, days, questions, participants, role_id, created_by, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
  ).run(actor.guildId, projectId, input.channelId, `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}`, parseDays(input.days),
    JSON.stringify(questions), JSON.stringify(participants), input.roleId ?? null, actor.userId, now());
  return getStandup(Number(r.lastInsertRowid))!;
}

export const getStandup = (id: number) => getDb().prepare("SELECT * FROM standups WHERE id = ?").get(id) as Standup | undefined;
export const listStandups = (guildId: string) => getDb().prepare("SELECT * FROM standups WHERE guild_id = ? AND active = 1 ORDER BY id").all(guildId) as unknown as Standup[];

export function deleteStandup(actor: Actor, id: number) {
  ensure(canManageProjects(actor), "Only server managers or the PM role can remove standups.");
  const n = getDb().prepare("UPDATE standups SET active = 0 WHERE id = ? AND guild_id = ?").run(id, actor.guildId).changes;
  if (!n) throw new UserError("No such standup on this server.");
}

/** Open today's run for each standup whose time has come (within the last hour; no catch-up after long downtime). */
export function openDueRuns(at = now()): { standup: Standup; run: StandupRun }[] {
  const out: { standup: Standup; run: StandupRun }[] = [];
  const rows = getDb().prepare("SELECT s.* FROM standups s JOIN guilds g ON g.id = s.guild_id WHERE s.active = 1 AND g.left_at IS NULL").all() as unknown as Standup[];
  for (const s of rows) {
    const tz = getGuild(s.guild_id)?.timezone ?? "UTC";
    const p = localParts(at, tz);
    if (!(s.days & (1 << p.weekday))) continue;
    const [h, m] = s.time.split(":").map(Number);
    const minutesLate = p.hour * 60 + p.minute - (h * 60 + m);
    if (minutesLate < 0 || minutesLate > 60) continue;
    const date = localDate(at, tz);
    const r = getDb().prepare("INSERT INTO standup_runs (standup_id, run_date, opened_at, closes_at) VALUES (?, ?, ?, ?) ON CONFLICT DO NOTHING")
      .run(s.id, date, at, at + STANDUP_WINDOW_MS);
    if (Number(r.changes)) out.push({ standup: s, run: getDb().prepare("SELECT * FROM standup_runs WHERE id = ?").get(Number(r.lastInsertRowid)) as unknown as StandupRun });
  }
  return out;
}

/** Start a run right now (manual "/standup run"). */
export function openRunNow(actor: Actor, standupId: number): { standup: Standup; run: StandupRun } {
  ensure(canManageProjects(actor), "Only server managers or the PM role can start a standup.");
  const s = getStandup(standupId);
  if (!s || s.guild_id !== actor.guildId || !s.active) throw new UserError("No such standup on this server.");
  const at = now();
  const r = getDb().prepare("INSERT INTO standup_runs (standup_id, run_date, opened_at, closes_at) VALUES (?, ?, ?, ?)")
    .run(s.id, `manual-${at}`, at, at + STANDUP_WINDOW_MS);
  return { standup: s, run: getDb().prepare("SELECT * FROM standup_runs WHERE id = ?").get(Number(r.lastInsertRowid)) as unknown as StandupRun };
}

export const getRun = (id: number) => getDb().prepare("SELECT * FROM standup_runs WHERE id = ?").get(id) as StandupRun | undefined;

export function recordAnswer(runId: number, userId: string, answers: string[]) {
  const run = getRun(runId);
  if (!run) throw new UserError("That standup no longer exists.");
  if (run.summarized_at || run.closes_at < now()) throw new UserError("This standup has closed. Your answer wasn't recorded.");
  getDb().prepare(
    `INSERT INTO standup_answers (run_id, user_id, answers, created_at) VALUES (?, ?, ?, ?)
     ON CONFLICT(run_id, user_id) DO UPDATE SET answers = excluded.answers, created_at = excluded.created_at`,
  ).run(runId, userId, JSON.stringify(answers.map((a) => a.trim().slice(0, 1000))), now());
}

export function runsToSummarize(at = now()): { standup: Standup; run: StandupRun; answers: { user_id: string; answers: string[] }[] }[] {
  const runs = getDb().prepare("SELECT * FROM standup_runs WHERE summarized_at IS NULL AND closes_at <= ?").all(at) as unknown as StandupRun[];
  return runs.map((run) => ({
    run,
    standup: getStandup(run.standup_id)!,
    answers: (getDb().prepare("SELECT user_id, answers FROM standup_answers WHERE run_id = ? ORDER BY created_at").all(run.id) as { user_id: string; answers: string }[])
      .map((a) => ({ user_id: a.user_id, answers: JSON.parse(a.answers) as string[] })),
  })).filter((x) => x.standup);
}

export function markSummarized(runId: number) {
  getDb().prepare("UPDATE standup_runs SET summarized_at = ? WHERE id = ?").run(now(), runId);
}

/** Close a run early so the scheduler summarises it on the next tick. */
export function closeRun(runId: number) {
  getDb().prepare("UPDATE standup_runs SET closes_at = ? WHERE id = ? AND summarized_at IS NULL").run(now(), runId);
}

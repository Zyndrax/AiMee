import { type Client, EmbedBuilder } from "discord.js";
import { getDb, now } from "./db/index.js";
import { getGuild, getUser, purgeLeftGuilds, tzFor } from "./services/guilds.js";
import { claimAlert, dueReminders, markReminderSent, pruneAlerts } from "./services/reminders.js";
import { openDueRuns, runsToSummarize } from "./services/standups.js";
import { limitsOf } from "./services/entitlements.js";
import { pruneActivity } from "./services/activity.js";
import { projectStats } from "./services/projects.js";
import type { Project, Task, User } from "./services/types.js";
import { localDate, localParts } from "./util/time.js";
import { flushPendingDms, sendDm } from "./bot/notify.js";
import { postStandupSummary, sendStandupPrompts } from "./bot/jobs.js";
import { COLOR, escapeMd, progressBar, snoozeButtons, taskButtons, taskEmbed, taskLine } from "./bot/ui.js";

const DAY = 86_400_000;
const recentlyFailed = (u?: User) => !!u?.dm_failed_at && now() - u.dm_failed_at < DAY;

async function remindersJob(client: Client) {
  for (const r of dueReminders()) {
    markReminderSent(r.id);
    await sendDm(client, r.user_id, {
      content: `⏰ **Reminder:** ${escapeMd(r.text)}`,
      components: r.task_id && r.guild_id
        ? snoozeButtons("task", r.guild_id, (getDb().prepare("SELECT number FROM tasks WHERE id = ?").get(r.task_id) as { number: number } | undefined)?.number ?? 0)
        : snoozeButtons("reminder", r.guild_id ?? "0", r.id),
    });
  }
}

type DueRow = Task & { project_name: string } & Pick<User, "due_soon_hours" | "alert_due_soon" | "alert_overdue" | "digest_hour">;

async function dueJob(client: Client) {
  const t = now();
  const rows = getDb().prepare(
    `SELECT t.*, p.name AS project_name, COALESCE(u.due_soon_hours, 24) AS due_soon_hours, COALESCE(u.alert_due_soon, 1) AS alert_due_soon,
            COALESCE(u.alert_overdue, 1) AS alert_overdue, COALESCE(u.digest_hour, 9) AS digest_hour
     FROM tasks t JOIN projects p ON p.id = t.project_id JOIN guilds g ON g.id = t.guild_id LEFT JOIN users u ON u.id = t.assignee_id
     WHERE t.status != 'done' AND t.assignee_id IS NOT NULL AND t.due_at IS NOT NULL AND t.due_at < ? AND p.archived = 0 AND g.left_at IS NULL
     ORDER BY t.due_at LIMIT 2000`,
  ).all(t + 7 * DAY) as unknown as DueRow[];

  for (const row of rows) {
    const assignee = row.assignee_id!;
    if (recentlyFailed(getUser(assignee))) continue;
    const project = getDb().prepare("SELECT * FROM projects WHERE id = ?").get(row.project_id) as unknown as Project;
    if (row.due_at! >= t) {
      if (!row.alert_due_soon || row.due_at! - t > row.due_soon_hours * 3_600_000) continue;
      if (!claimAlert(`due_soon:${row.id}:${row.due_at}`)) continue;
      await sendDm(client, assignee, { content: `⏳ Due soon in **${escapeMd(row.project_name)}**:`, embeds: [taskEmbed(row, project)], components: taskButtons(row) });
    } else {
      if (!row.alert_overdue) continue;
      const tz = tzFor(assignee, row.guild_id);
      const first = claimAlert(`overdue:${row.id}:${row.due_at}:first`);
      // After the first alert, nudge at most once a day, at the person's digest hour or later.
      if (!first && (localParts(t, tz).hour < row.digest_hour || !claimAlert(`overdue:${row.id}:${row.due_at}:${localDate(t, tz)}`))) continue;
      if (first) claimAlert(`overdue:${row.id}:${row.due_at}:${localDate(t, tz)}`);
      await sendDm(client, assignee, { content: `⚠️ Overdue in **${escapeMd(row.project_name)}**:`, embeds: [taskEmbed(row, project)], components: [...taskButtons(row), ...snoozeButtons("task", row.guild_id, row.number)].slice(0, 5) });
    }
  }
}

async function digestJob(client: Client) {
  const t = now();
  const users = getDb().prepare(
    `SELECT DISTINCT u.* FROM users u JOIN tasks t ON t.assignee_id = u.id AND t.status != 'done' WHERE u.digest_frequency != 'off'`,
  ).all() as unknown as User[];
  for (const u of users) {
    if (recentlyFailed(u)) continue;
    const tz = tzFor(u.id);
    const p = localParts(t, tz);
    if (p.hour !== u.digest_hour) continue;
    const isMonday = p.weekday === 1;
    if (u.digest_frequency === "weekly" && !isMonday) continue;
    if (!claimAlert(`digest:${u.id}:${localDate(t, tz)}`)) continue;
    let tasks = getDb().prepare(
      `SELECT t.*, p.name AS project_name FROM tasks t JOIN projects p ON p.id = t.project_id JOIN guilds g ON g.id = t.guild_id
       WHERE t.assignee_id = ? AND t.status != 'done' AND p.archived = 0 AND g.left_at IS NULL ORDER BY t.due_at IS NULL, t.due_at LIMIT 60`,
    ).all(u.id) as unknown as (Task & { project_name: string })[];
    // Daily digests are a premium feature of the server the task lives in; Mondays include everything.
    if (u.digest_frequency === "daily" && !isMonday) tasks = tasks.filter((x) => limitsOf(x.guild_id).dailyDigest);
    if (!tasks.length) continue;
    const overdue = tasks.filter((x) => x.due_at && x.due_at < t);
    const today = tasks.filter((x) => x.due_at && x.due_at >= t && x.due_at < t + DAY);
    const rest = tasks.filter((x) => !overdue.includes(x) && !today.includes(x));
    const section = (title: string, list: typeof tasks) => (list.length ? `**${title}**\n${list.slice(0, 15).map((x) => taskLine(x, { showProject: true })).join("\n")}\n` : "");
    await sendDm(client, u.id, {
      embeds: [new EmbedBuilder().setColor(COLOR.brand).setTitle(`☀️ Your ${isMonday ? "week" : "day"}`)
        .setDescription((section("Overdue", overdue) + section("Due in the next 24h", today) + section("Also on your plate", rest)).slice(0, 4000))
        .setFooter({ text: "Change this with /alerts set digest:..." })],
    });
  }
}

async function standupJob(client: Client) {
  for (const { standup, run } of openDueRuns()) await sendStandupPrompts(client, standup, run);
  for (const { standup, run, answers } of runsToSummarize()) await postStandupSummary(client, standup, run, answers);
}

async function serverDigestJob(client: Client) {
  const guilds = getDb().prepare("SELECT id FROM guilds WHERE digest_channel_id IS NOT NULL AND left_at IS NULL").all() as { id: string }[];
  for (const { id } of guilds) {
    const g = getGuild(id)!;
    if (!limitsOf(id).serverDigest) continue;
    const p = localParts(now(), g.timezone);
    if (p.weekday !== 1 || p.hour !== 9) continue;
    if (!claimAlert(`gdigest:${id}:${localDate(now(), g.timezone)}`)) continue;
    const projects = getDb().prepare("SELECT * FROM projects WHERE guild_id = ? AND archived = 0 AND access_role_id IS NULL ORDER BY name").all(id) as unknown as Project[];
    if (!projects.length) continue;
    const lines = projects.slice(0, 25).map((pr) => {
      const s = projectStats(pr.id);
      return `📁 **${escapeMd(pr.name)}** ${progressBar(s.progress, 8)} · ${s.open} open${s.overdue ? ` · ⚠️ ${s.overdue} overdue` : ""}${s.blocked ? ` · 🟥 ${s.blocked} blocked` : ""}`;
    });
    const ch = await client.channels.fetch(g.digest_channel_id!).catch(() => null);
    if (ch?.isSendable()) await ch.send({ embeds: [new EmbedBuilder().setColor(COLOR.brand).setTitle("📅 Weekly project digest").setDescription(lines.join("\n").slice(0, 4000)).setFooter({ text: "Projects restricted to a role are left out. Use /summary for details." })], allowedMentions: { parse: [] } }).catch(() => undefined);
  }
}

let lastHousekeeping = 0;
function housekeeping() {
  if (now() - lastHousekeeping < 3_600_000) return;
  lastHousekeeping = now();
  const purged = purgeLeftGuilds();
  if (purged) console.log(`[housekeeping] deleted data for ${purged} servers that removed the bot 30+ days ago`);
  pruneAlerts();
  pruneActivity((g) => limitsOf(g).activityRetentionDays);
  getDb().prepare("DELETE FROM web_sessions WHERE expires_at < ?").run(now());
}

export function startScheduler(client: Client) {
  let running = false;
  const tick = async () => {
    if (running) return;
    running = true;
    for (const [name, job] of [
      ["reminders", remindersJob], ["due", dueJob], ["digest", digestJob], ["standups", standupJob],
      ["server-digest", serverDigestJob], ["pending-dms", flushPendingDms],
    ] as const) {
      try { await job(client); } catch (e) { console.error(`[scheduler] ${name} failed:`, e); }
    }
    try { housekeeping(); } catch (e) { console.error("[scheduler] housekeeping failed:", e); }
    running = false;
  };
  const timer = setInterval(tick, 60_000);
  setTimeout(tick, 5_000);
  return () => clearInterval(timer);
}

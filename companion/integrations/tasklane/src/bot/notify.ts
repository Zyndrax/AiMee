import { type Client, DiscordAPIError, type MessageCreateOptions, RESTJSONErrorCodes } from "discord.js";
import { getDb, now } from "../db/index.js";
import { getGuild, getUser, tzFor, updateUser } from "../services/guilds.js";
import { events } from "../services/events.js";
import type { Project, Task } from "../services/types.js";
import { STATUS_EMOJI, STATUS_LABEL } from "../services/types.js";
import { inQuietHours, localParts, zonedToUtc } from "../util/time.js";
import { escapeMd, mention, NO_PINGS, taskButtons, taskEmbed } from "./ui.js";

type DmPayload = Pick<MessageCreateOptions, "content" | "embeds" | "components" | "files">;

/** When quiet hours end for this person, or null if they're not in quiet hours now. */
function quietUntil(userId: string): number | null {
  const u = getUser(userId);
  if (!u || u.quiet_start === null || u.quiet_end === null) return null;
  const tz = tzFor(userId);
  const p = localParts(now(), tz);
  if (!inQuietHours(p.hour, u.quiet_start, u.quiet_end)) return null;
  const endToday = zonedToUtc(p.year, p.month, p.day, u.quiet_end, 0, tz);
  return endToday > now() ? endToday : zonedToUtc(p.year, p.month, p.day + 1, u.quiet_end, 0, tz);
}

/**
 * DM a person. Respects quiet hours (queues the message), records closed DMs so we stop
 * trying, and never pings anyone from inside the text.
 */
export async function sendDm(client: Client, userId: string, payload: DmPayload, opts: { bypassQuiet?: boolean } = {}): Promise<boolean> {
  if (userId === "0") return false;
  const u = getUser(userId);
  if (!opts.bypassQuiet && !payload.files) {
    const until = quietUntil(userId);
    if (until) {
      getDb().prepare("INSERT INTO pending_dms (user_id, payload, deliver_at, created_at) VALUES (?, ?, ?, ?)").run(userId, JSON.stringify(payload), until, now());
      return true;
    }
  }
  try {
    const user = await client.users.fetch(userId);
    if (user.bot) return false;
    await user.send({ ...payload, ...NO_PINGS });
    if (u?.dm_failed_at) updateUser(userId, { dm_failed_at: null });
    return true;
  } catch (e) {
    if (e instanceof DiscordAPIError && (e.code === RESTJSONErrorCodes.CannotSendMessagesToThisUser || e.code === RESTJSONErrorCodes.UnknownUser)) {
      if (u) updateUser(userId, { dm_failed_at: now() });
      return false;
    }
    console.error("[dm] failed:", e);
    return false;
  }
}

/** Deliver DMs that were held back by quiet hours. */
export async function flushPendingDms(client: Client) {
  const rows = getDb().prepare("SELECT * FROM pending_dms WHERE deliver_at <= ? ORDER BY id LIMIT 200").all(now()) as { id: number; user_id: string; payload: string }[];
  for (const r of rows) {
    getDb().prepare("DELETE FROM pending_dms WHERE id = ?").run(r.id);
    await sendDm(client, r.user_id, JSON.parse(r.payload), { bypassQuiet: true });
  }
}

/** A user (or a recently failed DM) is skipped for event alerts. */
function wants(userId: string | null, flag: "alert_assigned" | "alert_comments" | "alert_status", actorId: string): userId is string {
  if (!userId || userId === actorId || userId === "0") return false;
  const u = getUser(userId);
  if (!u) return true; // defaults are on
  if (u.dm_failed_at && now() - u.dm_failed_at < 86_400_000) return false;
  return !!u[flag];
}

async function postUpdate(client: Client, p: Project, content: string, t?: Task) {
  const channelId = p.updates_channel_id ?? getGuild(p.guild_id)?.default_updates_channel_id;
  if (!channelId) return;
  try {
    const ch = await client.channels.fetch(channelId);
    if (ch?.isSendable()) await ch.send({ content, components: t ? taskButtons(t) : [], ...NO_PINGS });
  } catch (e) {
    console.warn(`[updates] can't post to ${channelId}:`, (e as Error).message);
  }
}

const ref = (t: Task, p: Project) => `**#${t.number}** ${escapeMd(t.title)} · _${escapeMd(p.name)}_`;

export function registerNotifications(client: Client) {
  events.onEvent("task.created", async ({ task: t, project: p, actorId }) => {
    await postUpdate(client, p, `🆕 ${ref(t, p)} added by ${mention(actorId)}${t.assignee_id ? ` for ${mention(t.assignee_id)}` : ""}`, t);
    if (wants(t.assignee_id, "alert_assigned", actorId)) {
      await sendDm(client, t.assignee_id, { content: `📌 ${mention(actorId)} assigned you a task in **${escapeMd(p.name)}**:`, embeds: [taskEmbed(t, p)], components: taskButtons(t) });
    }
  });

  events.onEvent("task.updated", async ({ task: t, project: p, actorId, changes }) => {
    if (changes.assignee_id && wants(t.assignee_id, "alert_assigned", actorId)) {
      await sendDm(client, t.assignee_id, { content: `📌 ${mention(actorId)} assigned you a task in **${escapeMd(p.name)}**:`, embeds: [taskEmbed(t, p)], components: taskButtons(t) });
    }
    if (changes.status) {
      const s = t.status;
      await postUpdate(client, p, `${STATUS_EMOJI[s]} ${ref(t, p)} → **${STATUS_LABEL[s]}** (by ${mention(actorId)})`, s === "done" ? undefined : t);
      if (wants(t.created_by, "alert_status", actorId) && t.created_by !== t.assignee_id) {
        await sendDm(client, t.created_by, { content: `${STATUS_EMOJI[s]} A task you created is now **${STATUS_LABEL[s]}**: ${ref(t, p)}` });
      }
      if (s === "blocked" && p.lead_id && wants(p.lead_id, "alert_status", actorId)) {
        await sendDm(client, p.lead_id, { content: `🟥 Blocked in **${escapeMd(p.name)}**: ${ref(t, p)}`, embeds: [taskEmbed(t, p)] });
      }
    } else if (changes.assignee_id) {
      await postUpdate(client, p, `👤 ${ref(t, p)} → ${mention(t.assignee_id)}`);
    }
  });

  events.onEvent("comment.added", async ({ task: t, project: p, actorId, body }) => {
    const text = `💬 ${mention(actorId)} commented on ${ref(t, p)}:\n> ${escapeMd(body.slice(0, 500)).replace(/\n/g, "\n> ")}`;
    const targets = new Set([t.assignee_id, t.created_by].filter((id): id is string => wants(id, "alert_comments", actorId)));
    for (const id of targets) await sendDm(client, id, { content: text, components: taskButtons(t) });
  });

  events.onEvent("task.deleted", async ({ task: t, project: p, actorId }) => {
    await postUpdate(client, p, `🗑️ ${ref(t, p)} deleted by ${mention(actorId)}`);
  });
}

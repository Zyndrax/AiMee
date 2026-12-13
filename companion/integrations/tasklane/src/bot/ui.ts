import { ActionRowBuilder, ButtonBuilder, ButtonStyle, EmbedBuilder } from "discord.js";
import { config } from "../config.js";
import { type Project, type Task, labelsOf, PRIORITY_EMOJI, STATUS_EMOJI, STATUS_LABEL } from "../services/types.js";
import type { ProjectStats } from "../services/projects.js";
import { discordTime } from "../util/time.js";
import type { Comment } from "../services/types.js";

export const COLOR = { brand: 0x5865f2, ok: 0x57f287, warn: 0xfee75c, danger: 0xed4245, muted: 0x99aab5 };

export const mention = (id: string | null) => (id && id !== "0" ? `<@${id}>` : id === "0" ? "deleted user" : "unassigned");

export function dueText(t: Task, at = Date.now()): string {
  if (!t.due_at) return "";
  const late = t.status !== "done" && t.due_at < at;
  return `${late ? "⚠️ overdue " : ""}${discordTime(t.due_at, "R")}`;
}

export function taskLine(t: Task & { project_name?: string }, opts: { showProject?: boolean } = {}): string {
  const bits = [`${STATUS_EMOJI[t.status]} **#${t.number}** ${escapeMd(t.title)}`];
  if (t.priority !== "normal") bits.push(PRIORITY_EMOJI[t.priority]);
  if (t.assignee_id) bits.push(`· ${mention(t.assignee_id)}`);
  if (t.due_at) bits.push(`· ${dueText(t)}`);
  if (opts.showProject && t.project_name) bits.push(`· _${escapeMd(t.project_name)}_`);
  return bits.join(" ");
}

export function taskEmbed(t: Task, p: Project, comments: Comment[] = []): EmbedBuilder {
  const e = new EmbedBuilder()
    .setColor(t.status === "done" ? COLOR.ok : t.status === "blocked" ? COLOR.danger : t.due_at && t.due_at < Date.now() ? COLOR.warn : COLOR.brand)
    .setTitle(`#${t.number} · ${t.title}`.slice(0, 256))
    .setFooter({ text: `${p.name} · created` })
    .setTimestamp(t.created_at)
    .addFields(
      { name: "Status", value: `${STATUS_EMOJI[t.status]} ${STATUS_LABEL[t.status]}`, inline: true },
      { name: "Priority", value: `${PRIORITY_EMOJI[t.priority]} ${t.priority}`, inline: true },
      { name: "Assignee", value: mention(t.assignee_id), inline: true },
    );
  if (t.description) e.setDescription(t.description.slice(0, 2000));
  if (t.due_at) e.addFields({ name: "Due", value: `${discordTime(t.due_at)} (${dueText(t)})`, inline: true });
  const labels = labelsOf(t);
  if (labels.length) e.addFields({ name: "Labels", value: labels.map((l) => `\`${l}\``).join(" "), inline: true });
  if (t.recurrence) e.addFields({ name: "Repeats", value: t.recurrence, inline: true });
  if (comments.length) {
    e.addFields({
      name: `Recent comments`,
      value: comments.slice(0, 5).reverse().map((c) => `${mention(c.author_id)} ${discordTime(c.created_at, "R")}: ${c.body.slice(0, 180)}`).join("\n").slice(0, 1024),
    });
  }
  return e;
}

/** Buttons on a task card. The guild id is in the custom id so they also work in DMs. */
export function taskButtons(t: Task): ActionRowBuilder<ButtonBuilder>[] {
  const id = (action: string) => `task:${action}:${t.guild_id}:${t.number}`;
  const row = new ActionRowBuilder<ButtonBuilder>();
  if (t.status !== "done") {
    if (t.status !== "in_progress") row.addComponents(new ButtonBuilder().setCustomId(id("start")).setLabel("Start").setStyle(ButtonStyle.Primary));
    row.addComponents(new ButtonBuilder().setCustomId(id("done")).setLabel("Done").setStyle(ButtonStyle.Success));
    if (!t.assignee_id) row.addComponents(new ButtonBuilder().setCustomId(id("claim")).setLabel("Assign to me").setStyle(ButtonStyle.Secondary));
    row.addComponents(new ButtonBuilder().setCustomId(id("comment")).setLabel("Comment").setStyle(ButtonStyle.Secondary));
  } else {
    row.addComponents(new ButtonBuilder().setCustomId(id("reopen")).setLabel("Reopen").setStyle(ButtonStyle.Secondary));
  }
  return [row];
}

export function snoozeButtons(kind: "task" | "reminder", guildId: string, ref: number): ActionRowBuilder<ButtonBuilder>[] {
  const id = (d: string) => `snooze:${kind}:${guildId}:${ref}:${d}`;
  return [new ActionRowBuilder<ButtonBuilder>().addComponents(
    new ButtonBuilder().setCustomId(id("1h")).setLabel("Snooze 1h").setStyle(ButtonStyle.Secondary),
    new ButtonBuilder().setCustomId(id("1d")).setLabel("Tomorrow").setStyle(ButtonStyle.Secondary),
    ...(kind === "task" ? [new ButtonBuilder().setCustomId(`task:done:${guildId}:${ref}`).setLabel("Done").setStyle(ButtonStyle.Success)] : []),
  )];
}

export function progressBar(pct: number, width = 12): string {
  const filled = Math.round((pct / 100) * width);
  return `${"█".repeat(filled)}${"░".repeat(width - filled)} ${pct}%`;
}

export function projectEmbed(p: Project, s: ProjectStats, upcoming: Task[]): EmbedBuilder {
  const e = new EmbedBuilder()
    .setColor(p.archived ? COLOR.muted : COLOR.brand)
    .setTitle(`${p.archived ? "🗄️ " : "📁 "}${p.name}`)
    .setDescription([p.description, `\n${progressBar(s.progress)}`].filter(Boolean).join("\n").slice(0, 4000))
    .addFields(
      { name: "Open", value: String(s.open), inline: true },
      { name: "Done", value: String(s.done), inline: true },
      { name: "Overdue", value: String(s.overdue), inline: true },
      { name: "By status", value: (Object.keys(s.byStatus) as (keyof typeof s.byStatus)[]).map((k) => `${STATUS_EMOJI[k]} ${s.byStatus[k]}`).join("  "), inline: false },
    );
  if (p.lead_id) e.addFields({ name: "Lead", value: mention(p.lead_id), inline: true });
  if (p.access_role_id) e.addFields({ name: "Visible to", value: `<@&${p.access_role_id}>`, inline: true });
  if (p.updates_channel_id) e.addFields({ name: "Updates", value: `<#${p.updates_channel_id}>`, inline: true });
  if (upcoming.length) e.addFields({ name: "Next up", value: upcoming.slice(0, 8).map((t) => taskLine(t)).join("\n").slice(0, 1024) });
  return e;
}

export function escapeMd(s: string): string {
  return s.replace(/([\\*_`~|>])/g, "\\$1").replace(/@(everyone|here)/g, "@\u200b$1");
}

export const dashboardUrl = (path = "") => `${config.publicUrl}${path}`;

/** Never let user-written text ping people or roles. */
export const NO_PINGS = { allowedMentions: { parse: [] as never[] } };

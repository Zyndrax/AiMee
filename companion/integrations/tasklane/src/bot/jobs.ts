import { ActionRowBuilder, ButtonBuilder, ButtonStyle, type Client, EmbedBuilder } from "discord.js";
import { config } from "../config.js";
import type { Standup, StandupRun } from "../services/standups.js";
import { markSummarized } from "../services/standups.js";
import { getProjectRaw } from "../services/projects.js";
import { aiEnabled, aiStandupDigest } from "../ai/claude.js";
import { COLOR, escapeMd, mention, NO_PINGS } from "./ui.js";
import { sendDm } from "./notify.js";
import { discordTime } from "../util/time.js";

/** Everyone who should get today's standup prompt. */
async function participantsOf(client: Client, s: Standup): Promise<string[]> {
  const ids = new Set<string>(JSON.parse(s.participants));
  if (s.role_id) {
    const guild = client.guilds.cache.get(s.guild_id);
    if (guild) {
      if (config.membersIntent) await guild.members.fetch().catch(() => undefined);
      guild.roles.cache.get(s.role_id)?.members.forEach((m) => { if (!m.user.bot) ids.add(m.id); });
    }
  }
  return [...ids].slice(0, 100);
}

export async function sendStandupPrompts(client: Client, s: Standup, run: StandupRun) {
  const project = s.project_id ? getProjectRaw(s.project_id) : null;
  const guild = client.guilds.cache.get(s.guild_id);
  const row = new ActionRowBuilder<ButtonBuilder>().addComponents(
    new ButtonBuilder().setCustomId(`standup:answer:${run.id}`).setLabel("Answer standup").setStyle(ButtonStyle.Primary));
  const questions: string[] = JSON.parse(s.questions);
  const ids = await participantsOf(client, s);
  for (const id of ids) {
    await sendDm(client, id, {
      embeds: [new EmbedBuilder().setColor(COLOR.brand)
        .setTitle(`☀️ Standup${project ? ` · ${project.name}` : ""}`)
        .setDescription(`${guild ? `**${escapeMd(guild.name)}**\n` : ""}${questions.map((q, n) => `${n + 1}. ${escapeMd(q)}`).join("\n")}\n\nCloses ${discordTime(run.closes_at, "R")}.`)],
      components: [row],
    }, { bypassQuiet: true });
  }
  const ch = await client.channels.fetch(s.channel_id).catch(() => null);
  if (ch?.isSendable()) {
    await ch.send({
      content: `☀️ Standup is open${project ? ` for **${escapeMd(project.name)}**` : ""}. I've DMed ${ids.length} people; answers will be posted here ${discordTime(run.closes_at, "R")}.`,
      components: [row], ...NO_PINGS,
    }).catch(() => undefined);
  }
}

export async function postStandupSummary(client: Client, s: Standup, run: StandupRun, answers: { user_id: string; answers: string[] }[]) {
  markSummarized(run.id);
  const ch = await client.channels.fetch(s.channel_id).catch(() => null);
  if (!ch?.isSendable()) return;
  const questions: string[] = JSON.parse(s.questions);
  const project = s.project_id ? getProjectRaw(s.project_id) : null;
  const embeds: EmbedBuilder[] = [];
  if (answers.length && aiEnabled(s.guild_id)) {
    const data = answers.map((a) => `Person ${a.user_id}:\n${questions.map((q, n) => `Q: ${q}\nA: ${a.answers[n] ?? ""}`).join("\n")}`).join("\n\n");
    try {
      const digest = await aiStandupDigest(s.guild_id, data);
      embeds.push(new EmbedBuilder().setColor(COLOR.ok).setTitle("✨ Digest").setDescription(digest.replace(/Person (\d{5,25})/g, "<@$1>").slice(0, 4000)));
    } catch (e) {
      console.warn("[standup] AI digest skipped:", (e as Error).message);
    }
  }
  for (const a of answers.slice(0, 9)) {
    embeds.push(new EmbedBuilder().setColor(COLOR.brand).setDescription(
      [`${mention(a.user_id)}`, ...questions.map((q, n) => `**${escapeMd(q)}**\n${escapeMd(a.answers[n] || "—")}`)].join("\n").slice(0, 4000)));
  }
  await ch.send({
    content: `📋 Standup results${project ? ` · **${escapeMd(project.name)}**` : ""} — ${answers.length} ${answers.length === 1 ? "answer" : "answers"}${answers.length > 9 ? " (first 9 shown)" : ""}`,
    embeds: embeds.slice(0, 10), ...NO_PINGS,
  }).catch((e) => console.warn("[standup] post failed:", e.message));
}

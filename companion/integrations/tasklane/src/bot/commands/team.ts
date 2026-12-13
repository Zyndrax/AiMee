import { ChannelType, EmbedBuilder, MessageFlags, SlashCommandBuilder } from "discord.js";
import type { Command } from "./common.js";
import { autocompleteRefs } from "./common.js";
import { actorFromInteraction } from "../actor.js";
import { createStandup, daysLabel, deleteStandup, listStandups, openRunNow } from "../../services/standups.js";
import { getProject, getProjectRaw } from "../../services/projects.js";
import { buildSummary, summaryAsText } from "../../services/summary.js";
import { aiEnabled, aiSummary } from "../../ai/claude.js";
import { COLOR, escapeMd, mention, progressBar, taskLine } from "../ui.js";
import { sendStandupPrompts } from "../jobs.js";
import { UserError } from "../../services/errors.js";

export const standup: Command = {
  data: new SlashCommandBuilder()
    .setName("standup").setDescription("Async standups by DM")
    .setContexts(0)
    .addSubcommand((s) => s.setName("setup").setDescription("Schedule a standup")
      .addChannelOption((o) => o.setName("channel").setDescription("Where results are posted").setRequired(true).addChannelTypes(ChannelType.GuildText, ChannelType.GuildAnnouncement))
      .addStringOption((o) => o.setName("time").setDescription('Server time, 24h, e.g. "09:30"').setRequired(true))
      .addStringOption((o) => o.setName("days").setDescription('"weekdays", "daily" or "mon,wed,fri"').setRequired(true))
      .addRoleOption((o) => o.setName("role").setDescription("Everyone with this role takes part"))
      .addUserOption((o) => o.setName("person1").setDescription("Participant"))
      .addUserOption((o) => o.setName("person2").setDescription("Participant"))
      .addUserOption((o) => o.setName("person3").setDescription("Participant"))
      .addUserOption((o) => o.setName("person4").setDescription("Participant"))
      .addUserOption((o) => o.setName("person5").setDescription("Participant"))
      .addStringOption((o) => o.setName("project").setDescription("Link to a project").setAutocomplete(true))
      .addStringOption((o) => o.setName("questions").setDescription("Custom questions separated by | (max 5, 45 chars each)")))
    .addSubcommand((s) => s.setName("list").setDescription("Scheduled standups"))
    .addSubcommand((s) => s.setName("run").setDescription("Start a standup now")
      .addIntegerOption((o) => o.setName("id").setDescription("Standup id from /standup list").setRequired(true)))
    .addSubcommand((s) => s.setName("remove").setDescription("Remove a standup")
      .addIntegerOption((o) => o.setName("id").setDescription("Standup id").setRequired(true))),

  autocomplete: autocompleteRefs,

  async execute(i, client) {
    const actor = actorFromInteraction(i);
    const sub = i.options.getSubcommand();
    if (sub === "setup") {
      const people = [1, 2, 3, 4, 5].map((n) => i.options.getUser(`person${n}`)).filter((u) => u && !u.bot).map((u) => u!.id);
      const role = i.options.getRole("role");
      const s = createStandup(actor, {
        channelId: i.options.getChannel("channel", true).id,
        time: i.options.getString("time", true).trim(),
        days: i.options.getString("days", true),
        projectRef: i.options.getString("project"),
        questions: i.options.getString("questions")?.split("|"),
        participantIds: people,
        roleId: role?.id ?? null,
      });
      await i.reply({ content: `☀️ Standup #${s.id} scheduled ${daysLabel(s.days)} at ${s.time} (server time zone, see /settings). Results go to <#${s.channel_id}>.${role ? "\nRole members are found from my member cache; for big roles ask the bot owner to enable the Server Members intent." : ""}`, allowedMentions: { parse: [] } });
    } else if (sub === "list") {
      const list = listStandups(actor.guildId);
      await i.reply({
        embeds: [new EmbedBuilder().setColor(COLOR.brand).setTitle("Standups").setDescription(list.map((s) => {
          const p = s.project_id ? getProjectRaw(s.project_id) : null;
          const people = (JSON.parse(s.participants) as string[]).map(mention);
          return `\`#${s.id}\` ${daysLabel(s.days)} at **${s.time}** → <#${s.channel_id}>${p ? ` · ${escapeMd(p.name)}` : ""}\n   ${[...(s.role_id ? [`<@&${s.role_id}>`] : []), ...people].join(", ")}`;
        }).join("\n") || "No standups yet. Set one up with `/standup setup`.")],
        allowedMentions: { parse: [] },
      });
    } else if (sub === "run") {
      const { standup: s, run } = openRunNow(actor, i.options.getInteger("id", true));
      await i.deferReply({ flags: MessageFlags.Ephemeral });
      await sendStandupPrompts(client, s, run);
      await i.editReply("Standup started. Prompts sent.");
    } else {
      deleteStandup(actor, i.options.getInteger("id", true));
      await i.reply({ content: "Standup removed.", flags: MessageFlags.Ephemeral });
    }
  },
};

export const summary: Command = {
  data: new SlashCommandBuilder()
    .setName("summary").setDescription("Progress summary for a project")
    .setContexts(0)
    .addStringOption((o) => o.setName("project").setDescription("Project").setRequired(true).setAutocomplete(true))
    .addIntegerOption((o) => o.setName("days").setDescription("Look back this many days (default 7)").setMinValue(1).setMaxValue(90))
    .addBooleanOption((o) => o.setName("ai").setDescription("Add an AI-written update (if AI is on)")),

  autocomplete: autocompleteRefs,

  async execute(i) {
    const actor = actorFromInteraction(i);
    const p = getProject(actor, i.options.getString("project", true));
    const days = i.options.getInteger("days") ?? 7;
    const wantAi = i.options.getBoolean("ai") ?? aiEnabled(actor.guildId);
    await i.deferReply();
    const s = buildSummary(p, days);
    const list = (ts: typeof s.completed, max = 8) => ts.slice(0, max).map((t) => taskLine(t)).join("\n") + (ts.length > max ? `\n…and ${ts.length - max} more` : "") || "—";
    const e = new EmbedBuilder().setColor(COLOR.brand).setTitle(`📊 ${p.name} — last ${days} day${days === 1 ? "" : "s"}`)
      .setDescription(`${progressBar(s.stats.progress)}\n${s.stats.open} open · ${s.stats.done} done · ${s.stats.overdue} overdue · ${s.stats.blocked} blocked`)
      .addFields(
        { name: `✅ Completed (${s.completed.length})`, value: list(s.completed).slice(0, 1024) },
        { name: `⚠️ Overdue (${s.overdue.length})`, value: list(s.overdue).slice(0, 1024) },
        { name: `🟥 Blocked (${s.blocked.length})`, value: list(s.blocked).slice(0, 1024) },
        { name: `📅 Due this week (${s.dueSoon.length})`, value: list(s.dueSoon).slice(0, 1024) },
        { name: "👥 Open work", value: s.workload.slice(0, 10).map((w) => `${mention(w.assignee_id)}: ${w.open}${w.overdue ? ` (${w.overdue} overdue)` : ""}`).join("\n") || "—" },
      );
    const embeds = [e];
    if (wantAi) {
      try {
        const text = await aiSummary(actor.guildId, summaryAsText(s, (id) => (id ? `<@${id}>` : "unassigned")));
        embeds.unshift(new EmbedBuilder().setColor(COLOR.ok).setTitle("✨ Status update").setDescription(text));
      } catch (err) {
        if (!(err instanceof UserError)) throw err;
        if (i.options.getBoolean("ai")) e.setFooter({ text: err.message });
      }
    }
    await i.editReply({ embeds, allowedMentions: { parse: [] } });
  },
};

import {
  ActionRowBuilder, ButtonBuilder, ButtonStyle, ChannelType, EmbedBuilder, MessageFlags, ModalBuilder,
  SlashCommandBuilder, TextInputBuilder, TextInputStyle,
} from "discord.js";
import type { Command } from "./common.js";
import { autocompleteRefs } from "./common.js";
import { actorFromInteraction } from "../actor.js";
import { canManageServer, ensure } from "../../services/access.js";
import { getGuild, updateGuild } from "../../services/guilds.js";
import { limitsOf, monthKey, requireFeature, tierOf, usageCount } from "../../services/entitlements.js";
import { PLANS, type Tier } from "../../billing/plans.js";
import { config, features } from "../../config.js";
import { COLOR, dashboardUrl, escapeMd } from "../ui.js";
import { aiAsk, aiPlan, type DraftTask } from "../../ai/claude.js";
import { getProject, listProjects } from "../../services/projects.js";
import { buildSummary, summaryAsText } from "../../services/summary.js";
import { randomToken } from "../../util/crypto.js";
import { UserError } from "../../services/errors.js";

export const settings: Command = {
  data: new SlashCommandBuilder()
    .setName("settings").setDescription("Server settings (Manage Server)")
    .setContexts(0)
    .addSubcommand((s) => s.setName("view").setDescription("Show server settings"))
    .addSubcommand((s) => s.setName("timezone").setDescription("Server time zone (for standups and defaults)")
      .addStringOption((o) => o.setName("zone").setDescription("e.g. Europe/London, America/Chicago").setRequired(true)))
    .addSubcommand((s) => s.setName("pm-role").setDescription("Role that can manage projects and standups")
      .addRoleOption((o) => o.setName("role").setDescription("Leave empty to clear")))
    .addSubcommand((s) => s.setName("updates-channel").setDescription("Default channel for task updates")
      .addChannelOption((o) => o.setName("channel").setDescription("Leave empty to clear").addChannelTypes(ChannelType.GuildText, ChannelType.GuildAnnouncement)))
    .addSubcommand((s) => s.setName("digest-channel").setDescription("Weekly server digest channel (premium)")
      .addChannelOption((o) => o.setName("channel").setDescription("Leave empty to clear").addChannelTypes(ChannelType.GuildText, ChannelType.GuildAnnouncement))),

  async execute(i) {
    const actor = actorFromInteraction(i);
    const sub = i.options.getSubcommand();
    if (sub !== "view") ensure(canManageServer(actor), "You need the Manage Server permission to change settings.");
    if (sub === "timezone") updateGuild(actor.guildId, { timezone: i.options.getString("zone", true).trim() });
    if (sub === "pm-role") updateGuild(actor.guildId, { pm_role_id: i.options.getRole("role")?.id ?? null });
    if (sub === "updates-channel") updateGuild(actor.guildId, { default_updates_channel_id: i.options.getChannel("channel")?.id ?? null });
    if (sub === "digest-channel") {
      const ch = i.options.getChannel("channel");
      if (ch) requireFeature(actor.guildId, "serverDigest", "The weekly server digest");
      updateGuild(actor.guildId, { digest_channel_id: ch?.id ?? null });
    }
    const g = getGuild(actor.guildId)!;
    await i.reply({
      flags: MessageFlags.Ephemeral,
      content: sub === "view" ? undefined : "Saved.",
      embeds: [new EmbedBuilder().setColor(COLOR.brand).setTitle("Server settings").addFields(
        { name: "Time zone", value: g.timezone, inline: true },
        { name: "PM role", value: g.pm_role_id ? `<@&${g.pm_role_id}>` : "none (Manage Server only)", inline: true },
        { name: "Updates channel", value: g.default_updates_channel_id ? `<#${g.default_updates_channel_id}>` : "none", inline: true },
        { name: "Digest channel", value: g.digest_channel_id ? `<#${g.digest_channel_id}>` : "none", inline: true },
        { name: "AI", value: g.ai_mode, inline: true },
        { name: "Plan", value: PLANS[tierOf(g.id)].label, inline: true },
      )],
    });
  },
};

/** Drafts from /ai plan, waiting for a person to confirm. */
export const pendingPlans = new Map<string, { guildId: string; userId: string; project: string; tasks: DraftTask[]; at: number }>();

export const ai: Command = {
  data: new SlashCommandBuilder()
    .setName("ai").setDescription("Optional AI helpers (Claude)")
    .setContexts(0)
    .addSubcommand((s) => s.setName("setup").setDescription("Turn AI on or off for this server (Manage Server)")
      .addStringOption((o) => o.setName("mode").setDescription("How to connect").setRequired(true).addChoices(
        { name: "Use our own Anthropic API key", value: "byok" },
        { name: "Hosted (premium plans)", value: "hosted" },
        { name: "Off", value: "off" })))
    .addSubcommand((s) => s.setName("status").setDescription("AI mode and usage"))
    .addSubcommand((s) => s.setName("ask").setDescription("Ask about your projects")
      .addStringOption((o) => o.setName("question").setDescription("e.g. What's at risk this week?").setRequired(true).setMaxLength(500))
      .addStringOption((o) => o.setName("project").setDescription("Limit to one project").setAutocomplete(true)))
    .addSubcommand((s) => s.setName("plan").setDescription("Turn a description into draft tasks")
      .addStringOption((o) => o.setName("project").setDescription("Project").setRequired(true).setAutocomplete(true))
      .addStringOption((o) => o.setName("text").setDescription("What needs to happen").setRequired(true).setMaxLength(3000))),

  autocomplete: autocompleteRefs,

  async execute(i) {
    const actor = actorFromInteraction(i);
    const sub = i.options.getSubcommand();

    if (sub === "setup") {
      ensure(canManageServer(actor), "You need the Manage Server permission to set up AI.");
      const mode = i.options.getString("mode", true) as "byok" | "hosted" | "off";
      if (mode === "off") {
        updateGuild(actor.guildId, { ai_mode: "off", ai_key_enc: null });
        await i.reply({ content: "AI is off and any saved key has been deleted.", flags: MessageFlags.Ephemeral });
      } else if (mode === "hosted") {
        if (!features.hostedAi) throw new UserError("Hosted AI isn't available on this bot yet. Use your own key instead.");
        if(!config.embeddedAi)requireFeature(actor.guildId, "hostedAiPerMonth", "Hosted AI");
        updateGuild(actor.guildId, { ai_mode: "hosted", ai_key_enc: null });
        await i.reply({ content: config.embeddedAi?'AI is on through AiMee’s configured DeepSeek personality core. Project context is sent to DeepSeek for these requests.':`AI is on (hosted). ${limitsOf(actor.guildId).hostedAiPerMonth} requests per month are included. When AI is used, the project data needed for the request is sent to Anthropic.`, flags: MessageFlags.Ephemeral });
      } else {
        await i.showModal(new ModalBuilder().setCustomId("aikey").setTitle("Connect Claude").addComponents(
          new ActionRowBuilder<TextInputBuilder>().addComponents(new TextInputBuilder().setCustomId("key")
            .setLabel("Anthropic API key (stored encrypted)").setStyle(TextInputStyle.Short).setPlaceholder("sk-ant-...").setRequired(true).setMinLength(20).setMaxLength(300))));
      }
      return;
    }

    if (sub === "status") {
      const g = getGuild(actor.guildId)!;
      const limits = limitsOf(actor.guildId);
      await i.reply({
        flags: MessageFlags.Ephemeral,
        content: `AI mode: **${g.ai_mode}**${g.ai_mode === "byok" ? (g.ai_key_enc ? " (key saved)" : " (no key)") : ""}.` +
          (g.ai_mode === "hosted" ? ` Used ${usageCount(`guild:${g.id}`, "ai_requests", monthKey())}/${limits.hostedAiPerMonth} hosted requests this month.` : "") +
          `\nModel: \`${config.aiModel}\`. Change with \`/ai setup\`.`,
      });
      return;
    }

    if (sub === "ask") {
      await i.deferReply();
      const ref = i.options.getString("project");
      const projects = ref ? [getProject(actor, ref)] : listProjects(actor).slice(0, 15);
      let data = projects.map((p) => summaryAsText(buildSummary(p, 14), (id) => (id ? `<@${id}>` : "unassigned"))).join("\n\n---\n\n");
      if (data.length > 60_000) data = data.slice(0, 60_000) + "\n[truncated]";
      const question = i.options.getString("question", true);
      const answer = await aiAsk(actor.guildId, question, data || "There are no projects yet.");
      await i.editReply({ content: `> ${escapeMd(question)}\n\n${answer}`.slice(0, 2000), allowedMentions: { parse: [] } });
      return;
    }

    if (sub === "plan") {
      const p = getProject(actor, i.options.getString("project", true));
      await i.deferReply({ flags: MessageFlags.Ephemeral });
      const drafts = await aiPlan(actor.guildId, i.options.getString("text", true), `Project "${p.name}": ${p.description}`);
      if (!drafts.length) { await i.editReply("The AI didn't suggest any tasks. Try describing the work in more detail."); return; }
      const id = randomToken(9);
      pendingPlans.set(id, { guildId: actor.guildId, userId: actor.userId, project: p.name, tasks: drafts, at: Date.now() });
      await i.editReply({
        embeds: [new EmbedBuilder().setColor(COLOR.brand).setTitle(`Draft tasks for ${p.name}`)
          .setDescription(drafts.map((t, n) => `**${n + 1}. ${escapeMd(t.title)}** (${t.priority}${t.due_in_days !== null ? `, due in ${t.due_in_days}d` : ""})\n${escapeMd(t.description).slice(0, 200)}`).join("\n\n").slice(0, 4000))
          .setFooter({ text: "Nothing is created until you confirm. Drafts expire in 15 minutes." })],
        components: [new ActionRowBuilder<ButtonBuilder>().addComponents(
          new ButtonBuilder().setCustomId(`aiplan:create:${id}`).setLabel(`Create ${drafts.length} tasks`).setStyle(ButtonStyle.Success),
          new ButtonBuilder().setCustomId(`aiplan:discard:${id}`).setLabel("Discard").setStyle(ButtonStyle.Secondary))],
      });
    }
  },
};

export function premiumEmbed(guildId: string): EmbedBuilder {
  const tier = tierOf(guildId);
  const fmt = (n: number) => (Number.isFinite(n) ? n.toLocaleString("en-US") : "unlimited");
  const col = (t: Tier) => {
    const p = PLANS[t];
    return [
      `**${p.label}** ${t === tier ? "← current" : ""}`, p.priceHint,
      `${fmt(p.activeProjects)} projects · ${fmt(p.openTasks)} open tasks`,
      `${fmt(p.standups)} standups · ${p.dailyDigest ? "daily" : "weekly"} digests`,
      `${p.recurringTasks ? "✅" : "—"} recurring tasks · ${p.csvExport ? "✅" : "—"} CSV export`,
      `${p.hostedAiPerMonth ? `${p.hostedAiPerMonth} hosted AI/mo` : "AI with your own key"} · ${fmt(p.mcpCallsPerDay)} AI-connector calls/day`,
    ].join("\n");
  };
  return new EmbedBuilder().setColor(COLOR.brand).setTitle(`${config.botName} plans`)
    .setDescription((["free", "pro", "team"] as Tier[]).map(col).join("\n\n"))
    .setFooter({ text: "Plans are per server. Everyone in the server gets the features." });
}

export const premium: Command = {
  data: new SlashCommandBuilder().setName("premium").setDescription("Plans and upgrades for this server").setContexts(0),
  async execute(i) {
    const actor = actorFromInteraction(i);
    const row = new ActionRowBuilder<ButtonBuilder>();
    if (config.discordSkuPro) row.addComponents(new ButtonBuilder().setStyle(ButtonStyle.Premium).setSKUId(config.discordSkuPro));
    if (config.discordSkuTeam) row.addComponents(new ButtonBuilder().setStyle(ButtonStyle.Premium).setSKUId(config.discordSkuTeam));
    if (features.stripe) row.addComponents(new ButtonBuilder().setStyle(ButtonStyle.Link).setLabel("Upgrade on the web").setURL(dashboardUrl(`/billing/${actor.guildId}`)));
    await i.reply({
      embeds: [premiumEmbed(actor.guildId)],
      components: row.components.length ? [row] : [],
      content: row.components.length ? undefined : "Upgrades aren't open yet.",
      flags: MessageFlags.Ephemeral,
    });
  },
};

export const dashboard: Command = {
  data: new SlashCommandBuilder().setName("dashboard").setDescription("Open the web dashboard").setContexts(0, 1, 2),
  async execute(i) {
    await i.reply({
      content: "Sign in with Discord to see your servers, projects and tasks, and to create a token for Claude or another AI assistant.",
      components: [new ActionRowBuilder<ButtonBuilder>().addComponents(new ButtonBuilder().setStyle(ButtonStyle.Link).setLabel("Open dashboard").setURL(dashboardUrl("/")))],
      flags: MessageFlags.Ephemeral,
    });
  },
};

export const help: Command = {
  data: new SlashCommandBuilder().setName("help").setDescription(`How to use ${config.botName}`).setContexts(0, 1, 2),
  async execute(i) {
    await i.reply({
      flags: MessageFlags.Ephemeral,
      embeds: [new EmbedBuilder().setColor(COLOR.brand).setTitle(`${config.botName} — project management in Discord`).setDescription([
        "**Projects** `/project create` · `list` · `view` · `edit` · `archive`",
        "**Tasks** `/task add` · `list` · `mine` · `view` · `edit` · `assign` · `done` · `comment` · `delete`",
        "**Reminders** `/remind me when:\"tomorrow 9am\"` · `/remind list`",
        "**DM alerts** `/alerts view` · `/alerts set` (assigned, due soon, overdue, comments, digest, quiet hours, time zone)",
        "**Standups** `/standup setup` · `list` · `run` · `remove`",
        "**Reports** `/summary project:<name>`",
        "**AI (optional)** `/ai setup` · `/ai ask` · `/ai plan`",
        "**Server** `/settings` · `/premium` · `/dashboard`",
        "**Privacy** `/privacy info` · `export` · `delete`",
        "",
        "In DMs with me you can type: `tasks`, `done 12`, `snooze 12 1d`, `help`.",
        "Dates understand `today 5pm`, `tomorrow`, `fri`, `next week`, `in 3 days`, `dec 20`, `2026-12-20 14:00`.",
        config.supportUrl ? `\nSupport: ${config.supportUrl}` : "",
      ].join("\n"))],
    });
  },
};

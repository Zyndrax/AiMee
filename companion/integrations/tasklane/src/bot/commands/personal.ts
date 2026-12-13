import { AttachmentBuilder, EmbedBuilder, MessageFlags, SlashCommandBuilder } from "discord.js";
import type { Command } from "./common.js";
import { autocompleteRefs } from "./common.js";
import { actorFromInteraction } from "../actor.js";
import { cancelReminder, createReminder, listReminders } from "../../services/reminders.js";
import { ensureUser, getUser, tzFor, updateUser, type UserSettings } from "../../services/guilds.js";
import { getTask, tasksAssignedTo } from "../../services/tasks.js";
import { parseDue, discordTime } from "../../util/time.js";
import { UserError } from "../../services/errors.js";
import { COLOR, escapeMd, taskLine } from "../ui.js";
import { deleteUserData, exportUserData } from "../../services/privacy.js";
import { sendDm } from "../notify.js";
import { ActionRowBuilder, ButtonBuilder, ButtonStyle } from "discord.js";

const ANYWHERE = [0, 1, 2] as const; // guild, bot DM, private channels

export const remind: Command = {
  data: new SlashCommandBuilder()
    .setName("remind").setDescription("Personal reminders, sent to you by DM")
    .setContexts(...ANYWHERE)
    .addSubcommand((s) => s.setName("me").setDescription("Remind me about something")
      .addStringOption((o) => o.setName("when").setDescription('"in 2h", "tomorrow 9am", "fri 3pm"').setRequired(true))
      .addStringOption((o) => o.setName("what").setDescription("What to remind you about").setMaxLength(500))
      .addStringOption((o) => o.setName("task").setDescription("Link to a task (in this server)").setAutocomplete(true)))
    .addSubcommand((s) => s.setName("list").setDescription("Your pending reminders"))
    .addSubcommand((s) => s.setName("cancel").setDescription("Cancel a reminder")
      .addIntegerOption((o) => o.setName("id").setDescription("Reminder id from /remind list").setRequired(true))),

  autocomplete: autocompleteRefs,

  async execute(i) {
    ensureUser(i.user.id, i.user.username);
    const sub = i.options.getSubcommand();
    if (sub === "me") {
      const tz = tzFor(i.user.id, i.guildId);
      const when = parseDue(i.options.getString("when", true), tz);
      if (when === null) throw new UserError('I couldn\'t read that time. Try "in 2h", "tomorrow 9am" or "fri 3pm".');
      let text = i.options.getString("what") ?? "";
      let taskId: number | null = null;
      const taskRef = i.options.getString("task");
      if (taskRef) {
        const { task: t } = getTask(actorFromInteraction(i), taskRef);
        taskId = t.id;
        if (!text) text = `#${t.number} ${t.title}`;
      }
      if (!text) throw new UserError("Tell me what to remind you about, or pick a task.");
      const r = createReminder(i.user.id, { text, remindAt: when, guildId: i.guildId, taskId });
      await i.reply({ content: `⏰ I'll DM you ${discordTime(r.remind_at)} (${discordTime(r.remind_at, "R")}): ${escapeMd(r.text)}`, flags: MessageFlags.Ephemeral });
    } else if (sub === "list") {
      const rs = listReminders(i.user.id);
      await i.reply({
        embeds: [new EmbedBuilder().setColor(COLOR.brand).setTitle("Your reminders")
          .setDescription(rs.map((r) => `\`${r.id}\` ${discordTime(r.remind_at)} — ${escapeMd(r.text)}`).join("\n") || "No pending reminders.")],
        flags: MessageFlags.Ephemeral,
      });
    } else {
      const ok = cancelReminder(i.user.id, i.options.getInteger("id", true));
      await i.reply({ content: ok ? "Reminder cancelled." : "No pending reminder with that id.", flags: MessageFlags.Ephemeral });
    }
  },
};

const onOff = (v: number) => (v ? "✅ on" : "⛔ off");

export function alertsEmbed(userId: string): EmbedBuilder {
  const u = ensureUser(userId);
  const quiet = u.quiet_start !== null && u.quiet_end !== null ? `${u.quiet_start}:00–${u.quiet_end}:00` : "off";
  return new EmbedBuilder().setColor(COLOR.brand).setTitle("Your DM alerts")
    .setDescription(u.dm_failed_at ? "⚠️ My last DM to you failed. Check that you allow DMs from server members (or from me)." : "I DM you about your own tasks. I never read your other DMs.")
    .addFields(
      { name: "Assigned to you", value: onOff(u.alert_assigned), inline: true },
      { name: `Due soon (${u.due_soon_hours}h ahead)`, value: onOff(u.alert_due_soon), inline: true },
      { name: "Overdue", value: onOff(u.alert_overdue), inline: true },
      { name: "Comments", value: onOff(u.alert_comments), inline: true },
      { name: "Status changes", value: onOff(u.alert_status), inline: true },
      { name: "Digest", value: u.digest_frequency === "off" ? "off" : `${u.digest_frequency} at ${u.digest_hour}:00`, inline: true },
      { name: "Time zone", value: u.timezone ?? "not set (using the server's)", inline: true },
      { name: "Quiet hours", value: quiet, inline: true },
    );
}

export const alerts: Command = {
  data: new SlashCommandBuilder()
    .setName("alerts").setDescription("Choose what I DM you about")
    .setContexts(...ANYWHERE)
    .addSubcommand((s) => s.setName("view").setDescription("Show your alert settings"))
    .addSubcommand((s) => s.setName("set").setDescription("Change your alert settings")
      .addBooleanOption((o) => o.setName("assigned").setDescription("When a task is assigned to you"))
      .addBooleanOption((o) => o.setName("due_soon").setDescription("Before a task is due"))
      .addIntegerOption((o) => o.setName("due_soon_hours").setDescription("How many hours before (1–168)").setMinValue(1).setMaxValue(168))
      .addBooleanOption((o) => o.setName("overdue").setDescription("When your task is overdue"))
      .addBooleanOption((o) => o.setName("comments").setDescription("Comments on your tasks"))
      .addBooleanOption((o) => o.setName("status").setDescription("Status changes on tasks you created"))
      .addStringOption((o) => o.setName("digest").setDescription("Summary of your tasks").addChoices({ name: "daily (premium servers)", value: "daily" }, { name: "weekly", value: "weekly" }, { name: "off", value: "off" }))
      .addIntegerOption((o) => o.setName("digest_hour").setDescription("Local hour for the digest (0–23)").setMinValue(0).setMaxValue(23))
      .addStringOption((o) => o.setName("timezone").setDescription("e.g. Europe/London, America/New_York, Asia/Tokyo"))
      .addIntegerOption((o) => o.setName("quiet_start").setDescription("Quiet hours start (0–23); no DMs until they end").setMinValue(0).setMaxValue(23))
      .addIntegerOption((o) => o.setName("quiet_end").setDescription("Quiet hours end (0–23)").setMinValue(0).setMaxValue(23))
      .addBooleanOption((o) => o.setName("quiet_off").setDescription("Turn quiet hours off")))
    .addSubcommand((s) => s.setName("test").setDescription("Send me a test DM"))
    .addSubcommand((s) => s.setName("mytasks").setDescription("DM me my open tasks across all servers")),

  async execute(i, client) {
    ensureUser(i.user.id, i.user.username);
    const sub = i.options.getSubcommand();
    if (sub === "set") {
      const patch: UserSettings = {};
      const b = (k: string) => i.options.getBoolean(k);
      const n = (k: string) => i.options.getInteger(k);
      if (b("assigned") !== null) patch.alert_assigned = b("assigned") ? 1 : 0;
      if (b("due_soon") !== null) patch.alert_due_soon = b("due_soon") ? 1 : 0;
      if (b("overdue") !== null) patch.alert_overdue = b("overdue") ? 1 : 0;
      if (b("comments") !== null) patch.alert_comments = b("comments") ? 1 : 0;
      if (b("status") !== null) patch.alert_status = b("status") ? 1 : 0;
      if (n("due_soon_hours") !== null) patch.due_soon_hours = n("due_soon_hours")!;
      const digest = i.options.getString("digest"); if (digest) patch.digest_frequency = digest as UserSettings["digest_frequency"];
      if (n("digest_hour") !== null) patch.digest_hour = n("digest_hour")!;
      const tz = i.options.getString("timezone"); if (tz) patch.timezone = tz.trim();
      if (n("quiet_start") !== null) patch.quiet_start = n("quiet_start")!;
      if (n("quiet_end") !== null) patch.quiet_end = n("quiet_end")!;
      if (b("quiet_off")) { patch.quiet_start = null; patch.quiet_end = null; }
      updateUser(i.user.id, patch);
      const note = patch.digest_frequency === "daily" ? "\nDaily digests are sent for tasks in servers on a premium plan; other servers' tasks appear in your weekly digest." : "";
      await i.reply({ content: `Saved.${note}`, embeds: [alertsEmbed(i.user.id)], flags: MessageFlags.Ephemeral });
    } else if (sub === "view") {
      await i.reply({ embeds: [alertsEmbed(i.user.id)], flags: MessageFlags.Ephemeral });
    } else if (sub === "test") {
      const ok = await sendDm(client, i.user.id, { content: "👋 Test alert. DMs from me are working." }, { bypassQuiet: true });
      await i.reply({ content: ok ? "Sent! Check your DMs." : "I couldn't DM you. In Discord, allow direct messages from server members (Privacy Settings) and try again.", flags: MessageFlags.Ephemeral });
    } else {
      const tasks = tasksAssignedTo(i.user.id, { limit: 40 });
      const ok = await sendDm(client, i.user.id, {
        embeds: [new EmbedBuilder().setColor(COLOR.brand).setTitle("Your open tasks").setDescription(tasks.map((t) => taskLine(t, { showProject: true })).join("\n").slice(0, 4000) || "Nothing assigned to you. 🎉")],
      }, { bypassQuiet: true });
      await i.reply({ content: ok ? "Sent to your DMs." : "I couldn't DM you. Check your privacy settings.", flags: MessageFlags.Ephemeral });
    }
  },
};

export const privacy: Command = {
  data: new SlashCommandBuilder()
    .setName("privacy").setDescription("See, export or delete your data")
    .setContexts(...ANYWHERE)
    .addSubcommand((s) => s.setName("info").setDescription("What this bot stores and why"))
    .addSubcommand((s) => s.setName("export").setDescription("DM me a copy of my data"))
    .addSubcommand((s) => s.setName("delete").setDescription("Delete my personal data")),

  async execute(i, client) {
    const sub = i.options.getSubcommand();
    if (sub === "info") {
      await i.reply({
        flags: MessageFlags.Ephemeral,
        embeds: [new EmbedBuilder().setColor(COLOR.brand).setTitle("Your privacy").setDescription([
          "**What I store:** your Discord user id and username; tasks, comments, reminders and standup answers you create or are assigned; your alert settings; tokens you create for AI connectors.",
          "**What I don't:** I don't log channel messages and I can't see your DMs with other people. I only read messages sent straight to me.",
          "**AI:** if a server turns AI on, the project data needed for a request is sent to Anthropic to process it.",
          "**Your controls:** `/privacy export` sends you everything; `/privacy delete` erases your personal data. When I'm removed from a server, its data is deleted after 30 days.",
        ].join("\n\n"))],
      });
    } else if (sub === "export") {
      const data = JSON.stringify(exportUserData(i.user.id), null, 2);
      const ok = await sendDm(client, i.user.id, { content: "Here is a copy of your data.", files: [new AttachmentBuilder(Buffer.from(data), { name: "my-data.json" })] }, { bypassQuiet: true });
      await i.reply({ content: ok ? "Sent to your DMs." : "I couldn't DM you. Allow DMs and try again.", flags: MessageFlags.Ephemeral });
    } else {
      await i.reply({
        flags: MessageFlags.Ephemeral,
        content: "This removes your settings, reminders, comments, standup answers and AI tokens, unassigns you from tasks, and replaces your name in shared history with \"deleted user\". Tasks you created stay with the team. This can't be undone.",
        components: [new ActionRowBuilder<ButtonBuilder>().addComponents(
          new ButtonBuilder().setCustomId(`privacy:delete:${i.user.id}`).setLabel("Delete my data").setStyle(ButtonStyle.Danger))],
      });
    }
  },
};

export async function confirmDelete(userId: string) {
  deleteUserData(userId);
}

import { type Client, EmbedBuilder, type Message } from "discord.js";
import { ensureUser } from "../services/guilds.js";
import { tasksAssignedTo, updateTask } from "../services/tasks.js";
import { getDb } from "../db/index.js";
import { createReminder } from "../services/reminders.js";
import { UserError } from "../services/errors.js";
import { parseDuration, discordTime } from "../util/time.js";
import { resolveActor } from "./actor.js";
import { COLOR, escapeMd, taskLine } from "./ui.js";
import { config } from "../config.js";

/**
 * Text commands in a DM with the bot. A bot only receives messages sent straight to it;
 * it never sees a person's DMs with anyone else.
 */
const HELP = [
  `**${config.botName} DM commands**`,
  "`tasks` — your open tasks across servers",
  "`done 12` — mark task #12 done (if you're in several servers: `done 12 in <server name>`)",
  "`start 12` — mark task #12 in progress",
  "`snooze 12 2h` — remind me about #12 later",
  "`help` — this message",
  "Settings: `/alerts view` · `/alerts set` · `/remind me`",
].join("\n");

/** Find the server for a task number the person owns; ambiguous numbers need a server name. */
function resolveTask(userId: string, num: number, serverHint?: string): { guildId: string } {
  const rows = getDb().prepare(
    `SELECT t.guild_id, g.name FROM tasks t JOIN guilds g ON g.id = t.guild_id
     WHERE t.number = ? AND (t.assignee_id = ? OR t.created_by = ?) AND g.left_at IS NULL`,
  ).all(num, userId, userId) as { guild_id: string; name: string }[];
  const matches = serverHint ? rows.filter((r) => r.name.toLowerCase().includes(serverHint.toLowerCase())) : rows;
  if (!matches.length) throw new UserError(`I couldn't find task #${num} assigned to or created by you.`);
  if (matches.length > 1) throw new UserError(`#${num} exists in several of your servers (${matches.map((m) => m.name).join(", ")}). Add \`in <server name>\`.`);
  return { guildId: matches[0].guild_id };
}

export async function handleDm(msg: Message, client: Client) {
  if (msg.author.bot || msg.guildId) return;
  ensureUser(msg.author.id, msg.author.username);
  const text = msg.content.trim().toLowerCase();
  const reply = (content: string) => msg.reply({ content, allowedMentions: { parse: [], repliedUser: false } });
  try {
    if (!text || text === "help" || text === "?") { await reply(HELP); return; }

    if (text === "tasks" || text === "my tasks" || text === "list") {
      const tasks = tasksAssignedTo(msg.author.id, { limit: 40 });
      await msg.reply({
        embeds: [new EmbedBuilder().setColor(COLOR.brand).setTitle("Your open tasks")
          .setDescription(tasks.map((t) => taskLine(t, { showProject: true })).join("\n").slice(0, 4000) || "Nothing assigned to you. 🎉")],
        allowedMentions: { parse: [], repliedUser: false },
      });
      return;
    }

    let m = text.match(/^(done|start|finish|complete)\s+#?(\d+)(?:\s+in\s+(.+))?$/);
    if (m) {
      const { guildId } = resolveTask(msg.author.id, +m[2], m[3]);
      const actor = await resolveActor(client, guildId, msg.author.id);
      if (!actor) throw new UserError("You're no longer in that server.");
      const { task } = updateTask(actor, m[2], { status: m[1] === "start" ? "in_progress" : "done" });
      await reply(`${task.status === "done" ? "✅" : "🔵"} #${task.number} ${escapeMd(task.title)} → ${task.status === "done" ? "done" : "in progress"}.`);
      return;
    }

    m = text.match(/^snooze\s+#?(\d+)\s+(\S+(?:\s\S+)?)(?:\s+in\s+(.+))?$/);
    if (m) {
      const ms = parseDuration(m[2]);
      if (!ms) throw new UserError('Use a duration like "30m", "2h" or "1d".');
      const { guildId } = resolveTask(msg.author.id, +m[1], m[3]);
      const t = getDb().prepare("SELECT id, number, title FROM tasks WHERE guild_id = ? AND number = ?").get(guildId, +m[1]) as { id: number; number: number; title: string };
      const r = createReminder(msg.author.id, { text: `#${t.number} ${t.title}`, remindAt: Date.now() + ms, guildId, taskId: t.id });
      await reply(`⏰ I'll remind you about #${t.number} ${discordTime(r.remind_at, "R")}.`);
      return;
    }

    await reply(`I didn't understand that. ${HELP}`);
  } catch (e) {
    if (e instanceof UserError) await reply(`⚠️ ${e.message}`);
    else { console.error("[dm] error:", e); await reply("Something went wrong on my side."); }
  }
}

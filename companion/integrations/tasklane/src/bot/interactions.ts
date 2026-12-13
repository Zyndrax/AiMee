import {
  ActionRowBuilder, type ButtonInteraction, type Client, type Interaction, MessageFlags, ModalBuilder,
  type ModalSubmitInteraction, TextInputBuilder, TextInputStyle, type RepliableInteraction,
} from "discord.js";
import { commandMap } from "./commands/index.js";
import { actorFromInteraction, resolveActor } from "./actor.js";
import { UserError } from "../services/errors.js";
import { addComment, createTask, getTask, updateTask } from "../services/tasks.js";
import { getRun, getStandup, recordAnswer } from "../services/standups.js";
import { createReminder, snoozeReminder } from "../services/reminders.js";
import { updateGuild } from "../services/guilds.js";
import { canManageServer, ensure } from "../services/access.js";
import { encrypt } from "../util/crypto.js";
import { testKey } from "../ai/claude.js";
import { pendingPlans } from "./commands/admin.js";
import { confirmDelete } from "./commands/personal.js";
import { taskButtons, taskEmbed } from "./ui.js";
import type { Actor } from "../services/types.js";

/** Rate limit: at most N interactions per user per window, to blunt spam and runaway scripts. */
const hits = new Map<string, number[]>();
function rateLimited(userId: string, max = 20, windowMs = 10_000): boolean {
  const t = Date.now();
  const arr = (hits.get(userId) ?? []).filter((x) => t - x < windowMs);
  arr.push(t);
  hits.set(userId, arr);
  if (hits.size > 10_000) hits.clear();
  return arr.length > max;
}

async function fail(i: RepliableInteraction, message: string) {
  const payload = { content: `⚠️ ${message}`, flags: MessageFlags.Ephemeral as const };
  try {
    if (i.deferred || i.replied) await i.followUp(payload);
    else await i.reply(payload);
  } catch { /* interaction expired */ }
}

/** Actor for a button that may be pressed in a DM: check live membership in the task's server. */
async function actorFor(i: ButtonInteraction | ModalSubmitInteraction, client: Client, guildId: string): Promise<Actor> {
  if (i.inGuild() && i.guildId === guildId) return actorFromInteraction(i);
  const a = await resolveActor(client, guildId, i.user.id);
  if (!a) throw new UserError("You're no longer in that server, or I'm not.");
  return a;
}

export async function handleInteraction(i: Interaction, client: Client) {
  try {
    if (i.isAutocomplete()) {
      await commandMap.get(i.commandName)?.autocomplete?.(i);
      return;
    }
    if (!i.isRepliable()) return;
    if (rateLimited(i.user.id)) { await fail(i, "Slow down a little, please."); return; }

    if (i.isChatInputCommand()) {
      const cmd = commandMap.get(i.commandName);
      if (cmd) await cmd.execute(i, client);
      return;
    }
    if (i.isButton()) return await onButton(i, client);
    if (i.isModalSubmit()) return await onModal(i, client);
  } catch (e) {
    if (!i.isRepliable()) return;
    if (e instanceof UserError) return fail(i, e.message);
    console.error("[interaction] error:", e);
    await fail(i, "Something went wrong on my side. Please try again.");
  }
}

async function onButton(i: ButtonInteraction, client: Client) {
  const [kind, action, a, b, c] = i.customId.split(":");

  if (kind === "task") {
    const actor = await actorFor(i, client, a);
    const num = b;
    if (action === "comment") {
      await i.showModal(new ModalBuilder().setCustomId(`taskcomment:${a}:${num}`).setTitle(`Comment on #${num}`).addComponents(
        new ActionRowBuilder<TextInputBuilder>().addComponents(new TextInputBuilder().setCustomId("body").setLabel("Comment").setStyle(TextInputStyle.Paragraph).setMaxLength(2000).setRequired(true))));
      return;
    }
    const patch = action === "done" ? { status: "done" as const }
      : action === "start" ? { status: "in_progress" as const }
      : action === "reopen" ? { status: "todo" as const }
      : action === "claim" ? { assigneeId: actor.userId } : null;
    if (!patch) return;
    const { task, project } = updateTask(actor, num, patch);
    // Edit the card in place when we can; otherwise confirm privately.
    if (i.message.embeds.length && i.message.embeds[0].title?.startsWith(`#${task.number} `)) {
      await i.update({ embeds: [taskEmbed(task, project)], components: taskButtons(task) });
    } else {
      await i.reply({ content: `Updated **#${task.number}**.`, flags: MessageFlags.Ephemeral });
    }
    return;
  }

  if (kind === "snooze") {
    const ms = c === "1h" ? 3_600_000 : 86_400_000;
    if (action === "reminder") {
      snoozeReminder(i.user.id, Number(b), Date.now() + ms);
    } else {
      const actor = await actorFor(i, client, a);
      const { task } = getTask(actor, b);
      createReminder(i.user.id, { text: `#${task.number} ${task.title}`, remindAt: Date.now() + ms, guildId: a, taskId: task.id });
    }
    await i.update({ components: [] });
    await i.followUp({ content: `Snoozed. I'll remind you ${c === "1h" ? "in an hour" : "tomorrow"}.`, flags: MessageFlags.Ephemeral });
    return;
  }

  if (kind === "standup" && action === "answer") {
    const run = getRun(Number(a));
    const s = run && getStandup(run.standup_id);
    if (!run || !s) throw new UserError("That standup no longer exists.");
    if (run.summarized_at || run.closes_at < Date.now()) throw new UserError("This standup has closed.");
    const questions: string[] = JSON.parse(s.questions);
    await i.showModal(new ModalBuilder().setCustomId(`standupanswer:${run.id}`).setTitle("Standup").addComponents(
      ...questions.map((q, n) => new ActionRowBuilder<TextInputBuilder>().addComponents(
        new TextInputBuilder().setCustomId(`q${n}`).setLabel(q.slice(0, 45)).setStyle(TextInputStyle.Paragraph).setMaxLength(1000).setRequired(n === 0)))));
    return;
  }

  if (kind === "privacy" && action === "delete") {
    if (a !== i.user.id) throw new UserError("That button isn't for you.");
    await confirmDelete(i.user.id);
    await i.update({ content: "Your personal data has been deleted.", components: [] });
    return;
  }

  if (kind === "aiplan") {
    const plan = pendingPlans.get(a);
    if (!plan || Date.now() - plan.at > 15 * 60_000) { pendingPlans.delete(a); throw new UserError("These drafts expired. Run /ai plan again."); }
    if (plan.userId !== i.user.id) throw new UserError("Only the person who asked can confirm these drafts.");
    pendingPlans.delete(a);
    if (action === "discard") { await i.update({ content: "Discarded.", embeds: [], components: [] }); return; }
    const actor = await actorFor(i, client, plan.guildId);
    const created: number[] = [];
    for (const t of plan.tasks) {
      const { task } = createTask(actor, plan.project, {
        title: t.title, description: t.description, priority: t.priority,
        dueAt: t.due_in_days !== null ? Date.now() + Math.max(0, t.due_in_days) * 86_400_000 : null,
      });
      created.push(task.number);
    }
    await i.update({ content: `Created ${created.map((n) => `#${n}`).join(", ")} in **${plan.project}**.`, embeds: [], components: [], allowedMentions: { parse: [] } });
    return;
  }
}

async function onModal(i: ModalSubmitInteraction, client: Client) {
  const [kind, a, b] = i.customId.split(":");

  if (kind === "taskcomment") {
    const actor = await actorFor(i, client, a);
    addComment(actor, b, i.fields.getTextInputValue("body"));
    await i.reply({ content: `💬 Comment added to **#${b}**.`, flags: MessageFlags.Ephemeral });
    return;
  }

  if (kind === "standupanswer") {
    const run = getRun(Number(a));
    const s = run && getStandup(run.standup_id);
    if (!s) throw new UserError("That standup no longer exists.");
    const n = (JSON.parse(s.questions) as string[]).length;
    recordAnswer(Number(a), i.user.id, Array.from({ length: n }, (_, k) => i.fields.getTextInputValue(`q${k}`) ?? ""));
    await i.reply({ content: "✅ Thanks! Your answers are in. You can press the button again to change them until it closes.", flags: MessageFlags.Ephemeral });
    return;
  }

  if (kind === "aikey") {
    const actor = actorFromInteraction(i);
    ensure(canManageServer(actor), "You need the Manage Server permission to set up AI.");
    const key = i.fields.getTextInputValue("key").trim();
    await i.deferReply({ flags: MessageFlags.Ephemeral });
    if (!(await testKey(key))) { await i.editReply("Anthropic rejected that key. Nothing was saved."); return; }
    updateGuild(actor.guildId, { ai_mode: "byok", ai_key_enc: encrypt(key) });
    await i.editReply("✅ Claude is connected with your server's key. It's stored encrypted and never shown again. When AI is used, the project data needed for the request is sent to Anthropic. Turn it off any time with `/ai setup mode:Off`.");
    return;
  }
}

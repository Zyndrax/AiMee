import { EmbedBuilder, MessageFlags, SlashCommandBuilder, type SlashCommandStringOption } from "discord.js";
import type { Command } from "./common.js";
import { autocompleteRefs, parseDueOption, parseLabels } from "./common.js";
import { actorFromInteraction } from "../actor.js";
import { addComment, completeTask, createTask, deleteTask, getTask, listComments, listTasks, updateTask } from "../../services/tasks.js";
import { PRIORITIES, RECURRENCES, STATUSES, STATUS_LABEL, type Priority, type Recurrence, type Status } from "../../services/types.js";
import { COLOR, escapeMd, NO_PINGS, taskButtons, taskEmbed, taskLine } from "../ui.js";

const statusChoices = (o: SlashCommandStringOption) => o.addChoices(...STATUSES.map((s) => ({ name: STATUS_LABEL[s], value: s })));
const priorityChoices = (o: SlashCommandStringOption) => o.addChoices(...PRIORITIES.map((p) => ({ name: p, value: p })));
const repeatChoices = (o: SlashCommandStringOption) => o.addChoices(...RECURRENCES.map((r) => ({ name: r, value: r })), { name: "no repeat", value: "none" });
const taskOpt = (o: SlashCommandStringOption) => o.setName("task").setDescription("Task number, e.g. 12").setRequired(true).setAutocomplete(true);

export const task: Command = {
  data: new SlashCommandBuilder()
    .setName("task").setDescription("Create and manage tasks")
    .setContexts(0)
    .addSubcommand((s) => s.setName("add").setDescription("Add a task")
      .addStringOption((o) => o.setName("title").setDescription("What needs doing").setRequired(true).setMaxLength(200))
      .addStringOption((o) => o.setName("project").setDescription("Project").setRequired(true).setAutocomplete(true))
      .addUserOption((o) => o.setName("assignee").setDescription("Who does it"))
      .addStringOption((o) => o.setName("due").setDescription('When: "tomorrow 5pm", "fri", "in 3 days", "2026-12-20 14:00"'))
      .addStringOption((o) => priorityChoices(o.setName("priority").setDescription("Priority")))
      .addStringOption((o) => o.setName("description").setDescription("Details").setMaxLength(4000))
      .addStringOption((o) => o.setName("labels").setDescription("Comma-separated labels"))
      .addStringOption((o) => repeatChoices(o.setName("repeat").setDescription("Repeat when completed (premium)"))))
    .addSubcommand((s) => s.setName("list").setDescription("List tasks")
      .addStringOption((o) => o.setName("project").setDescription("Project").setAutocomplete(true))
      .addUserOption((o) => o.setName("assignee").setDescription("Assigned to"))
      .addStringOption((o) => o.setName("status").setDescription("Status (default: open)").addChoices({ name: "Open", value: "open" }, { name: "All", value: "all" }, ...STATUSES.map((s) => ({ name: STATUS_LABEL[s], value: s }))))
      .addBooleanOption((o) => o.setName("overdue").setDescription("Only overdue tasks"))
      .addStringOption((o) => o.setName("label").setDescription("Has this label"))
      .addStringOption((o) => o.setName("search").setDescription("Text in title or description")))
    .addSubcommand((s) => s.setName("mine").setDescription("Your open tasks in this server"))
    .addSubcommand((s) => s.setName("view").setDescription("Show a task").addStringOption(taskOpt))
    .addSubcommand((s) => s.setName("edit").setDescription("Change a task")
      .addStringOption(taskOpt)
      .addStringOption((o) => o.setName("title").setDescription("New title").setMaxLength(200))
      .addStringOption((o) => statusChoices(o.setName("status").setDescription("Status")))
      .addStringOption((o) => priorityChoices(o.setName("priority").setDescription("Priority")))
      .addStringOption((o) => o.setName("due").setDescription('New due date, or "none"'))
      .addUserOption((o) => o.setName("assignee").setDescription("New assignee"))
      .addBooleanOption((o) => o.setName("unassign").setDescription("Remove the assignee"))
      .addStringOption((o) => o.setName("description").setDescription("New description").setMaxLength(4000))
      .addStringOption((o) => o.setName("labels").setDescription("Replace labels (comma-separated)"))
      .addStringOption((o) => o.setName("project").setDescription("Move to project").setAutocomplete(true))
      .addStringOption((o) => repeatChoices(o.setName("repeat").setDescription("Repeat (premium)"))))
    .addSubcommand((s) => s.setName("assign").setDescription("Assign a task").addStringOption(taskOpt)
      .addUserOption((o) => o.setName("user").setDescription("Assign to (default: you)")))
    .addSubcommand((s) => s.setName("done").setDescription("Mark a task done").addStringOption(taskOpt))
    .addSubcommand((s) => s.setName("comment").setDescription("Comment on a task").addStringOption(taskOpt)
      .addStringOption((o) => o.setName("text").setDescription("Comment").setRequired(true).setMaxLength(2000)))
    .addSubcommand((s) => s.setName("delete").setDescription("Delete a task").addStringOption(taskOpt)),

  autocomplete: autocompleteRefs,

  async execute(i) {
    const actor = actorFromInteraction(i);
    const sub = i.options.getSubcommand();
    const ref = () => i.options.getString("task", true);

    if (sub === "add") {
      const repeat = i.options.getString("repeat");
      const { task: t, project: p } = createTask(actor, i.options.getString("project", true), {
        title: i.options.getString("title", true),
        description: i.options.getString("description") ?? "",
        assigneeId: i.options.getUser("assignee")?.id ?? null,
        dueAt: parseDueOption(i.options.getString("due"), actor.userId, actor.guildId) ?? null,
        priority: (i.options.getString("priority") as Priority | null) ?? undefined,
        labels: parseLabels(i.options.getString("labels")),
        recurrence: repeat && repeat !== "none" ? (repeat as Recurrence) : null,
      });
      await i.reply({ content: `Added **#${t.number}** to ${escapeMd(p.name)}.`, embeds: [taskEmbed(t, p)], components: taskButtons(t), ...NO_PINGS });
      return;
    }

    if (sub === "list" || sub === "mine") {
      const assignee = sub === "mine" ? i.user : i.options.getUser("assignee");
      const tasks = listTasks(actor, {
        project: sub === "list" ? i.options.getString("project") ?? undefined : undefined,
        assigneeId: assignee?.id,
        status: (sub === "list" ? (i.options.getString("status") as Status | "open" | "all" | null) : null) ?? "open",
        overdue: sub === "list" ? i.options.getBoolean("overdue") ?? false : false,
        label: sub === "list" ? i.options.getString("label") ?? undefined : undefined,
        search: sub === "list" ? i.options.getString("search") ?? undefined : undefined,
        limit: 40,
      });
      const title = sub === "mine" ? "Your open tasks" : "Tasks";
      await i.reply({
        embeds: [new EmbedBuilder().setColor(COLOR.brand).setTitle(title)
          .setDescription(tasks.map((t) => taskLine(t)).join("\n").slice(0, 4000) || "Nothing here. 🎉")
          .setFooter({ text: tasks.length >= 40 ? "Showing the first 40. Narrow it down with the filters." : `${tasks.length} task${tasks.length === 1 ? "" : "s"}` })],
        flags: sub === "mine" ? MessageFlags.Ephemeral : undefined,
      });
      return;
    }

    if (sub === "view") {
      const { task: t, project: p } = getTask(actor, ref());
      await i.reply({ embeds: [taskEmbed(t, p, listComments(t.id))], components: taskButtons(t) });
      return;
    }

    if (sub === "edit") {
      const repeat = i.options.getString("repeat");
      const assignee = i.options.getUser("assignee");
      const { task: t, project: p } = updateTask(actor, ref(), {
        title: i.options.getString("title") ?? undefined,
        status: (i.options.getString("status") as Status | null) ?? undefined,
        priority: (i.options.getString("priority") as Priority | null) ?? undefined,
        dueAt: parseDueOption(i.options.getString("due"), actor.userId, actor.guildId),
        assigneeId: i.options.getBoolean("unassign") ? null : assignee?.id,
        description: i.options.getString("description") ?? undefined,
        labels: parseLabels(i.options.getString("labels")),
        projectRef: i.options.getString("project") ?? undefined,
        recurrence: repeat === null ? undefined : repeat === "none" ? null : (repeat as Recurrence),
      });
      await i.reply({ content: `✏️ Updated **#${t.number}**.`, embeds: [taskEmbed(t, p)], components: taskButtons(t), ...NO_PINGS });
      return;
    }

    if (sub === "assign") {
      const user = i.options.getUser("user") ?? i.user;
      if (user.bot) { await i.reply({ content: "Bots can't be assigned tasks.", flags: MessageFlags.Ephemeral }); return; }
      const { task: t } = updateTask(actor, ref(), { assigneeId: user.id });
      await i.reply({ content: `👤 **#${t.number}** is now assigned to <@${user.id}>.`, allowedMentions: { users: [user.id] } });
      return;
    }

    if (sub === "done") {
      const { task: t } = completeTask(actor, ref());
      await i.reply({ content: `✅ **#${t.number}** ${escapeMd(t.title)} is done.${t.recurrence ? " The next one has been scheduled." : ""}`, ...NO_PINGS });
      return;
    }

    if (sub === "comment") {
      addComment(actor, ref(), i.options.getString("text", true));
      await i.reply({ content: `💬 Comment added to **#${ref().replace(/^#/, "")}**.`, flags: MessageFlags.Ephemeral });
      return;
    }

    if (sub === "delete") {
      const { task: t } = deleteTask(actor, ref());
      await i.reply({ content: `🗑️ Deleted **#${t.number}** ${escapeMd(t.title)}.`, ...NO_PINGS });
      return;
    }
  },
};

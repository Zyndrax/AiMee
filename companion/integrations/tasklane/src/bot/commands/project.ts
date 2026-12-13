import { ChannelType, MessageFlags, SlashCommandBuilder } from "discord.js";
import type { Command } from "./common.js";
import { autocompleteRefs } from "./common.js";
import { actorFromInteraction } from "../actor.js";
import { createProject, getProject, listProjects, projectStats, updateProject } from "../../services/projects.js";
import { listTasks } from "../../services/tasks.js";
import { COLOR, escapeMd, progressBar, projectEmbed } from "../ui.js";
import { EmbedBuilder } from "discord.js";
import { limitsOf } from "../../services/entitlements.js";

export const project: Command = {
  data: new SlashCommandBuilder()
    .setName("project").setDescription("Create and manage projects")
    .setContexts(0) // servers only
    .addSubcommand((s) => s.setName("create").setDescription("Create a project")
      .addStringOption((o) => o.setName("name").setDescription("Project name").setRequired(true).setMaxLength(80))
      .addStringOption((o) => o.setName("description").setDescription("What it's about").setMaxLength(1000))
      .addChannelOption((o) => o.setName("updates_channel").setDescription("Post task updates here").addChannelTypes(ChannelType.GuildText, ChannelType.GuildAnnouncement))
      .addRoleOption((o) => o.setName("visible_to").setDescription("Only this role (plus managers) can see the project"))
      .addUserOption((o) => o.setName("lead").setDescription("Project lead (can manage this project)")))
    .addSubcommand((s) => s.setName("list").setDescription("List projects")
      .addBooleanOption((o) => o.setName("archived").setDescription("Include archived projects")))
    .addSubcommand((s) => s.setName("view").setDescription("Show a project's progress")
      .addStringOption((o) => o.setName("project").setDescription("Project").setRequired(true).setAutocomplete(true)))
    .addSubcommand((s) => s.setName("edit").setDescription("Change a project's settings")
      .addStringOption((o) => o.setName("project").setDescription("Project").setRequired(true).setAutocomplete(true))
      .addStringOption((o) => o.setName("name").setDescription("New name").setMaxLength(80))
      .addStringOption((o) => o.setName("description").setDescription("New description").setMaxLength(1000))
      .addChannelOption((o) => o.setName("updates_channel").setDescription("Post task updates here").addChannelTypes(ChannelType.GuildText, ChannelType.GuildAnnouncement))
      .addRoleOption((o) => o.setName("visible_to").setDescription("Restrict to a role"))
      .addBooleanOption((o) => o.setName("public").setDescription("Remove the role restriction"))
      .addUserOption((o) => o.setName("lead").setDescription("Project lead")))
    .addSubcommand((s) => s.setName("archive").setDescription("Archive a project (hides it and its tasks)")
      .addStringOption((o) => o.setName("project").setDescription("Project").setRequired(true).setAutocomplete(true)))
    .addSubcommand((s) => s.setName("unarchive").setDescription("Bring an archived project back")
      .addStringOption((o) => o.setName("project").setDescription("Project").setRequired(true).setAutocomplete(true))),

  autocomplete: autocompleteRefs,

  async execute(i) {
    const actor = actorFromInteraction(i);
    const sub = i.options.getSubcommand();

    if (sub === "create") {
      const p = createProject(actor, {
        name: i.options.getString("name", true),
        description: i.options.getString("description") ?? "",
        updatesChannelId: i.options.getChannel("updates_channel")?.id ?? null,
        accessRoleId: i.options.getRole("visible_to")?.id ?? null,
        leadId: i.options.getUser("lead")?.id ?? null,
      });
      await i.reply({ content: `📁 Created **${escapeMd(p.name)}**. Add tasks with \`/task add project:${p.name}\`.`, allowedMentions: { parse: [] } });
      return;
    }

    if (sub === "list") {
      const projects = listProjects(actor, { includeArchived: i.options.getBoolean("archived") ?? false });
      const limits = limitsOf(actor.guildId);
      const lines = projects.map((p) => {
        const s = projectStats(p.id);
        return `${p.archived ? "🗄️" : "📁"} **${escapeMd(p.name)}** — ${progressBar(s.progress, 8)} · ${s.open} open${s.overdue ? ` · ⚠️ ${s.overdue} overdue` : ""}`;
      });
      const active = projects.filter((p) => !p.archived).length;
      await i.reply({
        embeds: [new EmbedBuilder().setColor(COLOR.brand).setTitle("Projects")
          .setDescription(lines.join("\n").slice(0, 4000) || "No projects yet. Create one with `/project create`.")
          .setFooter({ text: Number.isFinite(limits.activeProjects) ? `${active}/${limits.activeProjects} active projects on the ${limits.label} plan` : `${limits.label} plan` })],
      });
      return;
    }

    if (sub === "view") {
      const p = getProject(actor, i.options.getString("project", true));
      const upcoming = listTasks(actor, { project: p.id, limit: 8 });
      await i.reply({ embeds: [projectEmbed(p, projectStats(p.id), upcoming)] });
      return;
    }

    if (sub === "edit") {
      const patch: Parameters<typeof updateProject>[2] = {};
      const name = i.options.getString("name"); if (name) patch.name = name;
      const desc = i.options.getString("description"); if (desc !== null) patch.description = desc;
      const ch = i.options.getChannel("updates_channel"); if (ch) patch.updates_channel_id = ch.id;
      const role = i.options.getRole("visible_to"); if (role) patch.access_role_id = role.id;
      if (i.options.getBoolean("public")) patch.access_role_id = null;
      const lead = i.options.getUser("lead"); if (lead) patch.lead_id = lead.id;
      const p = updateProject(actor, i.options.getString("project", true), patch);
      await i.reply({ content: `✏️ Updated **${escapeMd(p.name)}**.`, flags: MessageFlags.Ephemeral });
      return;
    }

    if (sub === "archive" || sub === "unarchive") {
      const p = updateProject(actor, i.options.getString("project", true), { archived: sub === "archive" ? 1 : 0 });
      await i.reply({ content: `${sub === "archive" ? "🗄️ Archived" : "📁 Restored"} **${escapeMd(p.name)}**.`, allowedMentions: { parse: [] } });
      return;
    }
  },
};

import type { AutocompleteInteraction, ChatInputCommandInteraction, Client, RESTPostAPIChatInputApplicationCommandsJSONBody } from "discord.js";
import { actorFromInteraction } from "../actor.js";
import { listProjects } from "../../services/projects.js";
import { listTasks } from "../../services/tasks.js";
import { tzFor } from "../../services/guilds.js";
import { parseDue } from "../../util/time.js";
import { UserError } from "../../services/errors.js";

export interface Command {
  data: { name: string; toJSON(): RESTPostAPIChatInputApplicationCommandsJSONBody };
  execute(i: ChatInputCommandInteraction, client: Client): Promise<void>;
  autocomplete?(i: AutocompleteInteraction): Promise<void>;
}

/** Shared autocomplete for "project" and "task" options. */
export async function autocompleteRefs(i: AutocompleteInteraction) {
  const focused = i.options.getFocused(true);
  let choices: { name: string; value: string }[] = [];
  try {
    const actor = actorFromInteraction(i);
    const q = String(focused.value).toLowerCase();
    if (focused.name === "project") {
      choices = listProjects(actor, { includeArchived: i.options.getSubcommand(false) === "unarchive" })
        .filter((p) => p.name.toLowerCase().includes(q))
        .map((p) => ({ name: `${p.archived ? "🗄️ " : ""}${p.name}`.slice(0, 100), value: p.name.slice(0, 100) }));
    } else if (focused.name === "task") {
      const num = q.replace(/^#/, "");
      choices = listTasks(actor, { status: "all", limit: 200 })
        .filter((t) => !q || String(t.number).startsWith(num) || t.title.toLowerCase().includes(q))
        .map((t) => ({ name: `#${t.number} ${t.status === "done" ? "✅ " : ""}${t.title}`.slice(0, 100), value: String(t.number) }));
    }
  } catch {
    choices = [];
  }
  await i.respond(choices.slice(0, 25));
}

export function parseDueOption(raw: string | null, userId: string, guildId: string | null): number | null | undefined {
  if (raw === null) return undefined;
  if (["none", "clear", "no", "-"].includes(raw.trim().toLowerCase())) return null;
  const ms = parseDue(raw, tzFor(userId, guildId));
  if (ms === null) throw new UserError(`I couldn't read the date "${raw}". Try "tomorrow 5pm", "fri", "in 3 days" or "2026-12-20 14:00".`);
  return ms;
}

export const parseLabels = (raw: string | null) => (raw === null ? undefined : raw.split(/[,\s]+/).filter(Boolean));

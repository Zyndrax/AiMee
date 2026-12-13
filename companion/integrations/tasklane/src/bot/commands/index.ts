import type { Command } from "./common.js";
import { project } from "./project.js";
import { task } from "./task.js";
import { alerts, privacy, remind } from "./personal.js";
import { standup, summary } from "./team.js";
import { ai, dashboard, help, premium, settings } from "./admin.js";

export const commands: Command[] = [project, task, remind, alerts, standup, summary, ai, settings, premium, dashboard, privacy, help];
export const commandMap = new Map(commands.map((c) => [c.data.name, c]));

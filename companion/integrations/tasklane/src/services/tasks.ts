import { getDb, now, tx } from "../db/index.js";
import { type Actor, type Comment, type Priority, type Project, type Recurrence, type Status, type Task, PRIORITIES, RECURRENCES, STATUSES } from "./types.js";
import { canDeleteTask, canEditTask, canSeeProject, ensure } from "./access.js";
import { notFound, UserError } from "./errors.js";
import { getProject, getProjectRaw } from "./projects.js";
import { limitsOf, requireFeature } from "./entitlements.js";
import { logActivity } from "./activity.js";
import { events } from "./events.js";
import { ensureUser, tzFor } from "./guilds.js";
import { nextOccurrence } from "../util/time.js";

export interface TaskInput {
  title?: string;
  description?: string;
  status?: Status;
  priority?: Priority;
  assigneeId?: string | null;
  dueAt?: number | null;
  labels?: string[];
  recurrence?: Recurrence | null;
}

function validate(i: TaskInput) {
  if (i.title !== undefined) {
    i.title = i.title.trim().slice(0, 200);
    if (!i.title) throw new UserError("A task needs a title.");
  }
  if (i.description !== undefined) i.description = i.description.trim().slice(0, 4000);
  if (i.status !== undefined && !STATUSES.includes(i.status)) throw new UserError(`Status must be one of: ${STATUSES.join(", ")}.`);
  if (i.priority !== undefined && !PRIORITIES.includes(i.priority)) throw new UserError(`Priority must be one of: ${PRIORITIES.join(", ")}.`);
  if (i.recurrence && !RECURRENCES.includes(i.recurrence)) throw new UserError(`Repeat must be one of: ${RECURRENCES.join(", ")}.`);
  if (i.labels) i.labels = [...new Set(i.labels.map((l) => l.trim().toLowerCase().slice(0, 32)).filter(Boolean))].slice(0, 10);
  if (i.assigneeId !== undefined && i.assigneeId !== null && !/^\d{5,25}$/.test(i.assigneeId)) throw new UserError("Assignee must be a Discord user.");
}

function nextNumber(guildId: string): number {
  const db = getDb();
  db.prepare("INSERT INTO task_seq (guild_id, next_number) VALUES (?, 1) ON CONFLICT(guild_id) DO NOTHING").run(guildId);
  const { next_number } = db.prepare("SELECT next_number FROM task_seq WHERE guild_id = ?").get(guildId) as { next_number: number };
  db.prepare("UPDATE task_seq SET next_number = next_number + 1 WHERE guild_id = ?").run(guildId);
  return next_number;
}

export function openTaskCount(guildId: string): number {
  return (getDb().prepare("SELECT COUNT(*) AS n FROM tasks WHERE guild_id = ? AND status != 'done'").get(guildId) as { n: number }).n;
}

export function createTask(actor: Actor, projectRef: string | number, input: TaskInput & { title: string }): { task: Task; project: Project } {
  validate(input);
  const project = getProject(actor, projectRef);
  if (project.archived) throw new UserError(`"${project.name}" is archived. Unarchive it to add tasks.`);
  const limits = limitsOf(actor.guildId);
  if (openTaskCount(actor.guildId) >= limits.openTasks) throw new UserError(`This server has reached its limit of ${limits.openTasks} open tasks. Close some, or use /premium to upgrade.`, "limit");
  if (input.recurrence) requireFeature(actor.guildId, "recurringTasks", "Recurring tasks");
  if (input.recurrence && !input.dueAt) throw new UserError("A repeating task needs a due date to repeat from.");
  if (input.assigneeId) ensureUser(input.assigneeId);
  const task = tx(() => {
    const t = now();
    const status = input.status ?? "todo";
    const r = getDb().prepare(
      `INSERT INTO tasks (guild_id, project_id, number, title, description, status, priority, assignee_id, due_at, labels, recurrence, created_by, completed_at, created_at, updated_at)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
    ).run(actor.guildId, project.id, nextNumber(actor.guildId), input.title, input.description ?? "", status, input.priority ?? "normal",
      input.assigneeId ?? null, input.dueAt ?? null, JSON.stringify(input.labels ?? []), input.recurrence ?? null, actor.userId,
      status === "done" ? t : null, t, t);
    const task = getDb().prepare("SELECT * FROM tasks WHERE id = ?").get(Number(r.lastInsertRowid)) as unknown as Task;
    logActivity(actor.guildId, project.id, task.id, actor.userId, "task.created", { title: task.title });
    return task;
  });
  events.emitEvent("task.created", { task, project, actorId: actor.userId });
  return { task, project };
}

/** Find a task by its per-server number ("12" or "#12"), enforcing visibility. */
export function getTask(actor: Actor, ref: string | number): { task: Task; project: Project } {
  const n = Number(String(ref).replace(/^#/, ""));
  if (!Number.isInteger(n)) throw notFound("Task");
  const task = getDb().prepare("SELECT * FROM tasks WHERE guild_id = ? AND number = ?").get(actor.guildId, n) as Task | undefined;
  const project = task && getProjectRaw(task.project_id);
  if (!task || !project || !canSeeProject(actor, project)) throw notFound(`Task #${n}`);
  return { task, project };
}

export interface TaskFilter {
  project?: string | number;
  assigneeId?: string | null;
  status?: Status | "open" | "all";
  overdue?: boolean;
  label?: string;
  search?: string;
  limit?: number;
}

export function listTasks(actor: Actor, f: TaskFilter = {}): Task[] {
  const where = ["t.guild_id = ?"];
  const args: (string | number | null)[] = [actor.guildId];
  if (f.project !== undefined) { where.push("t.project_id = ?"); args.push(getProject(actor, f.project).id); }
  if (f.assigneeId === null) where.push("t.assignee_id IS NULL");
  else if (f.assigneeId) { where.push("t.assignee_id = ?"); args.push(f.assigneeId); }
  const status = f.status ?? "open";
  if (status === "open") where.push("t.status != 'done'");
  else if (status !== "all") { where.push("t.status = ?"); args.push(status); }
  if (f.overdue) { where.push("t.status != 'done' AND t.due_at IS NOT NULL AND t.due_at < ?"); args.push(now()); }
  if (f.label) { where.push("EXISTS (SELECT 1 FROM json_each(t.labels) WHERE value = ?)"); args.push(f.label.toLowerCase()); }
  if (f.search) { where.push("(t.title LIKE ? OR t.description LIKE ?)"); args.push(`%${f.search}%`, `%${f.search}%`); }
  const rows = getDb().prepare(
    `SELECT t.* FROM tasks t JOIN projects p ON p.id = t.project_id WHERE ${where.join(" AND ")} AND p.archived = 0
     ORDER BY CASE t.status WHEN 'done' THEN 1 ELSE 0 END, t.due_at IS NULL, t.due_at,
       CASE t.priority WHEN 'urgent' THEN 0 WHEN 'high' THEN 1 WHEN 'normal' THEN 2 ELSE 3 END, t.number
     LIMIT ?`,
  ).all(...args, Math.min(f.limit ?? 50, 500)) as unknown as Task[];
  const visible = new Map<number, boolean>();
  return rows.filter((t) => {
    if (!visible.has(t.project_id)) visible.set(t.project_id, canSeeProject(actor, getProjectRaw(t.project_id)!));
    return visible.get(t.project_id);
  });
}

/** Tasks assigned to a person across every server (for DMs and "my tasks"). */
export function tasksAssignedTo(userId: string, opts: { guildId?: string; limit?: number } = {}): (Task & { project_name: string })[] {
  return getDb().prepare(
    `SELECT t.*, p.name AS project_name FROM tasks t JOIN projects p ON p.id = t.project_id
     JOIN guilds g ON g.id = t.guild_id
     WHERE t.assignee_id = ? AND t.status != 'done' AND p.archived = 0 AND g.left_at IS NULL ${opts.guildId ? "AND t.guild_id = ?" : ""}
     ORDER BY t.due_at IS NULL, t.due_at, t.number LIMIT ?`,
  ).all(...[userId, ...(opts.guildId ? [opts.guildId] : []), opts.limit ?? 25]) as unknown as (Task & { project_name: string })[];
}

export function updateTask(actor: Actor, ref: string | number, patch: TaskInput & { projectRef?: string | number }): { task: Task; project: Project } {
  validate(patch);
  const { task, project } = getTask(actor, ref);
  ensure(canEditTask(actor, task, project), "Only the assignee, the creator, the project lead or managers can change this task.");
  if (patch.recurrence) requireFeature(actor.guildId, "recurringTasks", "Recurring tasks");
  if (patch.assigneeId) ensureUser(patch.assigneeId);

  const map: Record<string, [keyof Task, unknown]> = {
    title: ["title", patch.title], description: ["description", patch.description], status: ["status", patch.status],
    priority: ["priority", patch.priority], assigneeId: ["assignee_id", patch.assigneeId], dueAt: ["due_at", patch.dueAt],
    labels: ["labels", patch.labels && JSON.stringify(patch.labels)], recurrence: ["recurrence", patch.recurrence],
  };
  let targetProject = project;
  if (patch.projectRef !== undefined) {
    targetProject = getProject(actor, patch.projectRef);
    if (targetProject.archived) throw new UserError("Can't move a task into an archived project.");
    map.project = ["project_id", targetProject.id];
  }
  const changes: Record<string, { from: unknown; to: unknown }> = {};
  for (const [, [col, val]] of Object.entries(map)) {
    if (val === undefined || task[col] === val) continue;
    changes[col] = { from: task[col], to: val };
  }
  if (!Object.keys(changes).length) return { task, project };

  const updated = tx(() => {
    const t = now();
    const cols = Object.keys(changes);
    const sets = cols.map((c) => `${c} = ?`);
    const vals = cols.map((c) => changes[c].to as string | number | null);
    if (changes.status) { sets.push("completed_at = ?"); vals.push(changes.status.to === "done" ? t : null); }
    getDb().prepare(`UPDATE tasks SET ${sets.join(", ")}, updated_at = ? WHERE id = ?`).run(...vals, t, task.id);
    logActivity(actor.guildId, targetProject.id, task.id, actor.userId, "task.updated", changes);
    return getDb().prepare("SELECT * FROM tasks WHERE id = ?").get(task.id) as unknown as Task;
  });
  events.emitEvent("task.updated", { task: updated, project: targetProject, actorId: actor.userId, changes });

  // Recurring: completing creates the next occurrence.
  if (changes.status?.to === "done" && updated.recurrence && updated.due_at) {
    const tz = tzFor(updated.assignee_id, updated.guild_id);
    createTask(actor, targetProject.id, {
      title: updated.title, description: updated.description, priority: updated.priority, assigneeId: updated.assignee_id,
      dueAt: nextOccurrence(updated.due_at, updated.recurrence, tz), labels: JSON.parse(updated.labels), recurrence: updated.recurrence,
    });
  }
  return { task: updated, project: targetProject };
}

export const completeTask = (actor: Actor, ref: string | number) => updateTask(actor, ref, { status: "done" });

export function deleteTask(actor: Actor, ref: string | number) {
  const { task, project } = getTask(actor, ref);
  ensure(canDeleteTask(actor, task, project), "Only the creator, the project lead or managers can delete this task.");
  getDb().prepare("DELETE FROM tasks WHERE id = ?").run(task.id);
  logActivity(actor.guildId, project.id, null, actor.userId, "task.deleted", { number: task.number, title: task.title });
  events.emitEvent("task.deleted", { task, project, actorId: actor.userId });
  return { task, project };
}

export function addComment(actor: Actor, ref: string | number, body: string): Comment {
  const { task, project } = getTask(actor, ref);
  const text = body.trim().slice(0, 2000);
  if (!text) throw new UserError("A comment can't be empty.");
  const r = getDb().prepare("INSERT INTO comments (task_id, author_id, body, created_at) VALUES (?, ?, ?, ?)").run(task.id, actor.userId, text, now());
  logActivity(actor.guildId, project.id, task.id, actor.userId, "comment.added", {});
  events.emitEvent("comment.added", { task, project, actorId: actor.userId, body: text });
  return getDb().prepare("SELECT * FROM comments WHERE id = ?").get(Number(r.lastInsertRowid)) as unknown as Comment;
}

export function listComments(taskId: number, limit = 10): Comment[] {
  return getDb().prepare("SELECT * FROM comments WHERE task_id = ? ORDER BY created_at DESC LIMIT ?").all(taskId, limit) as unknown as Comment[];
}

/** Workload per assignee (open tasks) for summaries. */
export function workload(projectId: number): { assignee_id: string | null; open: number; overdue: number }[] {
  return getDb().prepare(
    `SELECT assignee_id, COUNT(*) AS open, SUM(CASE WHEN due_at IS NOT NULL AND due_at < ? THEN 1 ELSE 0 END) AS overdue
     FROM tasks WHERE project_id = ? AND status != 'done' GROUP BY assignee_id ORDER BY open DESC`,
  ).all(now(), projectId) as { assignee_id: string | null; open: number; overdue: number }[];
}

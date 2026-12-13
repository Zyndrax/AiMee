import { getDb, now } from "../db/index.js";
import type { Project, Task } from "./types.js";
import { STATUS_LABEL } from "./types.js";
import { projectStats, type ProjectStats } from "./projects.js";
import { workload } from "./tasks.js";

export interface ProjectSummary {
  project: Project;
  days: number;
  stats: ProjectStats;
  completed: Task[];
  created: Task[];
  overdue: Task[];
  blocked: Task[];
  dueSoon: Task[];
  workload: { assignee_id: string | null; open: number; overdue: number }[];
}

export function buildSummary(project: Project, days = 7, at = now()): ProjectSummary {
  const since = at - days * 86_400_000;
  const q = (sql: string, ...args: (string | number)[]) => getDb().prepare(sql).all(project.id, ...args) as unknown as Task[];
  return {
    project, days,
    stats: projectStats(project.id, at),
    completed: q("SELECT * FROM tasks WHERE project_id = ? AND status = 'done' AND completed_at >= ? ORDER BY completed_at DESC LIMIT 50", since),
    created: q("SELECT * FROM tasks WHERE project_id = ? AND created_at >= ? ORDER BY created_at DESC LIMIT 50", since),
    overdue: q("SELECT * FROM tasks WHERE project_id = ? AND status != 'done' AND due_at IS NOT NULL AND due_at < ? ORDER BY due_at LIMIT 25", at),
    blocked: q("SELECT * FROM tasks WHERE project_id = ? AND status = 'blocked' ORDER BY updated_at LIMIT 25"),
    dueSoon: q("SELECT * FROM tasks WHERE project_id = ? AND status != 'done' AND due_at >= ? AND due_at < ? ORDER BY due_at LIMIT 25", at, at + 7 * 86_400_000),
    workload: workload(project.id),
  };
}

/** Plain-text rendering used as AI input and for exports. User text is quoted, not interpreted. */
export function summaryAsText(s: ProjectSummary, nameOf: (id: string | null) => string = (id) => (id ? `user ${id}` : "unassigned")): string {
  const line = (t: Task) => `#${t.number} "${t.title}" [${STATUS_LABEL[t.status]}, ${t.priority}]` +
    `${t.assignee_id ? ` assignee: ${nameOf(t.assignee_id)}` : ""}${t.due_at ? ` due: ${new Date(t.due_at).toISOString().slice(0, 16)}Z` : ""}`;
  const block = (title: string, list: Task[]) => `${title} (${list.length}):\n${list.map(line).join("\n") || "none"}`;
  return [
    `Project: "${s.project.name}"${s.project.description ? ` — ${s.project.description}` : ""}`,
    `Period: last ${s.days} days. Now: ${new Date().toISOString().slice(0, 16)}Z`,
    `Totals: ${s.stats.total} tasks, ${s.stats.open} open, ${s.stats.done} done (${s.stats.progress}%), ${s.stats.overdue} overdue, ${s.stats.blocked} blocked.`,
    block("Completed in period", s.completed),
    block("Created in period", s.created),
    block("Overdue", s.overdue),
    block("Blocked", s.blocked),
    block("Due in the next 7 days", s.dueSoon),
    `Open work per person:\n${s.workload.map((w) => `${nameOf(w.assignee_id)}: ${w.open} open, ${w.overdue} overdue`).join("\n") || "none"}`,
  ].join("\n\n");
}

export function projectCsv(projectId: number): string {
  const rows = getDb().prepare("SELECT number, title, description, status, priority, assignee_id, due_at, labels, created_by, created_at, completed_at FROM tasks WHERE project_id = ? ORDER BY number").all(projectId) as Record<string, unknown>[];
  const head = ["number", "title", "description", "status", "priority", "assignee_id", "due_at", "labels", "created_by", "created_at", "completed_at"];
  const cell = (v: unknown) => {
    let s = v === null || v === undefined ? "" : typeof v === "number" && String(v).length === 13 ? new Date(v).toISOString() : String(v);
    if (/^[=+\-@\t\r]/.test(s)) s = `'${s}`; // neutralise spreadsheet formulas
    return `"${s.replace(/"/g, '""')}"`;
  };
  return [head.join(","), ...rows.map((r) => head.map((h) => cell(r[h])).join(","))].join("\n");
}

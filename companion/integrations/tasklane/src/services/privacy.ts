import { getDb, tx } from "../db/index.js";

/** Everything stored about one person, for /privacy export. */
export function exportUserData(userId: string) {
  const db = getDb();
  const q = (sql: string) => db.prepare(sql).all(userId);
  return {
    exported_at: new Date().toISOString(),
    user: db.prepare("SELECT * FROM users WHERE id = ?").get(userId) ?? null,
    tasks_assigned: q("SELECT guild_id, project_id, number, title, description, status, priority, due_at, labels, created_at, updated_at FROM tasks WHERE assignee_id = ?"),
    tasks_created: q("SELECT guild_id, project_id, number, title, status, created_at FROM tasks WHERE created_by = ?"),
    comments: q("SELECT task_id, body, created_at FROM comments WHERE author_id = ?"),
    reminders: q("SELECT guild_id, task_id, text, remind_at, sent_at FROM reminders WHERE user_id = ?"),
    standup_answers: q("SELECT run_id, answers, created_at FROM standup_answers WHERE user_id = ?"),
    activity: q("SELECT guild_id, project_id, task_id, action, created_at FROM activity WHERE actor_id = ? ORDER BY created_at DESC LIMIT 5000"),
    api_tokens: q("SELECT name, created_at, last_used_at, expires_at, revoked_at FROM api_tokens WHERE user_id = ?"),
  };
}

export const DELETED_USER = "0";

/**
 * Delete a person's personal data. Shared project records stay (they belong to the team), but
 * are de-identified: their comments and standup answers are removed, they are unassigned, and
 * their id in authorship and history is replaced.
 */
export function deleteUserData(userId: string) {
  tx(() => {
    const db = getDb();
    db.prepare("DELETE FROM comments WHERE author_id = ?").run(userId);
    db.prepare("DELETE FROM standup_answers WHERE user_id = ?").run(userId);
    db.prepare("DELETE FROM reminders WHERE user_id = ?").run(userId);
    db.prepare("DELETE FROM api_tokens WHERE user_id = ?").run(userId);
    db.prepare("DELETE FROM web_sessions WHERE user_id = ?").run(userId);
    db.prepare("UPDATE tasks SET assignee_id = NULL WHERE assignee_id = ?").run(userId);
    db.prepare("UPDATE tasks SET created_by = ? WHERE created_by = ?").run(DELETED_USER, userId);
    db.prepare("UPDATE projects SET created_by = ? WHERE created_by = ?").run(DELETED_USER, userId);
    db.prepare("UPDATE projects SET lead_id = NULL WHERE lead_id = ?").run(userId);
    db.prepare("UPDATE activity SET actor_id = ?, detail = '{}' WHERE actor_id = ?").run(DELETED_USER, userId);
    db.prepare("UPDATE standups SET created_by = ? WHERE created_by = ?").run(DELETED_USER, userId);
    db.prepare("DELETE FROM user_guilds WHERE user_id = ?").run(userId);
    db.prepare("DELETE FROM pending_dms WHERE user_id = ?").run(userId);
    for (const s of db.prepare("SELECT id, participants FROM standups WHERE participants LIKE ?").all(`%"${userId}"%`) as { id: number; participants: string }[]) {
      const left = (JSON.parse(s.participants) as string[]).filter((id) => id !== userId);
      db.prepare("UPDATE standups SET participants = ? WHERE id = ?").run(JSON.stringify(left), s.id);
    }
    db.prepare("DELETE FROM users WHERE id = ?").run(userId);
  });
}

/** Ordered migrations. Append new entries; never edit an applied one. */
export const migrations: string[] = [
  /* 1: initial schema */ `
CREATE TABLE guilds (
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL DEFAULT '',
  timezone TEXT NOT NULL DEFAULT 'UTC',
  pm_role_id TEXT,
  default_updates_channel_id TEXT,
  digest_channel_id TEXT,
  ai_mode TEXT NOT NULL DEFAULT 'off' CHECK (ai_mode IN ('off','byok','hosted')),
  ai_key_enc TEXT,
  left_at INTEGER,
  created_at INTEGER NOT NULL
);

CREATE TABLE users (
  id TEXT PRIMARY KEY,
  username TEXT NOT NULL DEFAULT '',
  timezone TEXT,
  alert_assigned INTEGER NOT NULL DEFAULT 1,
  alert_due_soon INTEGER NOT NULL DEFAULT 1,
  alert_overdue INTEGER NOT NULL DEFAULT 1,
  alert_comments INTEGER NOT NULL DEFAULT 1,
  alert_status INTEGER NOT NULL DEFAULT 1,
  due_soon_hours INTEGER NOT NULL DEFAULT 24,
  digest_frequency TEXT NOT NULL DEFAULT 'weekly' CHECK (digest_frequency IN ('off','daily','weekly')),
  digest_hour INTEGER NOT NULL DEFAULT 9,
  quiet_start INTEGER,
  quiet_end INTEGER,
  dm_failed_at INTEGER,
  created_at INTEGER NOT NULL
);

CREATE TABLE projects (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  guild_id TEXT NOT NULL REFERENCES guilds(id) ON DELETE CASCADE,
  name TEXT NOT NULL,
  description TEXT NOT NULL DEFAULT '',
  updates_channel_id TEXT,
  access_role_id TEXT,
  lead_id TEXT,
  archived INTEGER NOT NULL DEFAULT 0,
  created_by TEXT NOT NULL,
  created_at INTEGER NOT NULL,
  updated_at INTEGER NOT NULL
);
CREATE UNIQUE INDEX projects_guild_name ON projects(guild_id, name COLLATE NOCASE);

CREATE TABLE task_seq (guild_id TEXT PRIMARY KEY, next_number INTEGER NOT NULL);

CREATE TABLE tasks (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  guild_id TEXT NOT NULL REFERENCES guilds(id) ON DELETE CASCADE,
  project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  number INTEGER NOT NULL,
  title TEXT NOT NULL,
  description TEXT NOT NULL DEFAULT '',
  status TEXT NOT NULL DEFAULT 'todo' CHECK (status IN ('todo','in_progress','review','blocked','done')),
  priority TEXT NOT NULL DEFAULT 'normal' CHECK (priority IN ('low','normal','high','urgent')),
  assignee_id TEXT,
  due_at INTEGER,
  labels TEXT NOT NULL DEFAULT '[]',
  recurrence TEXT CHECK (recurrence IN ('daily','weekly','monthly')),
  created_by TEXT NOT NULL,
  completed_at INTEGER,
  created_at INTEGER NOT NULL,
  updated_at INTEGER NOT NULL
);
CREATE UNIQUE INDEX tasks_guild_number ON tasks(guild_id, number);
CREATE INDEX tasks_assignee ON tasks(assignee_id, status);
CREATE INDEX tasks_due ON tasks(due_at) WHERE status != 'done';

CREATE TABLE comments (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  task_id INTEGER NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
  author_id TEXT NOT NULL,
  body TEXT NOT NULL,
  created_at INTEGER NOT NULL
);

CREATE TABLE activity (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  guild_id TEXT NOT NULL REFERENCES guilds(id) ON DELETE CASCADE,
  project_id INTEGER,
  task_id INTEGER,
  actor_id TEXT NOT NULL,
  action TEXT NOT NULL,
  detail TEXT NOT NULL DEFAULT '{}',
  created_at INTEGER NOT NULL
);
CREATE INDEX activity_project ON activity(project_id, created_at);

CREATE TABLE reminders (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id TEXT NOT NULL,
  guild_id TEXT,
  task_id INTEGER REFERENCES tasks(id) ON DELETE CASCADE,
  text TEXT NOT NULL,
  remind_at INTEGER NOT NULL,
  sent_at INTEGER,
  created_at INTEGER NOT NULL
);
CREATE INDEX reminders_due ON reminders(remind_at) WHERE sent_at IS NULL;

CREATE TABLE alerts_sent (key TEXT PRIMARY KEY, sent_at INTEGER NOT NULL);

CREATE TABLE standups (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  guild_id TEXT NOT NULL REFERENCES guilds(id) ON DELETE CASCADE,
  project_id INTEGER REFERENCES projects(id) ON DELETE CASCADE,
  channel_id TEXT NOT NULL,
  time TEXT NOT NULL,
  days INTEGER NOT NULL DEFAULT 62,
  questions TEXT NOT NULL,
  participants TEXT NOT NULL DEFAULT '[]',
  role_id TEXT,
  active INTEGER NOT NULL DEFAULT 1,
  created_by TEXT NOT NULL,
  created_at INTEGER NOT NULL
);

CREATE TABLE standup_runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  standup_id INTEGER NOT NULL REFERENCES standups(id) ON DELETE CASCADE,
  run_date TEXT NOT NULL,
  opened_at INTEGER NOT NULL,
  closes_at INTEGER NOT NULL,
  summarized_at INTEGER,
  UNIQUE (standup_id, run_date)
);

CREATE TABLE standup_answers (
  run_id INTEGER NOT NULL REFERENCES standup_runs(id) ON DELETE CASCADE,
  user_id TEXT NOT NULL,
  answers TEXT NOT NULL,
  created_at INTEGER NOT NULL,
  PRIMARY KEY (run_id, user_id)
);

CREATE TABLE subscriptions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  guild_id TEXT NOT NULL,
  provider TEXT NOT NULL CHECK (provider IN ('stripe','discord','manual')),
  external_id TEXT NOT NULL,
  customer_id TEXT,
  tier TEXT NOT NULL CHECK (tier IN ('pro','team')),
  status TEXT NOT NULL,
  current_period_end INTEGER,
  updated_at INTEGER NOT NULL,
  UNIQUE (provider, external_id)
);
CREATE INDEX subscriptions_guild ON subscriptions(guild_id);

CREATE TABLE usage (
  scope TEXT NOT NULL,
  metric TEXT NOT NULL,
  period TEXT NOT NULL,
  count INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (scope, metric, period)
);

CREATE TABLE api_tokens (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id TEXT NOT NULL,
  name TEXT NOT NULL,
  token_hash TEXT NOT NULL UNIQUE,
  last_used_at INTEGER,
  expires_at INTEGER,
  revoked_at INTEGER,
  created_at INTEGER NOT NULL
);

CREATE TABLE web_sessions (
  id_hash TEXT PRIMARY KEY,
  user_id TEXT NOT NULL,
  username TEXT NOT NULL,
  access_token_enc TEXT NOT NULL,
  csrf TEXT NOT NULL,
  expires_at INTEGER NOT NULL
);
`,
  /* 2: membership hints and deferred DMs */ `
CREATE TABLE user_guilds (
  user_id TEXT NOT NULL,
  guild_id TEXT NOT NULL,
  seen_at INTEGER NOT NULL,
  PRIMARY KEY (user_id, guild_id)
);
CREATE TABLE pending_dms (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id TEXT NOT NULL,
  payload TEXT NOT NULL,
  deliver_at INTEGER NOT NULL,
  created_at INTEGER NOT NULL
);
CREATE INDEX pending_dms_due ON pending_dms(deliver_at);
`,
];

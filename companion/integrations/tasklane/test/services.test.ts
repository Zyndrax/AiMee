import { test } from "node:test";
import assert from "node:assert/strict";

process.env.SESSION_SECRET = "x".repeat(40);
process.env.ENCRYPTION_KEY = Buffer.alloc(32, 7).toString("base64");
process.env.STRIPE_SECRET_KEY = "";

const { openDb, setDb } = await import("../src/db/index.js");
const time = await import("../src/util/time.js");
const crypto = await import("../src/util/crypto.js");
const projects = await import("../src/services/projects.js");
const tasks = await import("../src/services/tasks.js");
const guilds = await import("../src/services/guilds.js");
const ent = await import("../src/services/entitlements.js");
const tokens = await import("../src/services/tokens.js");
const privacy = await import("../src/services/privacy.js");
const standups = await import("../src/services/standups.js");
const reminders = await import("../src/services/reminders.js");
const summary = await import("../src/services/summary.js");
const { events } = await import("../src/services/events.js");
const { UserError } = await import("../src/services/errors.js");
import type { Actor } from "../src/services/types.js";

function fresh() {
  setDb(openDb(":memory:"));
  guilds.ensureGuild("g1", "Guild One");
}
const admin: Actor = { userId: "100000", guildId: "g1", isAdmin: true, roleIds: [] };
const member: Actor = { userId: "200000", guildId: "g1", isAdmin: false, roleIds: ["r-member"] };
const outsider: Actor = { userId: "300000", guildId: "g1", isAdmin: false, roleIds: [] };

// ── time ──
test("zonedToUtc handles DST in New York", () => {
  const summer = time.zonedToUtc(2026, 7, 1, 9, 0, "America/New_York");
  assert.equal(new Date(summer).toISOString(), "2026-07-01T13:00:00.000Z");
  const winter = time.zonedToUtc(2026, 12, 1, 9, 0, "America/New_York");
  assert.equal(new Date(winter).toISOString(), "2026-12-01T14:00:00.000Z");
});

test("parseDue understands common phrases", () => {
  const now = Date.parse("2026-12-11T10:00:00Z"); // Friday, 10:00 in London
  const tz = "Europe/London";
  const iso = (s: string) => new Date(time.parseDue(s, tz, now)!).toISOString();
  assert.equal(iso("tomorrow"), "2026-12-12T17:00:00.000Z");
  assert.equal(iso("tomorrow 9am"), "2026-12-12T09:00:00.000Z");
  assert.equal(iso("mon 14:30"), "2026-12-14T14:30:00.000Z");
  assert.equal(iso("fri"), "2026-12-18T17:00:00.000Z"); // never today
  assert.equal(iso("2026-12-20"), "2026-12-20T17:00:00.000Z");
  assert.equal(iso("dec 24 at 5pm"), "2026-12-24T17:00:00.000Z");
  assert.equal(iso("3 jan"), "2027-01-03T17:00:00.000Z"); // rolls to next year
  assert.equal(iso("9am"), "2026-12-12T09:00:00.000Z"); // past time today → tomorrow
  assert.equal(iso("in 3 days"), "2026-12-14T10:00:00.000Z");
  assert.equal(time.parseDue("someday", tz, now), null);
  assert.equal(time.parseDue("13pm", tz, now), null);
});

test("parseDuration and quiet hours", () => {
  assert.equal(time.parseDuration("2h"), 7_200_000);
  assert.equal(time.parseDuration("1 day"), 86_400_000);
  assert.equal(time.parseDuration("soon"), null);
  assert.ok(time.inQuietHours(23, 22, 7));
  assert.ok(time.inQuietHours(3, 22, 7));
  assert.ok(!time.inQuietHours(12, 22, 7));
  assert.ok(!time.inQuietHours(12, null, null));
});

test("nextOccurrence keeps wall-clock time across DST and month ends", () => {
  const tz = "Europe/London";
  const before = time.zonedToUtc(2026, 3, 28, 9, 0, tz); // day before DST starts
  assert.equal(new Date(time.nextOccurrence(before, "daily", tz)).toISOString(), "2026-03-29T08:00:00.000Z");
  const jan31 = time.zonedToUtc(2027, 1, 31, 9, 0, tz);
  assert.equal(new Date(time.nextOccurrence(jan31, "monthly", tz)).toISOString(), "2027-02-28T09:00:00.000Z");
});

// ── crypto ──
test("encrypt/decrypt round-trips and detects tampering", () => {
  const blob = crypto.encrypt("sk-ant-secret");
  assert.notEqual(blob, "sk-ant-secret");
  assert.equal(crypto.decrypt(blob), "sk-ant-secret");
  const parts = blob.split(".");
  parts[3] = parts[3].slice(0, -2) + (parts[3].endsWith("A") ? "BB" : "AA");
  assert.throws(() => crypto.decrypt(parts.join(".")));
});

// ── projects & permissions ──
test("only managers create projects; role-restricted projects are hidden", () => {
  fresh();
  assert.throws(() => projects.createProject(member, { name: "Nope" }), UserError);
  const open = projects.createProject(admin, { name: "Website" });
  const secret = projects.createProject(admin, { name: "Secret", accessRoleId: "r-core" });
  assert.equal(projects.listProjects(member).length, 1);
  assert.equal(projects.listProjects({ ...member, roleIds: ["r-core"] }).length, 2);
  assert.throws(() => projects.getProject(member, secret.id), /not found/);
  assert.equal(projects.getProject(member, "website").id, open.id);
  assert.throws(() => projects.createProject(admin, { name: "WEBSITE" }), /already exists/);
});

test("PM role can manage projects", () => {
  fresh();
  guilds.updateGuild("g1", { pm_role_id: "r-pm" });
  const p = projects.createProject({ ...member, roleIds: ["r-pm"] }, { name: "Ops" });
  assert.equal(p.name, "Ops");
});

test("free tier limits active projects", () => {
  fresh();
  for (const n of ["A", "B", "C"]) projects.createProject(admin, { name: n });
  assert.throws(() => projects.createProject(admin, { name: "D" }), /limit of 3/);
  ent.upsertSubscription({ guildId: "g1", provider: "manual", externalId: "x", tier: "pro", status: "active" });
  assert.equal(ent.tierOf("g1"), "pro");
  projects.createProject(admin, { name: "D" });
});

// ── tasks ──
test("task lifecycle with numbering, permissions, events and comments", () => {
  fresh();
  projects.createProject(admin, { name: "App" });
  const seen: string[] = [];
  const onCreate = () => seen.push("created");
  const onUpdate = () => seen.push("updated");
  events.on("task.created", onCreate);
  events.on("task.updated", onUpdate);

  const { task: t1 } = tasks.createTask(member, "App", { title: "Write spec", assigneeId: "200000", labels: ["Docs", "docs", " spec "] });
  const { task: t2 } = tasks.createTask(member, "App", { title: "Build it", dueAt: Date.now() - 1000 });
  assert.equal(t1.number, 1);
  assert.equal(t2.number, 2);
  assert.deepEqual(JSON.parse(t1.labels), ["docs", "spec"]);

  // outsider can see but not edit someone else's task
  assert.throws(() => tasks.updateTask(outsider, 1, { status: "done" }), /Only the assignee/);
  const { task: done } = tasks.completeTask(member, "#1");
  assert.equal(done.status, "done");
  assert.ok(done.completed_at);

  assert.equal(tasks.listTasks(member, { overdue: true }).length, 1);
  assert.equal(tasks.listTasks(member, { label: "docs", status: "all" }).length, 1);
  assert.equal(tasks.listTasks(member).length, 1); // open only

  tasks.addComment(outsider, 2, "Looks good");
  assert.equal(tasks.listComments(t2.id).length, 1);
  assert.throws(() => tasks.deleteTask(outsider, 2), /Only the creator/);
  tasks.deleteTask(member, 2);
  assert.throws(() => tasks.getTask(member, 2), /not found/);

  assert.deepEqual(seen, ["created", "created", "updated"]);
  events.off("task.created", onCreate);
  events.off("task.updated", onUpdate);
});

test("recurring tasks are premium and roll forward on completion", () => {
  fresh();
  projects.createProject(admin, { name: "Chores" });
  const due = Date.parse("2026-12-14T09:00:00Z");
  assert.throws(() => tasks.createTask(admin, "Chores", { title: "Backup", dueAt: due, recurrence: "weekly" }), /premium/);
  ent.upsertSubscription({ guildId: "g1", provider: "manual", externalId: "x", tier: "pro", status: "active" });
  tasks.createTask(admin, "Chores", { title: "Backup", dueAt: due, recurrence: "weekly" });
  tasks.completeTask(admin, 1);
  const { task: next } = tasks.getTask(admin, 2);
  assert.equal(next.title, "Backup");
  assert.equal(new Date(next.due_at!).toISOString(), "2026-12-21T09:00:00.000Z");
});

test("open task limit is enforced", () => {
  fresh();
  projects.createProject(admin, { name: "Big" });
  for (let n = 0; n < 150; n++) tasks.createTask(admin, "Big", { title: `t${n}` });
  assert.throws(() => tasks.createTask(admin, "Big", { title: "one more" }), /limit of 150/);
});

// ── entitlements ──
test("expired and cancelled subscriptions fall back to free; best tier wins", () => {
  fresh();
  ent.upsertSubscription({ guildId: "g1", provider: "stripe", externalId: "s1", tier: "team", status: "canceled" });
  ent.upsertSubscription({ guildId: "g1", provider: "discord", externalId: "e1", tier: "pro", status: "active", currentPeriodEnd: Date.now() - 1 });
  assert.equal(ent.tierOf("g1"), "free");
  ent.upsertSubscription({ guildId: "g1", provider: "discord", externalId: "e1", tier: "pro", status: "active", currentPeriodEnd: Date.now() + 1e6 });
  ent.upsertSubscription({ guildId: "g1", provider: "stripe", externalId: "s1", tier: "team", status: "active" });
  assert.equal(ent.tierOf("g1"), "team");
});

test("quotas count and stop", () => {
  fresh();
  ent.consumeQuota("user:1", "mcp", "d", 2, "Calls");
  ent.consumeQuota("user:1", "mcp", "d", 2, "Calls");
  assert.throws(() => ent.consumeQuota("user:1", "mcp", "d", 2, "Calls"), /limit reached/);
});

// ── tokens ──
test("API tokens are hashed, verifiable and revocable", () => {
  fresh();
  const { token, record } = tokens.createToken("100000", "Claude", 30);
  assert.ok(token.startsWith("tl_pat_"));
  assert.equal(tokens.verifyToken(token), "100000");
  assert.equal(tokens.verifyToken(token + "x"), null);
  assert.ok(tokens.revokeToken("100000", record.id));
  assert.equal(tokens.verifyToken(token), null);
});

// ── privacy ──
test("deleting a user removes personal data and de-identifies shared records", () => {
  fresh();
  projects.createProject(admin, { name: "P" });
  tasks.createTask(member, "P", { title: "Mine", assigneeId: member.userId });
  tasks.addComment(member, 1, "hello");
  reminders.createReminder(member.userId, { text: "ping", remindAt: Date.now() + 60_000 });
  tokens.createToken(member.userId, "t", null);
  privacy.deleteUserData(member.userId);
  const exported = privacy.exportUserData(member.userId);
  assert.equal(exported.user, null);
  assert.equal(exported.comments.length, 0);
  assert.equal(exported.reminders.length, 0);
  assert.equal(exported.api_tokens.length, 0);
  const { task } = tasks.getTask(admin, 1);
  assert.equal(task.assignee_id, null);
  assert.equal(task.created_by, "0");
});

test("guild data is purged 30 days after the bot leaves", async () => {
  fresh();
  projects.createProject(admin, { name: "P" });
  guilds.markGuildLeft("g1");
  assert.equal(guilds.purgeLeftGuilds(), 0);
  const { getDb } = await import("../src/db/index.js");
  getDb().prepare("UPDATE guilds SET left_at = ?").run(Date.now() - 31 * 86_400_000);
  assert.equal(guilds.purgeLeftGuilds(), 1);
  assert.equal((getDb().prepare("SELECT COUNT(*) AS n FROM projects").get() as { n: number }).n, 0);
});

// ── standups ──
test("standups open once at their time and close for summary", () => {
  fresh();
  guilds.updateGuild("g1", { timezone: "Europe/London" });
  const s = standups.createStandup(admin, { channelId: "c1", time: "09:30", days: "weekdays", participantIds: ["200000"] });
  assert.equal(standups.daysLabel(s.days), "weekdays");
  const fri0935 = Date.parse("2026-12-11T09:35:00Z");
  assert.equal(standups.openDueRuns(Date.parse("2026-12-11T09:00:00Z")).length, 0); // too early
  const opened = standups.openDueRuns(fri0935);
  assert.equal(opened.length, 1);
  assert.equal(standups.openDueRuns(fri0935 + 60_000).length, 0); // only once per day
  assert.equal(standups.openDueRuns(Date.parse("2026-12-12T09:35:00Z")).length, 0); // Saturday
  assert.throws(() => standups.recordAnswer(opened[0].run.id, "200000", ["late"]), /closed/); // that run's window has passed
  const { run } = standups.openRunNow(admin, s.id);
  standups.recordAnswer(run.id, "200000", ["shipped", "testing", ""]);
  standups.closeRun(run.id);
  const due = standups.runsToSummarize().filter((x) => x.run.id === run.id);
  assert.equal(due.length, 1);
  assert.deepEqual(due[0].answers[0].answers, ["shipped", "testing", ""]);
  assert.throws(() => standups.createStandup(admin, { channelId: "c2", time: "10:00", days: "daily", participantIds: ["1"] }), /plan allows 1/);
  assert.throws(() => standups.parseDays("funday"), /Unknown day/);
});

// ── summary ──
test("summary text and CSV export (CSV neutralises formulas)", () => {
  fresh();
  projects.createProject(admin, { name: "S" });
  tasks.createTask(admin, "S", { title: "=HYPERLINK(\"x\")", assigneeId: "200000" });
  tasks.completeTask(admin, 1);
  const s = summary.buildSummary(projects.getProject(admin, "S"));
  assert.equal(s.completed.length, 1);
  assert.match(summary.summaryAsText(s), /Completed in period \(1\)/);
  const csv = summary.projectCsv(s.project.id);
  assert.match(csv, /"'=HYPERLINK/);
});

test("alert dedupe claims a key once", () => {
  fresh();
  assert.ok(reminders.claimAlert("k"));
  assert.ok(!reminders.claimAlert("k"));
});

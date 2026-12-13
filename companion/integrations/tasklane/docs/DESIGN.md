# Tasklane — design doc

> Working name: **Tasklane**. Check that the name is free (Discord app directory, domains, trademarks) before launch; it lives in one place (`BOT_NAME` in `.env` plus the docs), so renaming is cheap.

Tasklane is a general-purpose project management bot for Discord. It is a separate product from the Rune bot and holds nothing specific to any one community: any team, guild, studio, class or club can invite it and run projects inside their server.

## 1. Goals and non-goals

**Goals**

- Run real project work inside Discord: projects, tasks, assignees, due dates, statuses, priorities, labels, comments, reminders, standups and summaries.
- Reach people where they are: the bot DMs each person about *their* tasks (assigned, due soon, overdue, comments, daily digest), with per-person settings and quiet hours.
- One hosted public bot. Teams invite it; nobody has to self-host. A web dashboard with **Log in with Discord** shows each person only the servers they are in, and only the projects they may see.
- Optional AI: a server can connect Claude to summarise projects, draft standups and turn plain sentences into tasks. Separately, an **MCP connector** lets Claude (or any MCP-capable AI client) manage a person's projects, acting as that person with their permissions.
- Free tier that is genuinely useful; paid tiers for heavier teams, wired to a payment provider.

**Non-goals / hard limits**

- **No self-bot, no reading personal DMs.** A Discord bot only sees the servers it was added to and messages sent straight to it. It cannot and will not read a user's DMs with other people. "Monitoring" means watching *Tasklane's own data* (tasks, due dates, standups) and DMing you about it.
- Not a chat logger. Tasklane does not store general channel messages. It stores what users explicitly give it through commands, buttons, modals, DMs to the bot, the dashboard and MCP.
- No time-tracking/invoicing/Gantt in v1 (see roadmap).

## 2. Features

### Projects
- Create, list, view, edit, archive projects per server. Optional description, **updates channel** (where task events are posted), **access role** (only members with that role, plus admins, see the project), and a project lead.
- Project view: counts by status, overdue count, progress %, next due tasks.

### Tasks
- Fields: title, description, status (`todo`, `in_progress`, `review`, `blocked`, `done`), priority (`low`/`normal`/`high`/`urgent`), assignee, due date (natural language: `tomorrow 5pm`, `in 3 days`, `fri`, `2026-12-20 14:00`, in the person's own time zone), labels, recurrence (premium: daily/weekly/monthly; completing one creates the next).
- Short per-server task numbers (`#12`) so people can type them.
- Commands to add, list/filter, view, update, assign, complete, comment, delete; "my tasks" across all servers (works in DMs too).
- Buttons on task cards: **Start**, **Done**, **Assign to me**. Autocomplete for projects and tasks.
- Every change is written to an activity log (who, what, when) and optionally posted to the project's updates channel.

### DM alerts ("the bot monitors and DMs you")
Per person, each switchable on/off:
- Assigned to you / unassigned.
- Due soon (lead time configurable, default 24 h) and overdue (once, then a daily nudge while still open).
- Comments and status changes on tasks you own or created.
- Daily digest at your chosen local time (free: weekly digest; premium: daily).
- Personal reminders: `/remind` (optionally linked to a task), with snooze buttons.
- Quiet hours (alerts wait until quiet hours end) and your time zone.
- DM commands: message the bot `tasks`, `done 12`, `snooze 12 1d`, `help`.
- If a person has DMs closed, the bot records the failure, stops retrying that alert, and shows a hint in their next `/alerts` view.

### Standups
- `/standup setup`: project, channel, time, weekdays, questions (defaults: yesterday / today / blockers).
- At the scheduled time the bot DMs each participant a button that opens a short form. Answers are collected for a window, then a summary is posted to the channel (with AI, a short written digest on top).
- Free: 1 standup per server. Premium: unlimited.

### Summaries and reports
- `/summary project [days]`: completed, created, overdue, blocked, who is carrying what. With AI connected: a written status update.
- Weekly server digest to a chosen channel (premium).
- CSV export of a project (premium) from the dashboard.

### AI (optional, off by default)
Modes per server, chosen by a server admin:
- **Off** (default).
- **Bring your own key**: the server pastes its own Anthropic API key in a private form. Stored encrypted (AES-256-GCM); never shown again; removable any time. Usage billed to them by Anthropic.
- **Hosted** (premium): uses the operator's Anthropic key, with a monthly request quota per tier.

AI features: `/ai ask` (questions about the server's projects, answered from Tasklane data only), `/ai plan` (turn a paragraph into a set of draft tasks the person confirms with a button before anything is created), AI summaries in `/summary` and standups. Only the project data needed for the request is sent to the model, and the server is told so when enabling AI.

"Other AI" is served two ways: the MCP connector below works with any MCP client (Claude apps, Claude Code, and other assistants that support MCP), and the in-bot AI layer sits behind one small interface (`src/ai/`) so another provider can be added later.

### MCP connector (for Claude and other AI)
- Hosted Streamable-HTTP MCP endpoint at `https://<your-domain>/mcp`.
- Each person creates a **personal access token** on the dashboard (shown once, stored hashed, revocable, optional expiry). The AI then acts *as that person*: it sees only servers that person is in and projects they may see, and can do only what they could do in Discord.
- Tools: `list_servers`, `list_projects`, `get_project` (includes the period summary), `create_project`, `list_tasks`, `my_tasks`, `get_task`, `create_task`, `update_task`, `complete_task`, `add_comment`.
- Works today with clients that can send an `Authorization` header (Claude Code, many others). Claude's web/desktop custom connectors use OAuth; adding OAuth 2.1 to `/mcp` is the next step for those (see roadmap).
- Rate-limited per tier.
- Shipped as a **Claude plugin** (`plugin/`) containing the MCP connection and a **skill** that teaches Claude good project-management habits with Tasklane. The plugin and skill are free to share; the paid part is the hosted service.

### Admin and privacy
- `/settings`: server time zone, PM role (who may manage projects besides people with *Manage Server*), default updates channel.
- `/privacy`: export my data (sent as a JSON file by DM), delete my data, see what is stored.
- When the bot is removed from a server, that server's data is scheduled for deletion after 30 days (re-adding cancels it).

## 3. Permissions

| Action | Who |
|---|---|
| Server settings, AI setup, billing | Members with *Manage Server* |
| Create / edit / archive projects, standups | *Manage Server* or the server's PM role, or the project lead |
| See a project | Everyone, unless the project has an access role: then that role, the lead, PM role and admins |
| Create tasks, comment | Anyone who can see the project |
| Edit / complete / delete a task | Assignee, creator, project lead, PM role, admins (delete: creator, lead, PM, admins) |

The same checks run for slash commands, buttons, the dashboard and MCP; they live in one module (`src/services/access.ts`).

## 4. Tiers

Billing is **per Discord server** (the team pays, everyone in the server benefits). Prices are placeholders to tune.

| | **Free** | **Pro** (~$5/mo) | **Team** (~$12/mo) |
|---|---|---|---|
| Active projects | 3 | Unlimited | Unlimited |
| Open tasks per server | 150 | 5,000 | 25,000 |
| DM alerts, reminders | ✓ | ✓ | ✓ |
| Personal digest | Weekly | Daily | Daily |
| Standups | 1 | 10 | Unlimited |
| Recurring tasks | – | ✓ | ✓ |
| Server weekly digest channel | – | ✓ | ✓ |
| CSV export | – | ✓ | ✓ |
| AI with own key (BYOK) | ✓ | ✓ | ✓ |
| Hosted AI requests / month | – | 200 | 1,000 |
| MCP calls / day (per person) | 100 | 2,000 | 10,000 |
| Activity history kept | 30 days | 1 year | 2 years |

Limits live in `src/billing/plans.ts`; changing a number there changes the product.

**Payment providers** (both wired, pick one or both):
1. **Stripe** Checkout + Customer Portal + webhooks. Works on the web dashboard. Most flexible; you handle sales tax/VAT setup in Stripe (Stripe Tax) or use a merchant of record.
2. **Discord Premium Apps** (App Subscriptions, SKUs, entitlements). People buy inside Discord; Discord handles payments and tax and takes a cut. The bot listens for entitlement events and maps SKUs to tiers. Requires a verified app and a monetization-eligible team in the Developer Portal.

Both write to one `subscriptions` table; the effective tier of a server is the best active one.

## 5. Architecture

```
               Discord gateway                       Browser                 Claude / AI client
                     │                                  │                           │
             ┌───────▼────────┐                ┌────────▼───────┐          ┌────────▼───────┐
             │  Bot (discord.js)│               │ Web (Express)  │          │  /mcp endpoint │
             │ slash cmds, btns │               │ OAuth2 login,  │          │ Streamable HTTP│
             │ modals, DMs,     │               │ dashboard,     │          │ PAT auth       │
             │ entitlements     │               │ Stripe webhook │          │                │
             └───────┬─────────┘               └────────┬───────┘          └────────┬───────┘
                     └──────────────┬───────────────────┴───────────────────────────┘
                             ┌──────▼──────┐        ┌─────────────┐
                             │  Services    │◄──────│ Scheduler    │ reminders, due/overdue,
                             │ access, tasks│       │ (1-min tick) │ digests, standups, purge
                             │ projects, ...│       └─────────────┘
                             └──────┬──────┘
                       ┌────────────┼──────────────┐
                 ┌─────▼────┐  ┌────▼─────┐  ┌─────▼──────┐
                 │ SQLite   │  │ Claude   │  │ Stripe     │
                 │ (WAL)    │  │ API      │  │ API        │
                 └──────────┘  └──────────┘  └────────────┘
```

- **One Node.js process** (TypeScript) runs the bot, web server, MCP endpoint and scheduler. Simple to host and enough for thousands of servers.
- **Services layer** holds all business rules and access checks; the bot, dashboard and MCP are thin adapters over it. This is what keeps permissions identical everywhere.
- **Storage**: SQLite (built into Node 22) in WAL mode. Back it up continuously (e.g. Litestream to object storage). When the bot needs more than one process, move to Postgres: the SQL is plain and isolated in the services; sharding the bot (discord.js `ShardingManager`) becomes necessary at about 2,500 servers.
- **Membership checks** for the dashboard and MCP use the bot's own view of the server (`guild.members.fetch(userId)`, cached for a few minutes), so a person removed from a server loses access right away.
- **Scheduler**: one tick per minute, idempotent jobs keyed in the database (`alerts_sent`), so a restart never double-sends.

## 6. Data model (SQLite)

| Table | Key columns |
|---|---|
| `guilds` | `id` (Discord guild id), `name`, `timezone`, `pm_role_id`, `default_updates_channel_id`, `ai_mode` (`off`/`byok`/`hosted`), `ai_key_enc`, `left_at` (for deletion), `created_at` |
| `users` | `id` (Discord user id), `username`, `timezone`, alert toggles, `due_soon_hours`, `digest_hour`, `digest_frequency`, `quiet_start`, `quiet_end`, `dm_failed_at` |
| `projects` | `id`, `guild_id`, `name`, `description`, `updates_channel_id`, `access_role_id`, `lead_id`, `archived`, `created_by`, timestamps |
| `tasks` | `id`, `guild_id`, `project_id`, `number` (per guild), `title`, `description`, `status`, `priority`, `assignee_id`, `due_at` (UTC ms), `labels` (JSON), `recurrence`, `created_by`, `completed_at`, timestamps |
| `task_seq` | `guild_id`, `next_number` |
| `comments` | `id`, `task_id`, `author_id`, `body`, `created_at` |
| `activity` | `id`, `guild_id`, `project_id`, `task_id`, `actor_id`, `action`, `detail` (JSON), `created_at` |
| `reminders` | `id`, `user_id`, `guild_id`, `task_id`, `text`, `remind_at`, `sent_at` |
| `alerts_sent` | `key` (e.g. `due_soon:<task>:<due_at>`), `sent_at` — dedupe |
| `standups` | `id`, `guild_id`, `project_id`, `channel_id`, `time` (HH:MM), `days` (bitmask), `questions` (JSON), `participants` (JSON, or role), `active` |
| `standup_runs` / `standup_answers` | run per day; answers per user |
| `subscriptions` | `guild_id`, `provider` (`stripe`/`discord`), `external_id`, `tier`, `status`, `current_period_end` |
| `usage` | `guild_id` or `user_id`, `metric` (`ai_requests`, `mcp_calls`), `period`, `count` |
| `api_tokens` | `id`, `user_id`, `name`, `token_hash` (SHA-256), `last_used_at`, `expires_at`, `revoked_at` |
| `web_sessions` | `id_hash`, `user_id`, `access_token_enc`, `expires_at` |

## 7. Hosting plan

Nothing is deployed. When Amelia is ready:

1. **Discord Developer Portal**: create the application and bot; copy the bot token, application id and OAuth2 client secret; add the redirect `https://<domain>/auth/callback`; turn on the **Server Members** intent only if the role-based standup participants are wanted (otherwise none of the privileged intents are needed: DMs to the bot already include message content).
2. **A host**: any small always-on VM or container platform with a persistent disk (e.g. a ~$5–10/month VPS, Fly.io, Railway, Render with a disk). The bot holds a gateway connection, so serverless/functions platforms don't fit.
3. **A domain + HTTPS** in front of the web port (Caddy or the platform's TLS).
4. **Backups**: Litestream (or nightly copies) of the SQLite file to object storage.
5. **Secrets** in the host's secret store, never in git: see `.env.example`.
6. `npm ci && npm run build && npm run register-commands && npm start`. A `Dockerfile` is included.
7. Monitoring: the `/healthz` endpoint for an uptime checker; logs to the platform.

Cost at launch: hosting ~$5–20/month, domain ~$12/year, Stripe fees per payment, Claude API usage for hosted AI (priced into the tiers; the hosted quotas bound the worst case).

## 8. Security and privacy duties of running a public bot

Running one hosted bot means Amelia is the operator and holds other people's data. Duties:

- **Least privilege.** Bot invite asks only for: View Channels, Send Messages, Embed Links, Attach Files, Read Message History (for replying in threads), Use Application Commands. OAuth2 login asks only `identify` and `guilds`. No `email`, no `guilds.join`.
- **Secrets.** Bot token, OAuth secret, Stripe keys, Anthropic key, session secret and encryption key only in environment variables. Rotate on any suspicion. Never log them.
- **Data minimisation.** Store only what users give the bot. No message logging. Discord user ids and usernames, task data, settings.
- **Encryption.** HTTPS everywhere. Server AI keys and OAuth access tokens encrypted at rest (AES-256-GCM with `ENCRYPTION_KEY`). API tokens and session ids stored only as SHA-256 hashes.
- **Web security.** Signed, `HttpOnly`, `Secure`, `SameSite=Lax` session cookies; OAuth `state` check; CSRF tokens on every form; strict Content-Security-Policy; no user HTML rendered (all output escaped).
- **Authorization everywhere.** Every dashboard and MCP request re-checks live server membership and the project's access rules.
- **Abuse limits.** Per-user and per-server rate limits on commands, MCP and AI; tier quotas; caps on text lengths.
- **Webhooks.** Stripe events verified with the signing secret; Discord entitlements come over the authenticated gateway.
- **AI data flow.** Disclose that, when AI is on, the relevant project data is sent to Anthropic for processing. BYOK keys belong to the server and can be deleted at any time.
- **User rights.** Export and delete commands; automatic deletion 30 days after removal from a server; retention limits on activity history per tier.
- **Legal pages.** A **Privacy Policy** and **Terms of Service** are required by Discord for verified bots and by Stripe. Templates to fill in are in `docs/legal/` — have them reviewed for her jurisdiction (GDPR if any EU users; COPPA/age: Discord users are 13+, so don't target children).
- **Discord rules.** Follow the Discord Developer Terms and Policy; verification is required at 75+ servers (identity check of the developer); premium features must follow Discord's monetization policy if Premium Apps is used.
- **Incident response.** If a token leaks: reset it in the portal, redeploy, check the logs. If data leaks: notify affected server owners (and regulators where required).
- **Payments.** Stripe holds the card data; Tasklane only stores customer/subscription ids. Sales tax/VAT: turn on Stripe Tax or use Discord Premium Apps (Discord collects tax).

## 9. Roadmap after v1

OAuth 2.1 on the MCP endpoint (so it can be added as a connector in Claude's web and desktop apps), Kanban board view on the dashboard, task dependencies, time tracking, GitHub/GitLab issue sync, Google Calendar due-date sync, templates, multi-server organisations, Postgres + sharding, localisation.

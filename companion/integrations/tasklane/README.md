# Tasklane

A general-purpose project-management bot for Discord: projects, tasks, assignees, due dates, reminders, standups and summaries, with DM alerts, a "Log in with Discord" web dashboard, premium tiers, optional Claude AI, and an MCP connector so Claude or other AI assistants can manage projects.

It's meant to run as **one hosted public bot** that teams invite to their servers. People only ever see servers they're in and projects they're allowed to see.

- **Design doc:** [docs/DESIGN.md](docs/DESIGN.md) — features, permissions, tiers, architecture, data model, hosting, security and privacy duties.
- **What to set up before launch:** [docs/SETUP-CHECKLIST.md](docs/SETUP-CHECKLIST.md)
- **Claude plugin + skill:** [plugin/](plugin/)

## Commands

| Area | Commands |
|---|---|
| Projects | `/project create · list · view · edit · archive · unarchive` |
| Tasks | `/task add · list · mine · view · edit · assign · done · comment · delete` (buttons: Start, Done, Assign to me, Comment) |
| Reminders | `/remind me · list · cancel` |
| DM alerts | `/alerts view · set · test · mytasks` — assigned, due soon, overdue, comments, status, daily/weekly digest, quiet hours, time zone |
| Standups | `/standup setup · list · run · remove` (answers collected by DM, summary posted to a channel) |
| Reports | `/summary project days ai` |
| AI | `/ai setup · status · ask · plan` (server's own Anthropic key, or hosted on paid plans) |
| Server | `/settings view · timezone · pm-role · updates-channel · digest-channel`, `/premium`, `/dashboard` |
| Privacy | `/privacy info · export · delete` |
| DMs to the bot | `tasks`, `done 12`, `start 12`, `snooze 12 2h`, `help` |

The bot only sees servers it's added to and messages sent straight to it. It never reads anyone's other DMs.

## Run it locally

Requires Node.js 22.13+.

```bash
npm install
cp .env.example .env      # fill in the Discord values and the two generated secrets
npm run register-commands # with DISCORD_DEV_GUILD_ID set, commands appear instantly in your test server
npm run dev               # bot + web dashboard on http://localhost:3000
npm test                  # unit tests for the core logic
```

Without a Discord token it starts the web server only, which is enough to try the pages and MCP endpoint.

## Layout

```
src/
  index.ts            starts DB, bot, web server, scheduler
  config.ts           .env loading; features switch on only when their keys are set
  db/                 SQLite (built into Node) schema + migrations
  services/           all business rules and permission checks (shared by bot, web, MCP)
  bot/                discord.js client, slash commands, buttons/modals, DM commands, notifications
  scheduler.ts        reminders, due-soon/overdue DMs, digests, standups, data retention (1-minute tick)
  web/                Express: Discord login, dashboard, tokens page, billing pages
  mcp/server.ts       hosted MCP endpoint (/mcp), personal-access-token auth
  ai/claude.ts        optional Claude features (summaries, Q&A, task drafting)
  billing/            plan limits (plans.ts) and Stripe checkout/portal/webhooks
plugin/               Claude plugin: MCP config + project-management skill
docs/                 design doc, setup checklist, legal templates
test/                 node:test unit tests
```

## Status

Built and tested here: TypeScript compiles; 19 unit tests cover dates and time zones, permissions, task lifecycle, recurring tasks, plan limits, subscriptions, tokens, data export/deletion, retention, standups and CSV export; a smoke test started the web server and exercised the pages, security headers, Stripe webhook rejection and the MCP endpoint (auth, tool list, membership refusal).

Not yet tested: anything that needs a real Discord bot token, Stripe account or Anthropic key — slash commands in a live server, DM delivery, OAuth login, payments and AI calls. The checklist's launch check covers those.

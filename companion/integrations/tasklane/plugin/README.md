# Tasklane plugin for Claude

Lets Claude manage your Tasklane projects (the Discord project-management bot) and teaches it good project-management habits.

Contents:
- `.mcp.json` — connects Claude to the hosted Tasklane MCP server.
- `skills/tasklane-pm/` — a skill: how to plan, triage, write tasks and status updates with Tasklane.

The plugin and skill are free to share. The hosted Tasklane service is what the premium plans pay for.

## Install (Claude Code)

1. Sign in to the Tasklane dashboard with Discord, open **AI connector**, and create a token.
2. Make the token available to Claude Code as an environment variable:
   `export TASKLANE_TOKEN=tl_pat_...` (add it to your shell profile).
3. Add the marketplace and install:
   ```
   /plugin marketplace add <owner>/<repo>
   /plugin install tasklane@tasklane
   ```
   Or connect without the plugin:
   `claude mcp add --transport http tasklane https://YOUR-DOMAIN.example/mcp --header "Authorization: Bearer $TASKLANE_TOKEN"`

Before publishing, replace `https://YOUR-DOMAIN.example` in `.mcp.json` with the real dashboard URL.

## Other AI assistants

Any MCP client that can send an `Authorization` header to a Streamable-HTTP server can use the same URL and token.
Claude's web and desktop apps add custom connectors through OAuth rather than a pasted token; supporting them needs an OAuth layer on the `/mcp` endpoint (on the roadmap in `docs/DESIGN.md`).

# What Amelia needs to set up

Nothing below has been created. No accounts, keys, hosting or payments exist yet. Do these in order; each step says which `.env` value it fills.

## 1. Before anything else
- [ ] **Pick the final name.** Check it's free on the Discord App Directory, as a domain, and isn't a trademark. If it isn't "Tasklane", change `BOT_NAME` and the names in `plugin/`.
- [ ] **Buy a domain** (about $12 a year). Everything below uses it as `https://YOUR-DOMAIN`.

## 2. Discord application (free)
At https://discord.com/developers/applications:
- [ ] New Application → copy **Application ID** → `DISCORD_CLIENT_ID`.
- [ ] Bot tab → Reset Token → copy → `DISCORD_TOKEN`. Keep it secret.
- [ ] Bot tab → leave **Message Content** and **Presence** intents off. Turn on **Server Members** only if you want "everyone with role X" standups; then set `DISCORD_MEMBERS_INTENT=true`.
- [ ] OAuth2 tab → copy **Client Secret** → `DISCORD_CLIENT_SECRET`; add redirect `https://YOUR-DOMAIN/auth/callback`.
- [ ] General tab → set Privacy Policy URL `https://YOUR-DOMAIN/privacy` and Terms URL `https://YOUR-DOMAIN/terms`.
- [ ] For testing, make a private test server, put its id in `DISCORD_DEV_GUILD_ID` so commands appear instantly.

## 3. Secrets you generate yourself
Run this twice and paste the two results:
`node -e "console.log(require('crypto').randomBytes(32).toString('base64'))"`
- [ ] → `SESSION_SECRET`
- [ ] → `ENCRYPTION_KEY` (back this one up: losing it makes saved AI keys and logins unreadable)

## 4. Hosting
- [ ] An always-on host with a persistent disk (small VPS, Fly.io, Railway, Render with a disk…). Serverless/functions won't work: the bot keeps a live connection to Discord.
- [ ] Deploy with the `Dockerfile` (mount a volume at `/data`), or `npm ci && npm run build && npm start`.
- [ ] HTTPS in front of port 3000 (Caddy, or the platform's TLS). Set `PUBLIC_URL=https://YOUR-DOMAIN` and `NODE_ENV=production`.
- [ ] Put all `.env` values in the host's secret settings, not in git.
- [ ] Run `npm run register-commands` once (and after changing commands). Clear `DISCORD_DEV_GUILD_ID` to register globally for launch.
- [ ] Backups of `/data/tasklane.db` (Litestream to object storage, or nightly copies).
- [ ] Point an uptime monitor at `https://YOUR-DOMAIN/healthz`.

## 5. Payments (optional at first — the bot runs free without them)
Choose one or both.

**Stripe (web checkout)**
- [ ] Create a Stripe account; finish business verification.
- [ ] Create two recurring Products/Prices (Pro, Team) → copy the price ids → `STRIPE_PRICE_PRO`, `STRIPE_PRICE_TEAM`.
- [ ] Developers → API keys → secret key → `STRIPE_SECRET_KEY` (start with a test-mode key).
- [ ] Developers → Webhooks → endpoint `https://YOUR-DOMAIN/webhooks/stripe` with events `checkout.session.completed`, `customer.subscription.created`, `customer.subscription.updated`, `customer.subscription.deleted` → signing secret → `STRIPE_WEBHOOK_SECRET`.
- [ ] Turn on the Customer Portal (Settings → Billing → Customer portal).
- [ ] Sales tax/VAT: turn on Stripe Tax or get advice.

**Discord Premium Apps (people pay inside Discord; Discord handles tax)**
- [ ] Needs a verified app and a Developer Team that is eligible for monetization.
- [ ] Monetization → create two **guild subscription** SKUs → ids → `DISCORD_SKU_PRO`, `DISCORD_SKU_TEAM`.

## 6. Hosted AI (optional — servers can always use their own key)
- [ ] Anthropic Console account → API key → `ANTHROPIC_API_KEY`. Set a monthly spend limit in the Console. The plan quotas (200 / 1,000 requests a month) cap the worst case per server.
- [ ] `AI_MODEL` defaults to `claude-opus-5-5`.

## 7. Legal and trust
- [ ] Fill in and get a review of `docs/legal/PRIVACY.md` and `docs/legal/TERMS.md` (served at `/privacy` and `/terms`).
- [ ] A support contact (a Discord support server or email) → `SUPPORT_URL`.
- [ ] Once the bot reaches 75 servers, Discord requires **verification** (identity check) before it can grow further.

## 8. Plugin / skill
- [ ] Replace `https://YOUR-DOMAIN.example` in `plugin/.mcp.json`.
- [ ] Push the repo (or just the plugin) to GitHub so others can `/plugin marketplace add` it.

## 9. Launch check
- [ ] In the test server: `/project create`, `/task add` with an assignee and `due:"in 2 min"` → the assignee gets a DM; `/alerts test`; `/standup setup` then `/standup run`; `/summary`.
- [ ] Log in at `https://YOUR-DOMAIN`, see only your servers, create an AI token, connect Claude Code, ask it "what's on my plate?".
- [ ] With Stripe in test mode, upgrade the test server and check `/premium` shows the new plan.

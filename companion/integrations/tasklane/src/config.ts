import fs from "node:fs";

/** Minimal .env loader (no dependency). Existing environment variables win. */
function loadDotEnv(file = ".env") {
  if (!fs.existsSync(file)) return;
  for (const line of fs.readFileSync(file, "utf8").split(/\r?\n/)) {
    const m = line.match(/^\s*([A-Z0-9_]+)\s*=\s*(.*)\s*$/);
    if (!m || line.trimStart().startsWith("#")) continue;
    const [, key, raw] = m;
    if (process.env[key] !== undefined) continue;
    process.env[key] = raw.replace(/^["'](.*)["']$/, "$1");
  }
}
loadDotEnv();

const env = (k: string, d = "") => (process.env[k] ?? d).trim();
const isPlaceholder = (v: string) => !v || v === "CHANGE_ME" || v.startsWith("YOUR_") || v.includes("PLACEHOLDER");

export const config = {
  embeddedAi: false,
  botName: env("BOT_NAME", "Tasklane"),
  publicUrl: env("PUBLIC_URL", "http://localhost:3000").replace(/\/$/, ""),
  port: Number(env("PORT", "3000")),
  databasePath: env("DATABASE_PATH", "./data/tasklane.db"),
  production: env("NODE_ENV") === "production",

  discordToken: env("DISCORD_TOKEN"),
  discordClientId: env("DISCORD_CLIENT_ID"),
  discordClientSecret: env("DISCORD_CLIENT_SECRET"),
  discordDevGuildId: env("DISCORD_DEV_GUILD_ID"),
  membersIntent: env("DISCORD_MEMBERS_INTENT") === "true",

  sessionSecret: env("SESSION_SECRET"),
  encryptionKey: env("ENCRYPTION_KEY"),

  anthropicApiKey: env("ANTHROPIC_API_KEY"),
  aiModel: env("AI_MODEL", "claude-opus-5-5"),

  stripeSecretKey: env("STRIPE_SECRET_KEY"),
  stripeWebhookSecret: env("STRIPE_WEBHOOK_SECRET"),
  stripePricePro: env("STRIPE_PRICE_PRO"),
  stripePriceTeam: env("STRIPE_PRICE_TEAM"),

  discordSkuPro: env("DISCORD_SKU_PRO"),
  discordSkuTeam: env("DISCORD_SKU_TEAM"),

  supportUrl: env("SUPPORT_URL"),
};

export const features = {
  get discord() { return !isPlaceholder(config.discordToken) && !isPlaceholder(config.discordClientId); },
  get oauth() { return this.discord && !isPlaceholder(config.discordClientSecret); },
  get stripe() { return !isPlaceholder(config.stripeSecretKey) && !isPlaceholder(config.stripePricePro); },
  get hostedAi() { return config.embeddedAi || !isPlaceholder(config.anthropicApiKey); },
};

/** Fail fast on secrets that must be real before anything handles user data. */
export function assertSecrets() {
  const problems: string[] = [];
  if (isPlaceholder(config.sessionSecret) || config.sessionSecret.length < 32) problems.push("SESSION_SECRET (32+ random chars)");
  if (isPlaceholder(config.encryptionKey) || Buffer.from(config.encryptionKey, "base64").length !== 32)
    problems.push("ENCRYPTION_KEY (32 random bytes, base64)");
  if (problems.length) throw new Error(`Set these in .env before starting: ${problems.join(", ")}`);
}

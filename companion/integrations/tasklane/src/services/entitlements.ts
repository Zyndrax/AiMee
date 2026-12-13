import { getDb, now } from "../db/index.js";
import { PLANS, TIER_RANK, type PlanLimits, type Tier } from "../billing/plans.js";
import { UserError } from "./errors.js";

const ACTIVE = new Set(["active", "trialing", "past_due"]); // past_due keeps access during Stripe's retry window

export function tierOf(guildId: string): Tier {
  const rows = getDb().prepare("SELECT tier, status, current_period_end FROM subscriptions WHERE guild_id = ?").all(guildId) as
    { tier: Tier; status: string; current_period_end: number | null }[];
  let best: Tier = "free";
  for (const r of rows) {
    if (!ACTIVE.has(r.status)) continue;
    if (r.current_period_end && r.current_period_end < now()) continue;
    if (TIER_RANK[r.tier] > TIER_RANK[best]) best = r.tier;
  }
  return best;
}

export const limitsOf = (guildId: string): PlanLimits => PLANS[tierOf(guildId)];

export function upsertSubscription(s: {
  guildId: string; provider: "stripe" | "discord" | "manual"; externalId: string; customerId?: string | null;
  tier: "pro" | "team"; status: string; currentPeriodEnd?: number | null;
}) {
  getDb().prepare(
    `INSERT INTO subscriptions (guild_id, provider, external_id, customer_id, tier, status, current_period_end, updated_at)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?)
     ON CONFLICT(provider, external_id) DO UPDATE SET guild_id = excluded.guild_id, customer_id = COALESCE(excluded.customer_id, subscriptions.customer_id),
       tier = excluded.tier, status = excluded.status, current_period_end = excluded.current_period_end, updated_at = excluded.updated_at`,
  ).run(s.guildId, s.provider, s.externalId, s.customerId ?? null, s.tier, s.status, s.currentPeriodEnd ?? null, now());
}

export function setSubscriptionStatus(provider: string, externalId: string, status: string) {
  getDb().prepare("UPDATE subscriptions SET status = ?, updated_at = ? WHERE provider = ? AND external_id = ?").run(status, now(), provider, externalId);
}

export function stripeCustomerFor(guildId: string): string | null {
  const r = getDb().prepare("SELECT customer_id FROM subscriptions WHERE guild_id = ? AND provider = 'stripe' AND customer_id IS NOT NULL ORDER BY updated_at DESC LIMIT 1").get(guildId) as { customer_id: string } | undefined;
  return r?.customer_id ?? null;
}

/** Usage counters. scope is "guild:<id>" or "user:<id>". */
export function usageCount(scope: string, metric: string, period: string): number {
  const r = getDb().prepare("SELECT count FROM usage WHERE scope = ? AND metric = ? AND period = ?").get(scope, metric, period) as { count: number } | undefined;
  return r?.count ?? 0;
}

export function bumpUsage(scope: string, metric: string, period: string, by = 1) {
  getDb().prepare(
    `INSERT INTO usage (scope, metric, period, count) VALUES (?, ?, ?, ?)
     ON CONFLICT(scope, metric, period) DO UPDATE SET count = count + excluded.count`,
  ).run(scope, metric, period, by);
}

export const monthKey = (ms = now()) => new Date(ms).toISOString().slice(0, 7);
export const dayKey = (ms = now()) => new Date(ms).toISOString().slice(0, 10);

/** Consume one unit of a quota or throw a friendly limit error. */
export function consumeQuota(scope: string, metric: string, period: string, limit: number, what: string) {
  if (usageCount(scope, metric, period) >= limit) {
    throw new UserError(limit === 0
      ? `${what} isn't included in this server's plan. Use /premium to see the options.`
      : `${what} limit reached for this period (${limit}). Use /premium to see higher limits.`, "limit");
  }
  bumpUsage(scope, metric, period);
}

export function requireFeature(guildId: string, feature: keyof PlanLimits, what: string) {
  if (!limitsOf(guildId)[feature]) throw new UserError(`${what} is a premium feature. Use /premium to upgrade this server.`, "limit");
}

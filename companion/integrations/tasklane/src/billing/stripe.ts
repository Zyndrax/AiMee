import Stripe from "stripe";
import { config, features } from "../config.js";
import { setSubscriptionStatus, stripeCustomerFor, upsertSubscription } from "../services/entitlements.js";
import { UserError } from "../services/errors.js";

/**
 * Stripe Checkout (subscribe), Customer Portal (manage/cancel) and webhooks (source of truth).
 * Nothing here runs until STRIPE_SECRET_KEY and the price ids are set.
 */
let stripe: Stripe | null = null;
function client(): Stripe {
  if (!features.stripe) throw new UserError("Web payments aren't set up on this bot yet.");
  stripe ??= new Stripe(config.stripeSecretKey);
  return stripe;
}

const tierForPrice = (priceId?: string | null): "pro" | "team" | null =>
  priceId === config.stripePriceTeam ? "team" : priceId === config.stripePricePro ? "pro" : null;

export async function createCheckout(guildId: string, tier: "pro" | "team", userId: string): Promise<string> {
  const price = tier === "team" ? config.stripePriceTeam : config.stripePricePro;
  const customer = stripeCustomerFor(guildId) ?? undefined;
  const session = await client().checkout.sessions.create({
    mode: "subscription",
    line_items: [{ price, quantity: 1 }],
    success_url: `${config.publicUrl}/billing/${guildId}?status=success`,
    cancel_url: `${config.publicUrl}/billing/${guildId}?status=cancelled`,
    client_reference_id: guildId,
    customer,
    allow_promotion_codes: true,
    metadata: { guild_id: guildId, tier, discord_user_id: userId },
    subscription_data: { metadata: { guild_id: guildId, tier } },
  });
  if (!session.url) throw new Error("Stripe returned no checkout URL");
  return session.url;
}

export async function createPortal(guildId: string): Promise<string> {
  const customer = stripeCustomerFor(guildId);
  if (!customer) throw new UserError("This server has no web subscription to manage.");
  const s = await client().billingPortal.sessions.create({ customer, return_url: `${config.publicUrl}/billing/${guildId}` });
  return s.url;
}

function syncSubscription(sub: Stripe.Subscription) {
  const guildId = sub.metadata?.guild_id;
  const item = sub.items.data[0];
  const tier = tierForPrice(item?.price?.id) ?? (sub.metadata?.tier as "pro" | "team" | undefined) ?? null;
  if (!guildId || !tier) { console.warn(`[stripe] subscription ${sub.id} has no guild/tier metadata; ignored`); return; }
  upsertSubscription({
    guildId, provider: "stripe", externalId: sub.id, tier, status: sub.status,
    customerId: typeof sub.customer === "string" ? sub.customer : sub.customer.id,
    currentPeriodEnd: item?.current_period_end ? item.current_period_end * 1000 + 86_400_000 /* 1-day grace */ : null,
  });
}

/** Verify and apply a webhook. rawBody must be the exact bytes Stripe sent. */
export async function handleStripeWebhook(rawBody: Buffer, signature: string | undefined): Promise<void> {
  if (!config.stripeWebhookSecret) throw new Error("STRIPE_WEBHOOK_SECRET not set");
  const event = client().webhooks.constructEvent(rawBody, signature ?? "", config.stripeWebhookSecret);
  switch (event.type) {
    case "checkout.session.completed": {
      const s = event.data.object;
      if (s.mode === "subscription" && s.subscription) {
        const id = typeof s.subscription === "string" ? s.subscription : s.subscription.id;
        syncSubscription(await client().subscriptions.retrieve(id));
      }
      break;
    }
    case "customer.subscription.created":
    case "customer.subscription.updated":
      syncSubscription(event.data.object);
      break;
    case "customer.subscription.deleted":
      setSubscriptionStatus("stripe", event.data.object.id, "canceled");
      break;
    default:
      break;
  }
}

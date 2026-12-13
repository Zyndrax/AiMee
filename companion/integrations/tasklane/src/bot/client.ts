import { Client, Events, GatewayIntentBits, Partials, type Entitlement } from "discord.js";
import { config } from "../config.js";
import { handleInteraction } from "./interactions.js";
import { handleDm } from "./dm.js";
import { registerNotifications } from "./notify.js";
import { ensureGuild, markGuildLeft } from "../services/guilds.js";
import { forgetActor } from "./actor.js";
import { setSubscriptionStatus, upsertSubscription } from "../services/entitlements.js";

/**
 * Intents: Guilds (servers, channels, roles) and DirectMessages (messages sent straight to the bot).
 * No Message Content intent is needed: DMs to the bot include their content.
 * Server Members is optional (only for role-based standup participants).
 */
export function createClient(): Client {
  const intents = [GatewayIntentBits.Guilds, GatewayIntentBits.DirectMessages];
  if (config.membersIntent) intents.push(GatewayIntentBits.GuildMembers);
  const client = new Client({ intents, partials: [Partials.Channel] });

  client.once(Events.ClientReady, (c) => {
    console.log(`[bot] logged in as ${c.user.tag} in ${c.guilds.cache.size} servers`);
    for (const g of c.guilds.cache.values()) ensureGuild(g.id, g.name);
  });
  client.on(Events.GuildCreate, (g) => { ensureGuild(g.id, g.name); console.log(`[bot] joined ${g.id}`); });
  client.on(Events.GuildDelete, (g) => { if (!g.available) return; markGuildLeft(g.id); console.log(`[bot] removed from ${g.id}; data deleted in 30 days`); });
  client.on(Events.GuildMemberRemove, (m) => forgetActor(m.guild.id, m.id));
  client.on(Events.InteractionCreate, (i) => void handleInteraction(i, client));
  client.on(Events.MessageCreate, (m) => { if (!m.guildId) void handleDm(m, client); });

  // Discord Premium Apps: map SKUs to tiers.
  const onEntitlement = (e: Entitlement) => {
    const tier = e.skuId === config.discordSkuTeam ? "team" : e.skuId === config.discordSkuPro ? "pro" : null;
    if (!tier || !e.guildId) return;
    const active = !e.deleted && (!e.endsTimestamp || e.endsTimestamp > Date.now());
    upsertSubscription({ guildId: e.guildId, provider: "discord", externalId: e.id, tier, status: active ? "active" : "canceled", currentPeriodEnd: e.endsTimestamp ?? null });
  };
  client.on(Events.EntitlementCreate, onEntitlement);
  client.on(Events.EntitlementUpdate, (_old, e) => onEntitlement(e));
  client.on(Events.EntitlementDelete, (e) => setSubscriptionStatus("discord", e.id, "canceled"));
  client.once(Events.ClientReady, async (c) => {
    if (!config.discordSkuPro && !config.discordSkuTeam) return;
    try {
      for (const e of (await c.application.entitlements.fetch({ excludeEnded: true })).values()) onEntitlement(e);
    } catch (err) { console.warn("[billing] couldn't sync Discord entitlements:", (err as Error).message); }
  });

  registerNotifications(client);
  return client;
}

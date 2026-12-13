import { type Client, type GuildMember, type Interaction, PermissionFlagsBits } from "discord.js";
import type { Actor } from "../services/types.js";
import { forbidden } from "../services/errors.js";
import { ensureGuild, ensureUser, noteMembership } from "../services/guilds.js";

export function actorFromMember(m: GuildMember): Actor {
  return {
    userId: m.id,
    guildId: m.guild.id,
    isAdmin: m.permissions.has(PermissionFlagsBits.ManageGuild),
    roleIds: [...m.roles.cache.keys()],
  };
}

/** Build an actor from a slash command / button in a server. */
export function actorFromInteraction(i: Interaction): Actor {
  if (!i.inGuild() || !i.guild) throw forbidden("Use this command in a server where I'm installed.");
  ensureGuild(i.guild.id, i.guild.name);
  ensureUser(i.user.id, i.user.username);
  noteMembership(i.user.id, i.guild.id);
  const perms = i.memberPermissions;
  const roles = i.member && "roles" in i.member
    ? Array.isArray(i.member.roles) ? i.member.roles : [...i.member.roles.cache.keys()]
    : [];
  return { userId: i.user.id, guildId: i.guild.id, isAdmin: !!perms?.has(PermissionFlagsBits.ManageGuild), roleIds: roles };
}

const cache = new Map<string, { actor: Actor | null; at: number }>();
const TTL = 2 * 60_000;

/**
 * Live membership check for the dashboard, MCP and DM buttons: returns null if the person
 * is not (or no longer) in the server, or the bot is not in it.
 */
export async function resolveActor(client: Client, guildId: string, userId: string): Promise<Actor | null> {
  const key = `${guildId}:${userId}`;
  const hit = cache.get(key);
  if (hit && Date.now() - hit.at < TTL) return hit.actor;
  let actor: Actor | null = null;
  const guild = client.guilds.cache.get(guildId);
  if (guild) {
    try {
      actor = actorFromMember(await guild.members.fetch(userId));
    } catch {
      actor = null; // not a member
    }
  }
  cache.set(key, { actor, at: Date.now() });
  if (cache.size > 50_000) cache.clear();
  return actor;
}

export function forgetActor(guildId: string, userId: string) {
  cache.delete(`${guildId}:${userId}`);
}

/** Servers both the bot and this person are in. */
export async function sharedGuilds(client: Client, userId: string, candidateIds?: string[]): Promise<{ id: string; name: string; icon: string | null; actor: Actor }[]> {
  const ids = candidateIds ?? [...client.guilds.cache.keys()];
  const out = [];
  for (const id of ids) {
    const g = client.guilds.cache.get(id);
    if (!g) continue;
    const actor = await resolveActor(client, id, userId);
    if (actor) out.push({ id, name: g.name, icon: g.iconURL({ size: 64 }), actor });
  }
  return out;
}

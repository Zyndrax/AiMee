import type { NextFunction, Request, Response } from "express";
import { config } from "../config.js";
import { getDb, now } from "../db/index.js";
import { decrypt, encrypt, hmac, randomToken, safeEqual, sha256 } from "../util/crypto.js";
import { ensureUser } from "../services/guilds.js";
import type { PageUser } from "./html.js";

/**
 * "Log in with Discord" (OAuth2 authorization-code flow) with scopes identify + guilds only.
 * Sessions: random id in an HttpOnly cookie; only its SHA-256 is stored. The Discord access
 * token is stored encrypted and used only to list the person's servers.
 */
const SID = "tl_sid";
const STATE = "tl_state";
const SESSION_MS = 7 * 86_400_000;
const DISCORD = "https://discord.com/api/v10";

export function parseCookies(req: Request): Record<string, string> {
  const out: Record<string, string> = {};
  for (const part of (req.headers.cookie ?? "").split(";")) {
    const i = part.indexOf("=");
    if (i > 0) out[part.slice(0, i).trim()] = decodeURIComponent(part.slice(i + 1).trim());
  }
  return out;
}

const cookieOpts = (maxAgeMs: number) => ({ httpOnly: true, secure: config.publicUrl.startsWith("https://"), sameSite: "lax" as const, path: "/", maxAge: maxAgeMs });

export interface Session extends PageUser { accessToken: string; sidHash: string }

declare module "express-serve-static-core" {
  interface Request { session?: Session | null }
}

export function loadSession(req: Request, _res: Response, next: NextFunction) {
  const sid = parseCookies(req)[SID];
  req.session = null;
  if (sid) {
    const row = getDb().prepare("SELECT * FROM web_sessions WHERE id_hash = ? AND expires_at > ?").get(sha256(sid), now()) as
      { id_hash: string; user_id: string; username: string; access_token_enc: string; csrf: string } | undefined;
    if (row) {
      try {
        req.session = { id: row.user_id, username: row.username, csrf: row.csrf, accessToken: decrypt(row.access_token_enc), sidHash: row.id_hash };
      } catch { /* key rotated: treat as logged out */ }
    }
  }
  next();
}

export function requireLogin(req: Request, res: Response, next: NextFunction) {
  if (!req.session) { res.redirect(303, `/login?next=${encodeURIComponent(req.originalUrl)}`); return; }
  next();
}

/** CSRF check for every state-changing form post. */
export function requireCsrf(req: Request, res: Response, next: NextFunction) {
  const token = (req.body as Record<string, string> | undefined)?._csrf ?? "";
  if (!req.session || !safeEqual(token, req.session.csrf)) { res.status(403).send("Invalid form token. Go back, reload the page and try again."); return; }
  next();
}

const safeNext = (n: unknown) => (typeof n === "string" && /^\/(?!\/)[\w\-/?=&%.]*$/.test(n) ? n : "/");

export function login(req: Request, res: Response) {
  const state = randomToken(18);
  const next = safeNext(req.query.next);
  res.cookie(STATE, `${state}.${hmac(state + next)}.${encodeURIComponent(next)}`, cookieOpts(10 * 60_000));
  const url = new URL("https://discord.com/oauth2/authorize");
  url.search = new URLSearchParams({
    client_id: config.discordClientId, response_type: "code", scope: "identify guilds",
    redirect_uri: `${config.publicUrl}/auth/callback`, state, prompt: "none",
  }).toString();
  res.redirect(303, url.toString());
}

export async function callback(req: Request, res: Response) {
  const raw = parseCookies(req)[STATE] ?? "";
  res.clearCookie(STATE, { path: "/" });
  const [state, sig, nextEnc] = raw.split(".");
  const next = safeNext(decodeURIComponent(nextEnc ?? ""));
  if (!state || typeof req.query.state !== "string" || !safeEqual(req.query.state, state) || !safeEqual(sig ?? "", hmac(state + next))) {
    res.status(400).send("Login expired or invalid. <a href=\"/login\">Try again</a>.");
    return;
  }
  if (typeof req.query.code !== "string") { res.redirect(303, "/"); return; }

  const tokenRes = await fetch(`${DISCORD}/oauth2/token`, {
    method: "POST",
    headers: { "Content-Type": "application/x-www-form-urlencoded" },
    body: new URLSearchParams({
      grant_type: "authorization_code", code: req.query.code, redirect_uri: `${config.publicUrl}/auth/callback`,
      client_id: config.discordClientId, client_secret: config.discordClientSecret,
    }),
  });
  if (!tokenRes.ok) { res.status(502).send("Discord login failed. <a href=\"/login\">Try again</a>."); return; }
  const tok = (await tokenRes.json()) as { access_token: string; expires_in: number };
  const me = (await (await fetch(`${DISCORD}/users/@me`, { headers: { Authorization: `Bearer ${tok.access_token}` } })).json()) as { id: string; username: string; global_name?: string };
  if (!me?.id) { res.status(502).send("Discord login failed."); return; }

  ensureUser(me.id, me.username);
  const sid = randomToken(32);
  const ttl = Math.min(SESSION_MS, tok.expires_in * 1000);
  getDb().prepare("INSERT INTO web_sessions (id_hash, user_id, username, access_token_enc, csrf, expires_at) VALUES (?, ?, ?, ?, ?, ?)")
    .run(sha256(sid), me.id, me.global_name || me.username, encrypt(tok.access_token), randomToken(18), now() + ttl);
  res.cookie(SID, sid, cookieOpts(ttl));
  res.redirect(303, next);
}

export function logout(req: Request, res: Response) {
  if (req.session) getDb().prepare("DELETE FROM web_sessions WHERE id_hash = ?").run(req.session.sidHash);
  res.clearCookie(SID, { path: "/" });
  res.redirect(303, "/");
}

export interface OAuthGuild { id: string; name: string; icon: string | null; owner: boolean; permissions: string }
const guildCache = new Map<string, { at: number; guilds: OAuthGuild[] }>();

/** The person's own server list from Discord (cached 60 s). */
export async function userGuilds(s: Session): Promise<OAuthGuild[]> {
  const hit = guildCache.get(s.id);
  if (hit && Date.now() - hit.at < 60_000) return hit.guilds;
  const r = await fetch(`${DISCORD}/users/@me/guilds`, { headers: { Authorization: `Bearer ${s.accessToken}` } });
  if (!r.ok) return hit?.guilds ?? [];
  const guilds = (await r.json()) as OAuthGuild[];
  guildCache.set(s.id, { at: Date.now(), guilds });
  return guilds;
}

export const MANAGE_GUILD = 1n << 5n;

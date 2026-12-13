import { getDb, now } from "../db/index.js";
import { randomToken, sha256 } from "../util/crypto.js";
import { UserError } from "./errors.js";

/** Personal access tokens for the MCP connector. Only the SHA-256 hash is stored. */
export const TOKEN_PREFIX = "tl_pat_";
const MAX_TOKENS = 10;

export interface ApiToken { id: number; user_id: string; name: string; last_used_at: number | null; expires_at: number | null; revoked_at: number | null; created_at: number }

export function createToken(userId: string, name: string, expiresInDays: number | null): { token: string; record: ApiToken } {
  const label = name.trim().slice(0, 60) || "AI connector";
  const active = (getDb().prepare("SELECT COUNT(*) AS n FROM api_tokens WHERE user_id = ? AND revoked_at IS NULL").get(userId) as { n: number }).n;
  if (active >= MAX_TOKENS) throw new UserError(`You already have ${MAX_TOKENS} active tokens. Revoke one first.`);
  const token = TOKEN_PREFIX + randomToken(32);
  const r = getDb().prepare("INSERT INTO api_tokens (user_id, name, token_hash, expires_at, created_at) VALUES (?, ?, ?, ?, ?)")
    .run(userId, label, sha256(token), expiresInDays ? now() + expiresInDays * 86_400_000 : null, now());
  return { token, record: getDb().prepare("SELECT id, user_id, name, last_used_at, expires_at, revoked_at, created_at FROM api_tokens WHERE id = ?").get(Number(r.lastInsertRowid)) as unknown as ApiToken };
}

export function verifyToken(token: string): string | null {
  if (!token.startsWith(TOKEN_PREFIX)) return null;
  const row = getDb().prepare("SELECT id, user_id, expires_at, revoked_at, last_used_at FROM api_tokens WHERE token_hash = ?").get(sha256(token)) as
    { id: number; user_id: string; expires_at: number | null; revoked_at: number | null; last_used_at: number | null } | undefined;
  if (!row || row.revoked_at || (row.expires_at && row.expires_at < now())) return null;
  if (!row.last_used_at || now() - row.last_used_at > 60_000) getDb().prepare("UPDATE api_tokens SET last_used_at = ? WHERE id = ?").run(now(), row.id);
  return row.user_id;
}

export function listTokens(userId: string): ApiToken[] {
  return getDb().prepare("SELECT id, user_id, name, last_used_at, expires_at, revoked_at, created_at FROM api_tokens WHERE user_id = ? AND revoked_at IS NULL ORDER BY created_at DESC").all(userId) as unknown as ApiToken[];
}

export function revokeToken(userId: string, id: number): boolean {
  return Number(getDb().prepare("UPDATE api_tokens SET revoked_at = ? WHERE id = ? AND user_id = ? AND revoked_at IS NULL").run(now(), id, userId).changes) > 0;
}

# AiMee Android Pairing & Companion Workflow — Design Draft

> **Status: unverified draft.** No research sources were retrieved for this task, so no external claims are sourced here. This document proposes a design; it does not describe anything that has been built, configured, or activated on any host. AImee's voice direction is drawn only from the supplied memory note.

---

## 0. Assumptions to confirm

| # | Assumption | Default if unconfirmed |
|---|---|---|
| A1 | The companion is a separate app that runs alongside a host service (desktop or cloud). | Treat host as a local-network service with a cloud fallback. |
| A2 | Android supports both pairing over the same LAN and pairing through a relay for remote users. | Ship LAN-only in v1; relay is a fast follow. |
| A3 | The host exposes a pairing endpoint plus an authenticated channel. | Define the protocol below as the contract. |
| A4 | Users are non-technical and must not paste keys by hand. | All crypto is behind QR scan / short code. |

---

## 1. Pairing flow (v1: LAN + QR)

**Goal:** a user can go from installing the app to a trusted session in under 60 seconds, with no manual key handling.

### Triggers
- **Host side:** "Pair a device" shows a QR and a 6-digit short code with a 5-minute TTL.
- **Android side:** "Connect to AiMee" → camera scan.

### Steps
1. **Discovery.** The Android app lists candidate hosts via mDNS/BLE beacon on the local network. The host offers an "invisible" mode that skips discovery and relies on scanning the QR only.
2. **Scan.** The QR encodes: host ID, ephemeral public key, relay hint, protocol version, and a one-time pairing token. The token is bound to the host's displayed short code.
3. **Confirm.** The app shows the short code it derived from the QR; the host screen shows its own code. The user taps **Match** on each device. This is a human-visible check that the correct devices are paired, and it blocks textbook man-in-the-middle attacks.
4. **Key agreement.** The client generates an ephemeral key pair, does an ECDH-style handshake with the host's ephemeral key, and derives a session key. The pairing token is consumed.
5. **Persist.** The app stores a device credential in Android Keystore (StrongBox if available). The host records the device ID + public key in a trusted-devices list.
6. **Finish.** The host shows "1 device paired." The app lands on the companion home screen.

### Failure & recovery
- **Wrong code:** explicit error, token burned, host must regenerate.
- **Token expired:** "Code expired — tap Refresh on the host."
- **Multiple hosts discovered:** sort by most recently active; require QR in ambiguous cases.
- **Re-pairing:** a lost device can be revoked from the host; the user signs out of the app and scans a fresh QR.

---

## 2. Companion interaction model

AImee is a **companion**, not a command console. Voice and copy follow Aimee's writing — warm, direct, a little playful, plain words over jargon.

### Home screen
- Presence indicator: *Here*, *Thinking*, *Away*.
- One primary action: **Talk to AImee** (hold-to-talk, with a tap-to-toggle alternative).
- A quiet activity line: "Last chat 2h ago."

### Presence states
| State | App shows | Behavior |
|---|---|---|
| Connected | Soft glow, "Here" | Voice and text enabled |
| Thinking | Pulsing ring | Input queued; cancel available |
| Away | Dim, "Away" | No push; resumes on open |
| Reconnecting | "Catching up…" | Buffered messages flush on connect |

### Voice
- Start in **push-to-talk**; opt into hands-free wake word later (explicit permission, visible mic indicator).
- Streaming transcript, editable before send if confidence is low.
- AImee speaks short first, offers detail on request — mirroring Aimee's "lead with the point" habit.
- Mute is one tap and never buried.

---

## 3. Message & sync semantics

- **Optimistic send:** the message appears immediately with a pending tick; reconciled on ack.
- **Ordering:** per-conversation monotonic IDs; server is source of truth on conflict.
- **Offline queue:** capped (e.g. 50 items / 24h), visible to the user, discardable.
- **Push:** high-priority FCM for presence changes and replies; silent data push for sync. Respect Android notification channels so users can mute one without the other.

---

## 4. Permissions & privacy (proposal, not activation)

| Permission | Why | When requested |
|---|---|---|
| Camera | QR scan only | First pairing |
| Microphone | Voice input | First "Talk" tap |
| Notifications | Replies, "Away" alerts | After first successful conversation |
| Nearby devices / Bluetooth | Host discovery (if used) | When discovery is enabled |

- No background mic by default. Wake word is an explicit opt-in with a persistent indicator.
- Device credentials live in Keystore; no keys in shared prefs or logs.
- "Forget this device" wipes local credentials and revokes server-side.
- Data export and delete on request from the companion settings.

---

## 5. Test plan

**Unit:** token TTL and single-use; key derivation determinism; offline queue ordering; state-machine transitions.

**Instrumented (Android):**
- Pair success, wrong code, expired token, duplicate scan.
- Reconnect after airplane mode, after app kill, after host restart.
- Revocation from host while app is open.
- Mic permission denied → graceful text fallback.

**Manual / E2E:**
- Two devices on the same network; one on a guest network where mDNS is blocked → confirm QR-only path works.
- Accessibility pass: TalkBack labels, contrast, 48dp targets, reduced-motion.
- Security review: replay of an old QR, token reuse, credential theft from backup.

**Exit criteria:** ≥95% pairing success in usability test; no credential leakage in logs; all state transitions covered by tests.

---

## 6. Rollback plan

- **Feature flag** `companion_pairing_v1` gates the whole flow; flip off → app returns to a "How to connect" help screen.
- **Host-side:** revoke-all endpoint clears trusted devices; QR issuance behind the same flag.
- **App update:** staged rollout (5% → 25% → 100%) with crash/ANR gates; halt on regression.
- **Data:** pairing records are additive — revoking leaves no orphaned sessions; credentials are per-device and independently revocable.
- **No silent activation:** every permission and background behavior above requires an explicit user action at first use.

---

## 7. Open questions for the owner

1. Is the host local-only, cloud, or both in v1?
2. Should AImee's voice be TTS, recorded, or text-first with optional voice?
3. Is wake-word expected in v1, or is push-to-talk enough?
4. What identity does the host use — account, device, or both?

*Draft artifact only — no host code was written, configured, or run.*
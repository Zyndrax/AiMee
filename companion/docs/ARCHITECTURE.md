# AiMee implementation

AiMee’s core is a local Node 24 service, consumed by the browser dashboard and Electron desktop shell. DeepSeek supplies the personality and conversational planner. The core exposes bounded tools for delegation, memory, reusable workflows, and Tasklane project management. Task workers can use DeepSeek, OpenAI, or local Ollama. A worker returns an artifact; generated host code is not executed.

## Persistence

SQLite is the local working cache. A durable outbox sends memories, conversations, workflows, and fleet state to AimeeSupaCore in Supabase. A device credential is generated locally; only its SHA-256 hash is stored in Supabase. Row Level Security is enabled, direct anonymous table access is revoked, and narrowly scoped RPCs resolve ownership from the device credential. No service-role key is sent to the dashboard. Failed sync keeps local changes queued for retry. Deleted records use tombstones so other devices remove them. Tasks from another device are visible but never automatically executed here.

This is a single-owner preview. Conflict resolution is last server write, with local pending changes taking priority before upload. Proactive schedules are local to the running process. Distributed worker leases, multi-user authentication, vector recall, encrypted cloud payloads, and production data retention are future work. Do not treat prompt instructions as a security boundary.

## Discord and Tasklane

The configured application is `1337705976110776380`, guild `568919329282850838`, and owner `115922589670440960`. One Discord client handles AiMee chat, voice, and Tasklane interactions. Tasklane’s existing services enforce project permissions. Personal projects have a separate local workspace; server operations require a live membership check. Slash command registration upserts Tasklane’s own commands in the configured guild and preserves unrelated commands.

The history importer stores only the owner’s messages. It walks accessible text channels, active threads, and accessible archived threads. It honors rate limits, resumes from checkpoints, and reports unavailable history. Deleted/inaccessible historical messages cannot be recovered. Attachments are stored as metadata and links, not downloaded. The raw archive remains local and is not used as model context automatically.

Voice is opt-in through `!voice`, limited to the owner, and stops with `!leave`. ElevenLabs is the selected speech provider, using the supplied voice ID and Scribe transcription. It can alternatively use configured local OpenAI-compatible Whisper/Kokoro services. PCM buffers are held only in memory. Spoken content goes through DeepSeek as text. Discord audio receive is not a documented stable Discord API; live validation remains necessary.

## Character and extensions

Mk6 by 0x4682B4 is loaded with Pixi 8 and a Cubism 5-compatible renderer. The official Core runtime was downloaded after the user accepted its SDK license. The model, SDK runtime, and license files are local assets and excluded from source control and application installers. The model ZIP and SDK ZIP can be imported from Connections. A generated manifest connects idle motions, expressions, eye blinking, and mouth parameters. Speech-driven mouth movement is an approximation, not phoneme synchronization.

Self-extension currently means learning persistent declarative worker recipes. New executable plugins require a separate isolated build/test/activation system. There is no host shell tool, unrestricted filesystem tool, automatic code deployment, or model-weight training in this version.

## Platforms

The core is portable Node code for Windows, macOS, and Linux. Electron supplies a native desktop window and packaging targets for those systems. Only Windows can be validated on this host. Android needs a paired mobile client and secure remote execution gateway; responsive layout alone does not supply an Android backend. Android packaging is not complete.

## Source lineage

The primary repository is Zyndrax/Aimee, based on commit `3387162f5ddcda5854f2ff28271e976f64be7533`. Its original Python knowledge/memory modules remain in place. The runnable companion is in `companion/`. Tasklane is vendored inside the companion from Zyndrax/tasklane commit `b3eb3c940cf59f91d65d3118d6b7398c0e6cacb8`, with an embedding adapter and DeepSeek callback. Its standalone features remain available. This private integration does not grant rights to redistribute Tasklane or the Live2D assets.

# AiMee

AiMee is a personal AI companion with a DeepSeek personality core, a concurrent agent fleet, persistent Supabase memory, a Live2D character, and an embedded Tasklane project board. This branch extends the existing Aimee repository; its original Python modules are preserved.

## Run the companion

Requires Node.js 24.17 or newer.

```powershell
npm run setup
# Configure companion/.env locally; see companion/.env.example.
npm start
```

Open http://127.0.0.1:4317. Use `npm run desktop` for the desktop window and `npm test` for both companion and Tasklane tests.

- [Setup and credentials](companion/docs/SETUP.md)
- [Architecture and current limits](companion/docs/ARCHITECTURE.md)
- [Aimee personality provenance](companion/docs/personality-provenance.md)
- [Android design draft](companion/docs/ANDROID_DESIGN_DRAFT.md)
- [Original Python library documentation](docs/legacy-python-library.md)

## Implemented

- DeepSeek chat with Aimee-inspired style and real tools for delegation, memory, workflows, and projects.
- Three concurrent, cancellable workers with DeepSeek/OpenAI/Ollama routing.
- Supabase core memory with a local SQLite cache, durable sync outbox, scoped device credentials, RLS, and deletion propagation.
- Mk6 Live2D integration, expressions, idle animation, and approximate speech-driven mouth movement. Private model/runtime assets are imported locally and excluded from Git/installers.
- Tasklane services, projects, tasks, and project-to-worker execution. Completed worker drafts move to review.
- One Discord bot client for companion chat, Tasklane commands, opted-in owner voice, and an exact-author history importer.
- ElevenLabs synthesis/Scribe transcription, with optional local speech services.
- Daily proactive research while the service runs, when a search key and schedule are configured.
- Electron desktop shell and Windows/macOS/Linux packaging targets.

## Current limits

This is an early development build, not a complete Color/Dot/Echo replacement. Discord requires a valid bot token and live validation. ElevenLabs requires access to the selected voice; the supplied voice ID returned voice_not_found during verification. Creative MCP is installed separately and requires account sign-in/new session. Android implementation, signed macOS/Linux releases, computer control, distributed worker leases, vector recall, and isolated executable plugin activation remain future work. Learning currently means memories and reusable worker recipes, not model-weight training.

Secrets, private archives, model assets, runtime binaries, and generated releases are excluded from source control. Existing Python knowledge modules are legacy code and are not used as the companion runtime.

# Running AiMee

Use Node.js 24.17 or newer. From `companion/`:

```powershell
npm ci
npm run tasklane:setup
Copy-Item .env.example .env
# Fill in local credentials. Do not commit .env.
npm start
```

Open `http://127.0.0.1:4317`. DeepSeek can also be connected with a session-only key in Personality & settings. `npm run desktop` opens the desktop window. `npm run desktop:windows` builds an unsigned portable Windows executable. macOS and Linux packaging scripts require their corresponding build hosts and platform prerequisites. Production signing is not configured.

The development workstation already has a provisioned Supabase device credential in its ignored local `.env`. Do not overwrite that file when continuing this checkout. A fresh device needs a new random credential and a corresponding hashed entry in `aimee_core_devices`; never reuse an owner’s device credential in a public mobile build. The migration is in the repository’s top-level `supabase/migrations/`.

## Discord

Enter a fresh **bot token** in Connections, or set `DISCORD_BOT_TOKEN` in `.env`. The application ID, application public key, and OAuth client secret cannot replace a bot token. Enable Message Content Intent in Discord Developer Portal and invite the application to the configured guild with the necessary message-history, thread, voice-connect/speak, and application-command permissions. Administrator permission is unnecessary.

Use “Sync Tasklane slash commands” after connecting. Mention AiMee to chat. The personal dashboard project workspace is separate from guild projects. The existing Tasklane commands work in the guild under its permission checks.

Use “Import Aimee’s messages” or `npm run archive` to collect accessible history. Import progress is shown in Connections; the detailed report is `data/discord-import-report.json`. Raw messages are in `data/aimee-discord.sqlite` and are excluded from Git and cloud sync.

ElevenLabs is the selected voice provider. Set `ELEVENLABS_API_KEY` locally and `ELEVENLABS_VOICE_ID` to the chosen voice. The app uses ElevenLabs speech synthesis and Scribe transcription; audio/text is sent to ElevenLabs. The selected voice must exist in the API key’s workspace. The official ElevenLabs Codex Creative MCP plugin is also installed on this workstation, but its OAuth sign-in and a new Codex session are required.

For optional local-only voice instead, run local speech services and configure `VOICE_ENABLED`, `STT_BASE_URL`, `TTS_BASE_URL`, and their model/voice settings. TTS must return signed 16-bit little-endian mono PCM at `TTS_PCM_RATE`; AiMee converts it to Discord’s 48 kHz stereo format. Mention the bot with `!voice` while in a voice channel; `!leave` stops reception. These services are not bundled.

## Live2D

In Connections, import the model ZIP and official Cubism SDK ZIP. The supplied Mk6 model and official SDK are already prepared on this workstation. The uploaded ZIP includes its creator’s license; retain those files. The renderer uses local protected asset routes. Private model files and Cubism runtime are intentionally excluded from installers and Git.

## Other providers and proactive research

OpenAI workers use `OPENAI_API_KEY` and `OPENAI_MODEL`. Ollama uses its local OpenAI-compatible endpoint and requires `OLLAMA_ENABLED=true`. Daily proactive research requires `BRAVE_API_KEY`, a configured DeepSeek core, a chosen topic, and an enabled schedule in settings. It runs while the server stays open, at most once per 24 hours. It does not install an operating-system background service.

## Validation

```powershell
npm test
npm run tasklane:test
npm run build
```

Live Discord text/voice, OAuth, archived private-thread access, macOS/Linux installers, Android, computer control, and executable extension activation still require implementation or live validation as described in ARCHITECTURE.md. Runtime dependencies were audited separately from desktop build dependencies; upstream desktop packager advisories must be reviewed before release.

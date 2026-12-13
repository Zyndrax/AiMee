import { assertSecrets, config, features } from "./config.js";
import { initDb } from "./db/index.js";
import { createClient } from "./bot/client.js";
import { startScheduler } from "./scheduler.js";
import { createWebServer } from "./web/server.js";

assertSecrets();
initDb(config.databasePath);

const client = createClient();
const app = createWebServer(client);
const server = app.listen(config.port, () => console.log(`[web] listening on :${config.port} (${config.publicUrl})`));

console.log(`[config] stripe=${features.stripe} hostedAi=${features.hostedAi} oauth=${features.oauth} membersIntent=${config.membersIntent}`);

let stopScheduler = () => {};
if (features.discord) {
  client.once("clientReady", () => { stopScheduler = startScheduler(client); });
  await client.login(config.discordToken);
} else {
  console.warn("[bot] DISCORD_TOKEN / DISCORD_CLIENT_ID not set: running the web server only.");
}

const shutdown = async () => {
  console.log("Shutting down...");
  stopScheduler();
  server.close();
  await client.destroy();
  process.exit(0);
};
process.on("SIGINT", shutdown);
process.on("SIGTERM", shutdown);

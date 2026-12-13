/** Register slash commands with Discord. Run once after deploys that change commands. */
import { REST, Routes } from "discord.js";
import { config, features } from "../config.js";
import { commands } from "./commands/index.js";

if (!features.discord) {
  console.error("Set DISCORD_TOKEN and DISCORD_CLIENT_ID in .env first.");
  process.exit(1);
}
const rest = new REST().setToken(config.discordToken);
const body = commands.map((c) => c.data.toJSON());
const route = config.discordDevGuildId
  ? Routes.applicationGuildCommands(config.discordClientId, config.discordDevGuildId)
  : Routes.applicationCommands(config.discordClientId);
await rest.put(route, { body });
console.log(`Registered ${body.length} commands ${config.discordDevGuildId ? `to dev server ${config.discordDevGuildId}` : "globally"}.`);

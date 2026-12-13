/** Embedded Tasklane: reuse AiMee's one Discord client and local server. */
import {type Client,type Message,Events} from 'discord.js';
import {initDb} from './db/index.js';
import {config} from './config.js';
import {ensureGuild,ensureUser,updateGuild} from './services/guilds.js';
import {createProject,listProjects,projectStats} from './services/projects.js';
import {createTask,listTasks,updateTask} from './services/tasks.js';
import {handleInteraction} from './bot/interactions.js';
import {handleDm} from './bot/dm.js';
import {registerNotifications} from './bot/notify.js';
import {startScheduler} from './scheduler.js';
import {commands} from './bot/commands/index.js';
import {events} from './services/events.js';
import {resolveActor} from './bot/actor.js';
import {setEmbeddedCompletion} from './ai/claude.js';
import type {Actor,Status,Priority} from './services/types.js';

const GUILD='568919329282850838',OWNER='115922589670440960';
const localActor:Actor={userId:OWNER,guildId:'personal:'+OWNER,isAdmin:true,roleIds:[]};
let discord:Client|null=null;

export function initialize(options:{databasePath:string;encryptionKey:string;complete:(messages:{role:string;content:string}[])=>Promise<string>}) {
  initDb(options.databasePath);config.encryptionKey=options.encryptionKey;
  config.discordClientId='1337705976110776380';config.botName='AiMee';
  config.embeddedAi=true;
  setEmbeddedCompletion(options.complete);
  ensureGuild(localActor.guildId,'Aimee’s personal workspace');ensureUser(OWNER,'imgonnarats');
  updateGuild(localActor.guildId,{ai_mode:'hosted'});
}
async function actor(scope='personal'):Promise<Actor> {
  if(scope==='personal')return localActor;
  if(scope!=='discord' || !discord)throw new Error('Connect the Discord bot to manage server projects.');
  const result=await resolveActor(discord,GUILD,OWNER);if(!result)throw new Error('Discord membership could not be verified.');return result;
}
export async function overview(scope='personal') {
  const a=await actor(scope);return {scope,projects:listProjects(a).map(p=>({...p,stats:projectStats(p.id)})),tasks:listTasks(a,{limit:200})};
}
export async function createProjectForOwner(input:{name:string;description?:string;scope?:string}) {return createProject(await actor(input.scope),input);}
export async function createTaskForOwner(input:{project:string;title:string;description?:string;priority?:Priority;scope?:string}) {
  return createTask(await actor(input.scope),input.project,{title:input.title,description:input.description,priority:input.priority});
}
export async function updateTaskForOwner(input:{number:number;status:Status;scope?:string}) {return updateTask(await actor(input.scope),input.number,{status:input.status});}
export function isDmCommand(content:string) {return /^(tasks|my tasks|list|done\s+#?\d+|start\s+#?\d+|snooze\s+#?\d+)/i.test(content.trim());}
export async function handleDmCommand(message:Message,client:Client) {return handleDm(message,client);}
export async function attach(client:Client) {
  discord=client;const guild=client.guilds.cache.get(GUILD);if(guild)ensureGuild(guild.id,guild.name);
  const onInteraction=(interaction:Parameters<typeof handleInteraction>[0])=>{
    if(interaction.user.id===OWNER && (!interaction.guildId || interaction.guildId===GUILD))void handleInteraction(interaction,client);
  };
  client.on(Events.InteractionCreate,onInteraction);
  const names=['task.created','task.updated','task.deleted','comment.added'];
  const before=new Map(names.map(name=>[name,new Set(events.listeners(name))]));
  registerNotifications(client);
  const added=names.flatMap(name=>events.listeners(name).filter(fn=>!before.get(name)!.has(fn)).map(fn=>({name,fn})));
  const stopScheduler=startScheduler(client);
  // This private companion has one owner; explicit server AI setup remains available.
  if(guild)updateGuild(GUILD,{ai_mode:'hosted'});
  return {stop(){stopScheduler();client.off(Events.InteractionCreate,onInteraction);for(const {name,fn} of added)events.off(name,fn);if(discord===client)discord=null;}};
}
export async function registerCommands(client:Client) {
  if(!client.application)throw new Error('Discord is not ready.');
  for(const command of commands)await client.application.commands.create(command.data.toJSON(),GUILD);
  return commands.length;
}

import {fileURLToPath} from 'node:url';
import {DiscordAPI} from './discord-api.mjs';
import {ArchiveStore} from './archive-store.mjs';

export const GUILD='568919329282850838';
export const AIMEE='115922589670440960';
export const APPLICATION='1337705976110776380';

export async function importChannel(api,archive,channel,{guildId=GUILD,targetId=AIMEE,log=()=>{}}={}) {
  const previous=archive.progress(channel.id);
  const state=previous && !previous.complete ? {...previous} : {before:undefined,stopAt:previous?.newest,complete:false,newest:undefined,pages:0};
  while(!state.complete) {
    const page=await api.get(`/channels/${channel.id}/messages`,{limit:100,before:state.before});
    if(!Array.isArray(page))throw new Error('Invalid Discord message page.');
    if(!page.length){state.complete=true;archive.checkpoint(channel.id,state);break;}
    if(!state.newest)state.newest=page.reduce((a,b)=>BigInt(a.id)>BigInt(b.id)?a:b).id;
    for(const message of page) {
      if(state.stopAt && BigInt(message.id)<=BigInt(state.stopAt)){state.complete=true;continue;}
      archive.save({...message,channel_id:channel.id},guildId,targetId);
    }
    const oldest=page.reduce((a,b)=>BigInt(a.id)<BigInt(b.id)?a:b).id;
    if(oldest===state.before)throw new Error('Discord pagination did not advance.');
    state.before=oldest;state.pages++;if(page.length<100)state.complete=true;
    archive.checkpoint(channel.id,state);log(`Channel ${channel.id}: ${state.pages} pages scanned; ${archive.count()} Aimee messages stored.`);
  }
  return state;
}

export async function discoverChannels(api,log=()=>{}) {
  const channels=await api.get(`/guilds/${GUILD}/channels`);
  const found=new Map(channels.filter(c=>[0,5].includes(c.type)).map(c=>[c.id,c]));
  const active=await api.get(`/guilds/${GUILD}/threads/active`);
  for(const thread of active.threads || [])found.set(thread.id,thread);
  const gaps=[];
  for(const channel of channels.filter(c=>[0,5,15,16].includes(c.type))) {
    for(const kind of ['public','private']) {
      let before;
      try {
        while(true) {
          const result=await api.get(`/channels/${channel.id}/threads/archived/${kind}`,{limit:100,before});
          const threads=result.threads || [];
          for(const thread of threads)found.set(thread.id,thread);
          if(!result.has_more || !threads.length)break;
          const next=threads.at(-1).thread_metadata?.archive_timestamp;
          if(!next || next===before)break;before=next;
        }
      }catch(error){if([403,404].includes(error.status)){gaps.push({channelId:channel.id,scope:`archived ${kind} threads`,status:error.status});log(`Channel ${channel.id}: some archived ${kind} threads are unavailable.`);}else throw error;}
    }
  }
  return {channels:[...found.values()],gaps};
}

export async function runArchive(token,{log=console.log}={}) {
  if(!token)throw new Error('Set DISCORD_BOT_TOKEN locally in .env. Application IDs, public keys and OAuth secrets are not bot tokens.');
  const api=new DiscordAPI(token);const identity=await api.get('/users/@me');
  if(!identity.bot || identity.id!==APPLICATION)throw new Error('This token does not belong to the specified AiMee bot application.');
  const archive=new ArchiveStore();
  const report={guildId:GUILD,targetId:AIMEE,started:new Date().toISOString(),gaps:[],channels:0};
  try {
    const discovered=await discoverChannels(api,log);report.gaps.push(...discovered.gaps);
    for(const channel of discovered.channels) {
      try {await importChannel(api,archive,channel,{log});report.channels++;}
      catch(error){if([403,404].includes(error.status)){report.gaps.push({channelId:channel.id,scope:'message history',status:error.status});log(`Channel ${channel.id}: message history unavailable.`);}else throw error;}
    }
    report.messages=archive.count();report.finished=new Date().toISOString();
    const {writeFile}=await import('node:fs/promises');await writeFile('data/discord-import-report.json',JSON.stringify(report,null,2));
    log(`Saved ${report.messages} Aimee messages from accessible history. ${report.gaps.length} access gaps recorded. Raw messages stayed local.`);
    return report;
  }finally{archive.close();}
}

if(process.argv[1]===fileURLToPath(import.meta.url))runArchive(process.env.DISCORD_BOT_TOKEN).catch(error=>{console.error(error.message);process.exitCode=1;});

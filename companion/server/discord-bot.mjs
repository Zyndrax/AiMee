import {Readable} from 'node:stream';
import {ArchiveStore} from './archive-store.mjs';
import {APPLICATION,AIMEE,GUILD,runArchive} from './archive-discord.mjs';
import {Speech} from './speech.mjs';

export async function startDiscord(core,{token=process.env.DISCORD_BOT_TOKEN,env=process.env}={}) {
  if(!token)throw new Error('A Discord bot token is required. Application credentials are not bot tokens.');
  const {Client,GatewayIntentBits,Partials}=await import('discord.js');
  const voice=await import('@discordjs/voice');
  const prism=(await import('prism-media')).default;
  const speech=new Speech(env);const archive=new ArchiveStore();
  const sessions=new Map();let importing=false;
  let tasklaneConnection=null;
  const client=new Client({intents:[GatewayIntentBits.Guilds,GatewayIntentBits.GuildMessages,GatewayIntentBits.DirectMessages,GatewayIntentBits.MessageContent,GatewayIntentBits.GuildVoiceStates],partials:[Partials.Channel]});
  const reply=(message,content)=>message.reply({content,allowedMentions:{parse:[],repliedUser:false}});
  async function say(session,text) {
    const pcm=await speech.synthesize(text);
    session.player.play(voice.createAudioResource(Readable.from([pcm]),{inputType:voice.StreamType.Raw}));
    await voice.entersState(session.player,voice.AudioPlayerStatus.Playing,15_000);
    await voice.entersState(session.player,voice.AudioPlayerStatus.Idle,90_000);
  }
  async function join(message) {
    if(!speech.ready)throw new Error('Enable VOICE_ENABLED and configure local STT_BASE_URL / TTS_BASE_URL first.');
    const member=await message.guild.members.fetch(message.author.id);const channel=member.voice.channel;
    if(!channel)throw new Error('Join a voice channel first.');
    sessions.get(message.guild.id)?.connection.destroy();
    const connection=voice.joinVoiceChannel({channelId:channel.id,guildId:message.guild.id,adapterCreator:message.guild.voiceAdapterCreator,selfDeaf:false});
    await voice.entersState(connection,voice.VoiceConnectionStatus.Ready,20_000);
    const player=voice.createAudioPlayer();connection.subscribe(player);
    const session={connection,player,busy:false};sessions.set(message.guild.id,session);
    connection.on('error',()=>{connection.destroy();sessions.delete(message.guild.id);});
    player.on('error',()=>{session.busy=false;});
    connection.receiver.speaking.on('start',userId=>{
      if(userId!==AIMEE || session.busy)return;session.busy=true;
      const opus=connection.receiver.subscribe(userId,{end:{behavior:voice.EndBehaviorType.AfterSilence,duration:800}});
      const decoder=new prism.opus.Decoder({rate:48000,channels:2,frameSize:960});
      const chunks=[];let bytes=0,done=false;
      const finish=async()=>{
        if(done)return;done=true;clearTimeout(timer);opus.destroy();decoder.destroy();
        try {
          if(bytes<19200)return;
          const text=await speech.transcribe(Buffer.concat(chunks));if(!text.trim())return;
          const answer=await core.chat(text);await say(session,answer.content);
        }catch {await reply(message,'voice hit a snag. check the speech services or try again in text.').catch(()=>{});}
        finally{session.busy=false;}
      };
      const timer=setTimeout(finish,20_000);
      decoder.on('data',chunk=>{if(bytes+chunk.length<=3_840_000){chunks.push(chunk);bytes+=chunk.length;}else finish();});
      decoder.on('end',finish);decoder.on('error',finish);opus.on('error',finish);opus.pipe(decoder);
    });
  }
  client.on('messageCreate',async message=>{
    if(message.author.bot || message.author.id!==AIMEE || (message.guild && message.guild.id!==GUILD))return;
    if(message.guild?.id===GUILD) {
      try {archive.save({id:message.id,channel_id:message.channelId,author:{id:message.author.id},content:message.content,timestamp:message.createdAt.toISOString(),edited_timestamp:message.editedAt?.toISOString() || null,attachments:[...message.attachments.values()]},GUILD,AIMEE);}
      catch {console.warn('A live Discord message could not be archived; the history importer can retry it.');}
    }
    if(message.guild && !message.mentions.has(client.user))return;
    const content=message.content.replace(/<@!?\d+>/g,'').trim();if(!content || content.length>6000)return;
    try {
      if(!message.guild && core.tasklane?.isDmCommand(content))return core.tasklane.handleDmCommand(message,client);
      if(content==='!archive') {
        if(importing)return reply(message,'the archive is already running.');importing=true;
        await reply(message,'i’m importing your messages from the channels i can access. the raw archive stays on this computer.');
        runArchive(token).then(report=>reply(message,`stored ${report.messages} of your messages. ${report.gaps.length} access gaps are listed in the local report.`)).catch(()=>reply(message,'the import paused. progress is saved; check the local configuration and try again.')).finally(()=>{importing=false;});return;
      }
      if(content==='!voice' && message.guild){await join(message);await reply(message,'i’m in your voice channel. i’ll listen only to you until !leave. audio goes to your configured speech service; my voice is AI-generated.');return;}
      if(content==='!leave' && message.guild){sessions.get(message.guild.id)?.connection.destroy();sessions.delete(message.guild.id);await reply(message,'left voice. we can keep talking here.');return;}
      await message.channel.sendTyping();const answer=await core.chat(content);
      for(let i=0;i<answer.content.length;i+=1900)await reply(message,answer.content.slice(i,i+1900));
    }catch(error){await reply(message,/Join a voice channel|Enable VOICE/.test(error.message)?error.message:'i couldn’t finish that. check my connection, or give me a moment if i’m replying already.').catch(()=>{});}
  });
  try {
    await client.login(token);
    if(!client.isReady())await new Promise((resolve,reject)=>{client.once('clientReady',resolve);setTimeout(()=>reject(new Error('Discord connection timed out.')),20_000).unref();});
    if(client.user.id!==APPLICATION)throw new Error('The token belongs to a different bot application.');
    if(core.tasklane)tasklaneConnection=await core.tasklane.attach(client);
  }catch(error){client.destroy();archive.close();throw error;}
  return {client,voiceReady:speech.ready,stop(){tasklaneConnection?.stop();for(const session of sessions.values())session.connection.destroy();client.destroy();archive.close();}};
}

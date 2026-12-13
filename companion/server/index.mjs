import http from 'node:http';
import { readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { randomBytes, timingSafeEqual } from 'node:crypto';
import {resolve,sep,extname} from 'node:path';
import {existsSync} from 'node:fs';
import { Store } from './store.mjs';
import { Providers } from './providers.mjs';
import { Core } from './core.mjs';
import {SupabaseSync} from './supabase-sync.mjs';
import {initializeTasklane} from './tasklane.mjs';
import {Speech} from './speech.mjs';

export function createApp({store = new Store(), providers = new Providers()} = {}) {
  const core = new Core(store,providers);
  const tasklaneReady=initializeTasklane(core);
  const cloud=new SupabaseSync(store,providers.env);cloud.start();
  let discordBot=null,discordConnecting=false,discordToken=providers.env.DISCORD_BOT_TOKEN || '';
  const archiveStatus={running:false,lastMessage:'No import started.',report:null};
  const token = randomBytes(32).toString('hex');
  const files = {'/':['index.html','text/html'], '/app.js':['app.js','text/javascript'], '/styles.css':['styles.css','text/css'], '/live2d.bundle.js':['live2d.bundle.js','text/javascript']};
  const send = (res,status,data) => {res.writeHead(status,{'Content-Type':'application/json','Cache-Control':'no-store'}); res.end(JSON.stringify(data));};
  const server = http.createServer(async (req,res) => {
    res.setHeader('X-Content-Type-Options','nosniff');
    res.setHeader('Content-Security-Policy',"default-src 'self'; connect-src 'self'; style-src 'self'; script-src 'self' 'wasm-unsafe-eval'; img-src 'self' data:; media-src 'self' blob:; frame-ancestors 'none'; base-uri 'none'");
    try {
      const host = req.headers.host;
      if (!host || !/^127\.0\.0\.1:\d+$/.test(host)) return send(res,403,{error:'Local connections only.'});
      const path = new URL(req.url,`http://${host}`).pathname;
      if (req.method === 'GET' && files[path]) {
        const [name,type]=files[path];
        if(path === '/') res.setHeader('Set-Cookie',`aimee=${token}; HttpOnly; SameSite=Strict; Path=/`);
        res.writeHead(200,{'Content-Type':type,'Cache-Control':'no-store'});
        return res.end(await readFile(new URL('../public/'+name,import.meta.url)));
      }
      if (!path.startsWith('/api/') && !path.startsWith('/model/') && !path.startsWith('/runtime/')) return send(res,404,{error:'Not found.'});
      const cookie = req.headers.cookie?.split(';').map(x=>x.trim()).find(x=>x.startsWith('aimee='))?.slice(6) || '';
      if(cookie.length !== token.length || !timingSafeEqual(Buffer.from(cookie),Buffer.from(token))) return send(res,401,{error:'Open the dashboard to start a local session.'});
      if(req.method==='GET' && path==='/runtime/live2dcubismcore.min.js') {
        res.writeHead(200,{'Content-Type':'text/javascript','Cache-Control':'private, max-age=3600'});return res.end(await readFile('data/runtime/live2dcubismcore.min.js'));
      }
      if(req.method==='GET' && path.startsWith('/model/')) {
        const root=resolve('data/models/mk6');const asset=resolve(root,decodeURIComponent(path.slice(7)));
        if(!asset.startsWith(root+sep) || !['.json','.moc3','.png'].includes(extname(asset))) return send(res,404,{error:'Not found.'});
        res.writeHead(200,{'Content-Type':{'.json':'application/json','.png':'image/png','.moc3':'application/octet-stream'}[extname(asset)],'Cache-Control':'private, no-store'});return res.end(await readFile(asset));
      }
      if (req.method === 'GET' && path === '/api/state') return send(res,200,{
        providers:providers.list(),messages:store.messages(),memories:store.memories(),workflows:store.workflows(),tasks:store.tasks(),chatBusy:core.chatBusy,
        proactive:store.setting('proactive',{enabled:false,topic:'Research useful developments for my current projects',nextRun:0}),
        speech:{provider:providers.env.ELEVENLABS_API_KEY?'elevenlabs':'browser',voiceId:providers.env.ELEVENLABS_VOICE_ID || 'vKLe0YHNYbVhk6y9v3QX'},tasklane:core.tasklane?await core.tasklane.overview():null,cloud:cloud.status,archive:archiveStatus,discord:{connected:!!discordBot,connecting:discordConnecting},
        connections:[{name:'Web research',ready:!!providers.env.BRAVE_API_KEY,detail:'Brave Search'}, {name:'Discord',ready:!!discordBot,detail:'Application 1337705976110776380 · '+(discordBot?'connected':'bot token required')}, {name:'Live2D',ready:existsSync('data/models/mk6/AiMee.model3.json') && existsSync('data/runtime/live2dcubismcore.min.js'),detail:'Mk6 by 0x4682B4 · '+(existsSync('data/runtime/live2dcubismcore.min.js')?'local assets':'runtime required · static preview available')}, {name:'Tasklane',ready:!!core.tasklane,detail:'Embedded project engine · shared Discord client'}, {name:'Supabase',ready:cloud.status.connected,detail:'AimeeSupaCore · '+(cloud.status.connected?'synced':'local cache active')}]
      });
      if (req.method !== 'POST') return send(res,404,{error:'Not found.'});
      if(path==='/api/assets/import') {
        if(req.headers.origin!==`http://${host}` || req.headers['content-type']!=='application/octet-stream')return send(res,403,{error:'Same-origin asset upload required.'});
        const chunks=[];let size=0;for await(const chunk of req){size+=chunk.length;if(size>256_000_000)return send(res,413,{error:'ZIP exceeds 256 MB.'});chunks.push(chunk);}
        try {const {importAssets}=await import('./model-assets.mjs');return send(res,200,await importAssets(Buffer.concat(chunks),req.headers['x-asset-type']));}
        catch{return send(res,400,{error:'The ZIP could not be imported. Choose a valid model or official Cubism SDK archive.'});}
      }
      if (req.headers.origin !== `http://${host}` || !req.headers['content-type']?.startsWith('application/json')) return send(res,403,{error:'Same-origin JSON requests required.'});
      let raw=''; for await (const chunk of req) { raw += chunk; if(Buffer.byteLength(raw)>24_000) return send(res,413,{error:'Request too large.'}); }
      let body; try {body=JSON.parse(raw);} catch {return send(res,400,{error:'Invalid JSON.'});}
      const text = (value,max=6000) => typeof value === 'string' && value.trim() && value.length<=max ? value.trim() : null;
      if(path === '/api/key') {const key=text(body.key,256); if(!key) return send(res,400,{error:'Enter a valid key.'}); providers.sessionKey=key; return send(res,200,{ok:true});}
      if(path==='/api/speech') {
        const content=text(body.content,1200);if(!content || !providers.env.ELEVENLABS_API_KEY)return send(res,400,{error:'ElevenLabs is not configured or the text is empty.'});
        try {const bytes=await new Speech(providers.env).elevenSpeech(content);res.writeHead(200,{'Content-Type':'audio/mpeg','Cache-Control':'no-store'});return res.end(bytes);}catch{return send(res,400,{error:'ElevenLabs could not generate speech. Check the key, voice access, and account credits.'});}
      }
      if(path === '/api/sync') {await cloud.sync();return send(res,200,cloud.status);}
      if(path.startsWith('/api/tasklane/')) {
        await tasklaneReady;if(!core.tasklane)return send(res,503,{error:'Build the Tasklane integration first.'});
        if(path==='/api/tasklane/project'){const name=text(body.name,80);if(!name)return send(res,400,{error:'A project needs a name.'});return send(res,201,await core.tasklane.createProjectForOwner({name,description:text(body.description,1000)||'',scope:body.scope}));}
        if(path==='/api/tasklane/task'){const title=text(body.title,200),project=text(body.project,80);if(!title||!project)return send(res,400,{error:'Select a project and enter a task.'});return send(res,201,await core.tasklane.createTaskForOwner({title,project,scope:body.scope}));}
        if(path==='/api/tasklane/run') {
          if(!Number.isInteger(body.number)||!['research','coding','planning','extension'].includes(body.role)||!providers.list().some(p=>p.id===body.provider&&p.ready))return send(res,400,{error:'Choose a valid task, specialty, and configured provider.'});
          const board=await core.tasklane.overview(body.scope);const task=board.tasks.find(t=>t.number===body.number);if(!task)return send(res,404,{error:'Task not found.'});
          const worker=core.enqueue({title:task.title+(task.description?'\n'+task.description:''),role:body.role,provider:body.provider,projectTask:{number:task.number,scope:body.scope || 'personal'}});
          await core.tasklane.updateTaskForOwner({number:task.number,status:'in_progress',scope:body.scope});return send(res,201,worker);
        }
        if(path==='/api/tasklane/status'){if(!Number.isInteger(body.number)||!['todo','in_progress','review','blocked','done'].includes(body.status))return send(res,400,{error:'Invalid task status.'});return send(res,200,await core.tasklane.updateTaskForOwner({number:body.number,status:body.status,scope:body.scope}));}
        if(path==='/api/tasklane/register'){if(!discordBot)return send(res,400,{error:'Connect Discord first.'});return send(res,200,{commands:await core.tasklane.registerCommands(discordBot.client)});}
      }
      if(path === '/api/discord/connect') {
        if(discordConnecting)return send(res,409,{error:'Discord is already connecting.'});
        const key=text(body.token,256) || discordToken;if(!key)return send(res,400,{error:'Enter the bot token from the Bot tab in Discord Developer Portal.'});
        discordConnecting=true;
        try {
          discordBot?.stop();discordBot=null;
          const {startDiscord}=await import('./discord-bot.mjs');discordBot=await startDiscord(core,{token:key,env:providers.env});discordToken=key;
          return send(res,200,{ok:true});
        }catch{return send(res,400,{error:'Discord could not connect. Use the bot token for application 1337705976110776380 and enable Message Content Intent.'});}
        finally{discordConnecting=false;}
      }
      if(path === '/api/discord/archive') {
        if(!discordToken)return send(res,400,{error:'Connect the Discord bot first.'});
        if(archiveStatus.running)return send(res,409,{error:'The archive is already running.'});
        archiveStatus.running=true;archiveStatus.lastMessage='Checking the bot and accessible channels…';
        import('./archive-discord.mjs').then(({runArchive})=>runArchive(discordToken,{log:message=>{archiveStatus.lastMessage=message;}})).then(report=>{archiveStatus.report=report;}).catch(()=>{archiveStatus.lastMessage='Import paused. Check bot permissions and credentials; progress was saved.';}).finally(()=>{archiveStatus.running=false;});
        return send(res,202,{ok:true});
      }
      if(path === '/api/chat') {const content=text(body.content); if(!content) return send(res,400,{error:'Message is empty or too long.'}); return send(res,200,await core.chat(content));}
      if(path === '/api/tasks') {
        const title=text(body.title,2000);
        if(!title || !['research','coding','planning','extension'].includes(body.role) || !providers.list().some(p=>p.id === body.provider && p.ready)) return send(res,400,{error:'Enter a task and choose a configured provider.'});
        return send(res,201,core.enqueue({title,role:body.role,provider:body.provider}));
      }
      if(path === '/api/cancel') return send(res,200,{ok:core.cancel(body.id)});
      if(path === '/api/memories') {const content=text(body.content,2000); if(!content) return send(res,400,{error:'Memory is empty or too long.'}); return send(res,201,store.remember(content));}
      if(path === '/api/forget') {store.forget(String(body.id)); return send(res,200,{ok:true});}
      if(path === '/api/delete-workflow') {store.deleteWorkflow(String(body.id));return send(res,200,{ok:true});}
      if(path === '/api/clear-chat') {if(core.chatBusy) return send(res,409,{error:'Wait for the current reply.'}); store.clearMessages(); return send(res,200,{ok:true});}
      if(path === '/api/proactive') {
        const topic=text(body.topic,1000); if(typeof body.enabled !== 'boolean' || !topic) return send(res,400,{error:'A research topic is required.'});
        const previous=store.setting('proactive',{nextRun:0});
        store.set('proactive',{enabled:body.enabled,topic,nextRun:previous.nextRun || Date.now()}); return send(res,200,{ok:true});
      }
      return send(res,404,{error:'Not found.'});
    } catch(error) {send(res,400,{error:['ProviderError','UserError'].includes(error.name) || /finishing a reply|queue is full/.test(error.message) ? error.message : 'Request failed. Check your connection and configuration.'});}
  });
  const timer=setInterval(()=>{try {core.tick();} catch {/* Retry next tick without crashing the server. */}},30_000); timer.unref();
  server.on('close',()=>{clearInterval(timer);cloud.stop();discordBot?.stop();core.stop();});
  return {server,core,store,providers};
}

if(process.argv[1] === fileURLToPath(import.meta.url)) {
  const app=createApp();
  const port=Number(process.env.PORT || 4317);
  app.server.listen(port,'127.0.0.1',()=>console.log(`AiMe(e) is ready at http://127.0.0.1:${port}`));
  const stop=()=>{app.core.stop();app.server.close();};
  process.on('SIGINT',stop);process.on('SIGTERM',stop);
}

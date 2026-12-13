import {test} from 'node:test';
import assert from 'node:assert/strict';
import {setTimeout as delay} from 'node:timers/promises';
import {Store} from '../server/store.mjs';
import {Core} from '../server/core.mjs';
import {Providers} from '../server/providers.mjs';
import {createApp} from '../server/index.mjs';

const waitFor=async predicate=>{for(let i=0;i<150;i++){if(predicate())return;await delay(5);}throw new Error('Timed out');};
const fakeProviders=complete=>({env:{BRAVE_API_KEY:'test'},list:()=>[{id:'deepseek',ready:true}],complete:complete || (async()=> 'A useful draft')});

test('fleet bounds concurrency, cancels queued work, and persists artifacts',async()=>{
  const store=new Store(':memory:');let active=0,peak=0,started=0;
  const providers=fakeProviders(async()=>{active++;started++;peak=Math.max(peak,active);await delay(35);active--;return 'artifact';});
  const core=new Core(store,providers,{concurrency:2});
  const tasks=Array.from({length:6},(_,i)=>core.enqueue({title:'Task '+i,role:'coding'}));
  core.cancel(tasks[5].id);
  await waitFor(()=>store.tasks().every(t=>!['queued','running'].includes(t.status)));
  assert.equal(peak,2);assert.equal(started,5);assert.equal(store.tasks().filter(t=>t.status==='completed').length,5);
  assert.equal(store.tasks().find(t=>t.id===tasks[5].id).status,'cancelled');core.stop();store.close();
});

test('running cancellation aborts the provider and cannot complete',async()=>{
  const store=new Store(':memory:');
  const providers=fakeProviders((id,messages,signal)=>delay(1000,'done',{signal}));
  const core=new Core(store,providers);const task=core.enqueue({title:'Cancel me',role:'coding'});
  await waitFor(()=>core.running.size===1);core.cancel(task.id);
  await waitFor(()=>core.running.size===0);
  assert.equal(store.tasks()[0].status,'cancelled');assert.equal(store.tasks()[0].result,'');core.stop();store.close();
});

test('proactive research needs actual search configuration and runs once per day',async()=>{
  const store=new Store(':memory:');const providers=fakeProviders();
  const core=new Core(store,providers,{search:async()=>({sources:[{url:'https://example.com',title:'Evidence'}],note:'test evidence'})});
  store.set('proactive',{enabled:true,topic:'Useful research',nextRun:0});
  providers.env.BRAVE_API_KEY='';core.tick(1000);assert.equal(store.tasks().length,0);
  providers.env.BRAVE_API_KEY='test';core.tick(1000);core.tick(2000);
  await waitFor(()=>store.tasks()[0]?.status==='completed');assert.equal(store.tasks().length,1);assert.equal(store.tasks()[0].sources.length,1);
  core.stop();store.close();
});

test('restart marks unfinished tasks interrupted instead of replaying side effects',()=>{
  const store=new Store(':memory:');store.task({id:'old',status:'running'});
  const core=new Core(store,fakeProviders());assert.equal(store.tasks()[0].status,'interrupted');core.stop();store.close();
});

test('failed chat does not save a false conversation; remembered data reaches the core',async()=>{
  const store=new Store(':memory:');store.remember('I prefer small steps.');let seen;
  const providers=fakeProviders(async(id,messages)=>{seen=messages;throw new Error('offline');});
  const core=new Core(store,providers);
  await assert.rejects(core.chat('Hello'));assert.equal(store.messages().length,0);assert.match(seen[0].content,/small steps/);
  providers.complete=async()=> 'Let’s find one useful next step.';await core.chat('Hello');assert.equal(store.messages().length,2);
  store.forget(store.memories()[0].id);assert.equal(store.memories().length,0);core.stop();store.close();
});

test('provider errors do not leak raw response bodies or credentials',async()=>{
  const providers=new Providers({DEEPSEEK_API_KEY:'secret'},async()=>({ok:false,status:401,text:async()=> 'secret'}));
  await assert.rejects(providers.complete('deepseek',[]),error=>error.message.includes('401')&&!error.message.includes('secret'));
  assert.equal(JSON.stringify(providers.list()).includes('secret'),false);
});

test('personality core delegates real work and receives tool results',async()=>{
  const store=new Store(':memory:');let round=0;
  const providers=fakeProviders();
  providers.turn=async(id,messages,signal,tools)=>{
    round++;
    if(round===1){assert.ok(tools.length);return {role:'assistant',content:null,tool_calls:[{id:'call-1',type:'function',function:{name:'delegate_task',arguments:JSON.stringify({title:'Draft a project plan',role:'planning',provider:'deepseek'})}}]};}
    assert.equal(messages.at(-1).role,'tool');assert.equal(JSON.parse(messages.at(-1).content).title,'Draft a project plan');
    return {role:'assistant',content:'I sent a planning worker to draft the project plan.'};
  };
  const core=new Core(store,providers);await core.chat('Please make a plan.');
  await waitFor(()=>store.tasks()[0]?.status==='completed');assert.equal(store.tasks().length,1);assert.equal(store.messages().length,2);
  core.stop();store.close();
});

test('local API requires a session, trusted host, and same-origin writes',async()=>{
  const store=new Store(':memory:');const app=createApp({store,providers:fakeProviders()});
  await new Promise(resolve=>app.server.listen(0,'127.0.0.1',resolve));
  const base=`http://127.0.0.1:${app.server.address().port}`;
  try {
    assert.equal((await fetch(base+'/api/state')).status,401);
    const page=await fetch(base);assert.equal(page.status,200);assert.match(await page.text(),/AiMe/);
    const cookie=page.headers.get('set-cookie').split(';')[0];
    assert.equal((await fetch(base+'/api/state',{headers:{cookie}})).status,200);
    assert.equal((await fetch(base+'/api/memories',{method:'POST',headers:{cookie,'Content-Type':'application/json',Origin:'https://untrusted.example'},body:JSON.stringify({content:'Injected memory'})})).status,403);
    const post=await fetch(base+'/api/memories',{method:'POST',headers:{cookie,'Content-Type':'application/json',Origin:base},body:JSON.stringify({content:'A real memory'})});
    assert.equal(post.status,201);assert.equal(store.memories()[0].content,'A real memory');
    assert.equal((await fetch(base+'/api/tasks',{method:'POST',headers:{cookie,'Content-Type':'application/json',Origin:base},body:JSON.stringify({title:'Bad provider',role:'coding',provider:'unknown'})})).status,400);
  } finally {await new Promise(resolve=>app.server.close(resolve));store.close();}
});

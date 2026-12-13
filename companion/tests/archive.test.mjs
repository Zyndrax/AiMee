import {test} from 'node:test';
import assert from 'node:assert/strict';
import {ArchiveStore} from '../server/archive-store.mjs';
import {importChannel,AIMEE,GUILD} from '../server/archive-discord.mjs';
import {DiscordAPI} from '../server/discord-api.mjs';

const message=(id,author=AIMEE)=>({id:String(id),channel_id:'channel',author:{id:author},content:'message '+id,timestamp:'2026-12-13T12:00:00.000Z',attachments:[]});
test('archive stores only Aimee, deduplicates, and catches new messages',async()=>{
  const store=new ArchiveStore(':memory:');let response=[message(3),message(2,'someone-else'),message(1)];
  const api={get:async()=>response};
  await importChannel(api,store,{id:'channel'});assert.equal(store.count(),2);assert.equal(store.progress('channel').complete,true);
  response=[message(5),message(4,'someone-else'),message(3)];
  await importChannel(api,store,{id:'channel'});assert.equal(store.count(),3);assert.equal(store.progress('channel').newest,'5');
  assert.equal(store.db.prepare('SELECT DISTINCT author_id FROM archive_messages').all()[0].author_id,AIMEE);
  assert.equal(store.db.prepare('SELECT DISTINCT guild_id FROM archive_messages').all()[0].guild_id,GUILD);store.close();
});
test('archive resumes after an interrupted full page without duplicating records',async()=>{
  const store=new ArchiveStore(':memory:');const page=Array.from({length:100},(_,i)=>message(200-i));let calls=0;
  const api={get:async()=>{if(++calls===1)return page;throw new Error('interrupted');}};
  await assert.rejects(importChannel(api,store,{id:'channel'}));assert.equal(store.count(),100);assert.equal(store.progress('channel').before,'101');
  const resumed={get:async(path,query)=>{assert.equal(query.before,'101');return [message(100)];}};
  await importChannel(resumed,store,{id:'channel'});assert.equal(store.count(),101);assert.equal(store.progress('channel').complete,true);store.close();
});
test('Discord client retries rate limits without exposing bot credentials',async()=>{
  let count=0;let waited=0;
  const api=new DiscordAPI('not-a-real-token',{fetcher:async(url,options)=>{assert.equal(options.headers.Authorization,'Bot not-a-real-token');return ++count===1?{status:429,json:async()=>({retry_after:.2})}:{ok:true,status:200,headers:new Headers(),json:async()=>({ok:true})};},wait:async duration=>{waited=duration;}});
  assert.deepEqual(await api.get('/users/@me'),{ok:true});assert.equal(waited,200);
});

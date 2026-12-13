import {test} from 'node:test';
import assert from 'node:assert/strict';
import {Store} from '../server/store.mjs';
import {SupabaseSync} from '../server/supabase-sync.mjs';

test('cloud outages retain the local outbox and later acknowledge only successful writes',async()=>{
  const store=new Store(':memory:');store.remember('Small steps, clear design.');let online=false;const requests=[];
  const sync=new SupabaseSync(store,{SUPABASE_URL:'https://example.supabase.co',SUPABASE_PUBLISHABLE_KEY:'public',SUPABASE_DEVICE_TOKEN:'private-device'},async(url,options)=>{
    if(!online)throw new Error('offline');const body=JSON.parse(options.body);requests.push(body);assert.equal(body.p_token,'private-device');
    return {ok:true,json:async()=>String(url).endsWith('push')?body.p_operations.length:[]};
  });
  await sync.sync();assert.equal(sync.status.connected,false);assert.ok(sync.status.pending>0);assert.equal(store.memories().length,1);
  online=true;await sync.sync();assert.equal(sync.status.connected,true);assert.equal(sync.status.pending,0);assert.ok(requests[0].p_operations.some(x=>x.payload.content==='Small steps, clear design.'));store.close();
});
test('remote deletions propagate and remote tasks never execute as local work',()=>{
  const store=new Store(':memory:');store.applyRemote({kind:'memory',record_id:'m',payload:{content:'Cloud memory',created:new Date().toISOString()}});assert.equal(store.memories().length,1);
  store.applyRemote({kind:'memory',record_id:'m',deleted:true,payload:{}});assert.equal(store.memories().length,0);
  store.applyRemote({kind:'task',record_id:'t',payload:{id:'t',status:'queued',deviceId:'other-device'}});assert.equal(store.tasks()[0].remote,true);assert.equal(store.db.prepare('SELECT COUNT(*) AS n FROM sync_outbox').get().n,0);store.close();
});

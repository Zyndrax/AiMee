export class SupabaseSync {
  constructor(store,env=process.env,fetcher=fetch) {
    this.store=store;this.env=env;this.fetcher=fetcher;this.busy=false;
    this.status={configured:!!(env.SUPABASE_URL&&env.SUPABASE_PUBLISHABLE_KEY&&env.SUPABASE_DEVICE_TOKEN),connected:false,pending:0,lastSync:null,error:null};
  }
  async rpc(name,body) {
    const response=await this.fetcher(this.env.SUPABASE_URL.replace(/\/$/,'')+'/rest/v1/rpc/'+name,{method:'POST',headers:{apikey:this.env.SUPABASE_PUBLISHABLE_KEY,'Content-Type':'application/json'},body:JSON.stringify({p_token:this.env.SUPABASE_DEVICE_TOKEN,...body}),signal:AbortSignal.timeout(20_000)});
    if(!response.ok)throw new Error(`Supabase returned HTTP ${response.status}.`);return response.json();
  }
  async sync() {
    if(!this.status.configured || this.busy)return;this.busy=true;
    try {
      if(!this.store.setting('_supabase_seeded',false)) {
        for(const m of this.store.memories())this.store.change('memory',m.id,m);
        for(const w of this.store.workflows())this.store.change('workflow',w.id,w);
        for(const m of this.store.messages(1000))this.store.change('message',m.id,m);
        for(const t of this.store.tasks())this.store.change('task',t.id,t);
        this.store.set('_supabase_seeded',true);
      }
      const pending=this.store.db.prepare('SELECT * FROM sync_outbox ORDER BY seq LIMIT 200').all();
      if(pending.length) {
        const count=await this.rpc('aimee_core_push',{p_operations:pending.map(p=>({kind:p.kind,record_id:p.record_id,payload:JSON.parse(p.payload),deleted:!!p.deleted}))});
        if(count!==pending.length)throw new Error('Supabase did not acknowledge the complete batch.');
        const remove=this.store.db.prepare('DELETE FROM sync_outbox WHERE seq=?');for(const item of pending)remove.run(item.seq);
      }
      const rows=await this.rpc('aimee_core_pull',{p_since:this.store.setting('_supabase_cursor','1970-01-01T00:00:00Z')});
      if(!Array.isArray(rows))throw new Error('Invalid Supabase sync response.');
      for(const row of rows)this.store.applyRemote(row);
      if(rows.length)this.store.set('_supabase_cursor',rows.at(-1).updated_at);
      this.status.connected=true;this.status.error=null;this.status.lastSync=new Date().toISOString();
    }catch{this.status.connected=false;this.status.error='Cloud sync paused. Local changes are saved and will retry.';}
    finally{this.status.pending=this.store.db.prepare('SELECT COUNT(*) AS n FROM sync_outbox').get().n;this.busy=false;}
  }
  start(){this.sync();this.timer=setInterval(()=>this.sync(),10_000);this.timer.unref();}
  stop(){clearInterval(this.timer);}
}

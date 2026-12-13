import { DatabaseSync } from 'node:sqlite';
import { mkdirSync } from 'node:fs';
import { dirname } from 'node:path';
import { randomUUID } from 'node:crypto';

export class Store {
  constructor(path = 'data/aimee.sqlite') {
    if (path !== ':memory:') mkdirSync(dirname(path), { recursive: true });
    this.db = new DatabaseSync(path);
    this.db.exec(`PRAGMA journal_mode=WAL; PRAGMA busy_timeout=5000;
      CREATE TABLE IF NOT EXISTS messages(id TEXT PRIMARY KEY,role TEXT,content TEXT,created TEXT);
      CREATE TABLE IF NOT EXISTS memories(id TEXT PRIMARY KEY,content TEXT,created TEXT);
      CREATE TABLE IF NOT EXISTS tasks(id TEXT PRIMARY KEY,payload TEXT);
      CREATE TABLE IF NOT EXISTS workflows(id TEXT PRIMARY KEY,payload TEXT);
      CREATE TABLE IF NOT EXISTS sync_outbox(seq INTEGER PRIMARY KEY AUTOINCREMENT,kind TEXT,record_id TEXT,payload TEXT,deleted INTEGER);
      CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY,value TEXT);`);
    this.deviceId=this.setting('_deviceId',null) || randomUUID();this.set('_deviceId',this.deviceId);
  }
  change(kind,id,payload,deleted=false) {if(!this.applyingRemote)this.db.prepare('INSERT INTO sync_outbox(kind,record_id,payload,deleted) VALUES (?,?,?,?)').run(kind,id,JSON.stringify(payload),deleted?1:0);}
  atomic(fn) {this.db.exec('BEGIN IMMEDIATE');try{const result=fn();this.db.exec('COMMIT');return result;}catch(error){this.db.exec('ROLLBACK');throw error;}}
  messages(limit = 60) { return this.db.prepare('SELECT * FROM (SELECT rowid,* FROM messages ORDER BY rowid DESC LIMIT ?) ORDER BY rowid').all(limit); }
  message(role, content) {return this.atomic(()=>{const m = { id: randomUUID(), role, content, created: new Date().toISOString() }; this.db.prepare('INSERT INTO messages VALUES (?,?,?,?)').run(m.id, role, content, m.created);this.change('message',m.id,m); return m;});}
  clearMessages() {return this.atomic(()=>{for(const m of this.db.prepare('SELECT id FROM messages').all())this.change('message',m.id,{},true);this.db.exec('DELETE FROM messages');});}
  memories() { return this.db.prepare('SELECT * FROM memories ORDER BY rowid DESC').all(); }
  remember(content) {return this.atomic(()=>{const m = {id:randomUUID(), content, created:new Date().toISOString()}; this.db.prepare('INSERT INTO memories VALUES (?,?,?)').run(m.id, content, m.created);this.change('memory',m.id,m); return m;});}
  forget(id) {return this.atomic(()=>{this.db.prepare('DELETE FROM memories WHERE id=?').run(id);this.change('memory',id,{},true);});}
  tasks() { return this.db.prepare('SELECT payload FROM tasks ORDER BY rowid DESC LIMIT 200').all().map(x => JSON.parse(x.payload)); }
  task(task) {return this.atomic(()=>{task.deviceId ||= this.deviceId; this.db.prepare('INSERT INTO tasks VALUES (?,?) ON CONFLICT(id) DO UPDATE SET payload=excluded.payload').run(task.id, JSON.stringify(task));this.change('task',task.id,task);});}
  workflows() { return this.db.prepare('SELECT payload FROM workflows ORDER BY rowid DESC LIMIT 50').all().map(x=>JSON.parse(x.payload)); }
  workflow(workflow) {return this.atomic(()=>{this.db.prepare('INSERT INTO workflows VALUES (?,?) ON CONFLICT(id) DO UPDATE SET payload=excluded.payload').run(workflow.id,JSON.stringify(workflow));this.change('workflow',workflow.id,workflow);});}
  deleteWorkflow(id) {return this.atomic(()=>{this.db.prepare('DELETE FROM workflows WHERE id=?').run(id);this.change('workflow',id,{},true);});}
  setting(key, fallback) { const row = this.db.prepare('SELECT value FROM settings WHERE key=?').get(key); return row ? JSON.parse(row.value) : fallback; }
  set(key, value) { this.db.prepare('INSERT INTO settings VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value').run(key, JSON.stringify(value)); }
  applyRemote(row) {
    const pending=this.db.prepare('SELECT 1 FROM sync_outbox WHERE kind=? AND record_id=? LIMIT 1').get(row.kind,row.record_id);if(pending)return;
    const p=row.payload;this.applyingRemote=true;
    try {
      if(row.kind==='memory') {if(row.deleted)this.forget(row.record_id);else if(typeof p.content==='string')this.db.prepare('INSERT INTO memories VALUES (?,?,?) ON CONFLICT(id) DO UPDATE SET content=excluded.content').run(row.record_id,p.content,p.created);}
      if(row.kind==='workflow') {if(row.deleted)this.deleteWorkflow(row.record_id);else this.workflow({...p,id:row.record_id});}
      if(row.kind==='task') {if(row.deleted)this.db.prepare('DELETE FROM tasks WHERE id=?').run(row.record_id);else this.task({...p,id:row.record_id,remote:p.deviceId!==this.deviceId});}
      if(row.kind==='message') {if(row.deleted)this.db.prepare('DELETE FROM messages WHERE id=?').run(row.record_id);else if(['user','assistant'].includes(p.role)&&typeof p.content==='string')this.db.prepare('INSERT INTO messages VALUES (?,?,?,?) ON CONFLICT(id) DO UPDATE SET content=excluded.content').run(row.record_id,p.role,p.content,p.created);}
    }finally{this.applyingRemote=false;}
  }
  close() { this.db.close(); }
}

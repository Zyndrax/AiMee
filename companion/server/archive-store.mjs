import {DatabaseSync} from 'node:sqlite';
import {mkdirSync} from 'node:fs';
import {dirname} from 'node:path';

export class ArchiveStore {
  constructor(path='data/aimee-discord.sqlite') {
    if(path!==':memory:')mkdirSync(dirname(path),{recursive:true});this.db=new DatabaseSync(path);
    this.db.exec(`PRAGMA journal_mode=WAL; PRAGMA busy_timeout=5000;
      CREATE TABLE IF NOT EXISTS archive_messages(id TEXT PRIMARY KEY,guild_id TEXT,channel_id TEXT,author_id TEXT,content TEXT,timestamp TEXT,edited_timestamp TEXT,attachments TEXT);
      CREATE TABLE IF NOT EXISTS channel_progress(id TEXT PRIMARY KEY,payload TEXT);`);
  }
  save(message,guildId,targetId) {
    if(message.author?.id!==targetId)return false;
    this.db.prepare('INSERT INTO archive_messages VALUES (?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET content=excluded.content,edited_timestamp=excluded.edited_timestamp,attachments=excluded.attachments').run(message.id,guildId,message.channel_id,targetId,message.content || '',message.timestamp,message.edited_timestamp || null,JSON.stringify((message.attachments || []).map(({id,filename,url,content_type,size})=>({id,filename,url,content_type,size}))));return true;
  }
  progress(id){const row=this.db.prepare('SELECT payload FROM channel_progress WHERE id=?').get(id);return row?JSON.parse(row.payload):null;}
  checkpoint(id,value){this.db.prepare('INSERT INTO channel_progress VALUES (?,?) ON CONFLICT(id) DO UPDATE SET payload=excluded.payload').run(id,JSON.stringify(value));}
  count(){return this.db.prepare('SELECT COUNT(*) AS count FROM archive_messages').get().count;}
  recent(limit=12){return this.db.prepare('SELECT id,channel_id,content,timestamp FROM archive_messages ORDER BY timestamp DESC LIMIT ?').all(limit);}
  close(){this.db.close();}
}

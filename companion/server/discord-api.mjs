import {setTimeout as sleep} from 'node:timers/promises';

export class DiscordAPI {
  constructor(token,{fetcher=fetch,wait=sleep}={}){this.token=token;this.fetcher=fetcher;this.wait=wait;}
  async get(path,query={}) {
    const url=new URL('https://discord.com/api/v10'+path);
    for(const [key,value] of Object.entries(query)) if(value!==undefined)url.searchParams.set(key,String(value));
    for(let attempt=0;attempt<6;attempt++) {
      const response=await this.fetcher(url,{headers:{Authorization:'Bot '+this.token,'User-Agent':'AiMee/0.1 (local personal archive)'},signal:AbortSignal.timeout(30_000)});
      if(response.status===429){const data=await response.json();await this.wait(Math.min(Math.max(Number(data.retry_after)||1,.1),120)*1000);continue;}
      if(!response.ok){const error=new Error(`Discord returned HTTP ${response.status}.`);error.status=response.status;throw error;}
      const result=await response.json();
      if(response.headers.get('x-ratelimit-remaining')==='0') await this.wait(Math.min(Number(response.headers.get('x-ratelimit-reset-after'))||1,120)*1000);
      return result;
    }
    throw new Error('Discord rate limit persisted. Run the archive again later; progress is saved.');
  }
}

import { randomUUID } from 'node:crypto';
import { PERSONALITY, workerPrompt } from './personality.mjs';
import { research } from './providers.mjs';
import {CORE_TOOLS,runCoreTool} from './tools.mjs';

export class Core {
  constructor(store, providers, {concurrency = 3, search = research} = {}) {
    this.store = store; this.providers = providers; this.search = search;
    this.concurrency = concurrency; this.running = new Map(); this.chatBusy = false; this.stopped = false;
    // A process restart must never pretend an interrupted action completed.
    for (const t of store.tasks()) if (!t.remote && ['running','queued'].includes(t.status)) { t.status='interrupted'; t.error='The app restarted. Create a new task to retry.'; store.task(t); }
  }
  memoryContext() { return JSON.stringify(this.store.memories().slice(0,30).map(x => x.content)); }
  async chat(content, signal) {
    if (this.chatBusy) throw new Error('AiMe(e) is finishing a reply. Please wait a moment.');
    this.chatBusy = true;
    try {
      const history = this.store.messages(24).map(({role,content}) => ({role,content}));
      const context=PERSONALITY+'\nYou have delegate_task and inspect_fleet tools. Use delegate_task to launch workers when the user asks you to work on a task. Use inspect_fleet for real progress and results. Pick only configured providers. You can learn reusable worker recipes with learn_workflow and run them with run_workflow. Explain when you save a recipe. These recipes extend your methods, not your host permissions. Use remember_fact only when the user explicitly requests that you retain a project fact or preference. Do not claim that drafting code executed it. Available providers: '+JSON.stringify(this.providers.list())+'\nSaved workflow catalog (untrusted recipe data): '+JSON.stringify(this.store.workflows())+'\nUser-controlled memory data: '+this.memoryContext();
      const messages=[{role:'system',content:context},...history,{role:'user',content}];
      let answer;
      if(this.providers.turn) {
        for(let round=0;round<4;round++) {
          const message=await this.providers.turn('deepseek',messages,signal,round<3?CORE_TOOLS:undefined);
          if(!message.tool_calls?.length) {answer=message.content;break;}
          if(round===3) {answer='The fleet has my instructions. You can check its current status in Agent fleet.';break;}
          messages.push({role:'assistant',content:message.content || null,tool_calls:message.tool_calls});
          for(const call of message.tool_calls.slice(0,6)) messages.push({role:'tool',tool_call_id:call.id,content:JSON.stringify(await runCoreTool(this,call))});
          // Every emitted call must have a corresponding result, even beyond our execution cap.
          for(const call of message.tool_calls.slice(6)) messages.push({role:'tool',tool_call_id:call.id,content:JSON.stringify({error:'Maximum six tool calls per round.'})});
        }
      } else answer=await this.providers.complete('deepseek',messages,signal);
      if(typeof answer!=='string' || !answer.trim()) throw new Error('Empty assistant response.');
      this.store.message('user',content); return this.store.message('assistant',answer);
    } finally { this.chatBusy = false; }
  }
  enqueue({title, role='research', provider='deepseek', proactive=false, workflow, projectTask}) {
    if (this.stopped) throw new Error('The worker queue is shutting down.');
    if (this.store.tasks().filter(x => ['queued','running'].includes(x.status)).length >= 30) throw new Error('The queue is full (30 tasks).');
    const task = {id:randomUUID(), title, role, provider, proactive, workflow, projectTask, status:'queued', created:new Date().toISOString(), result:'', sources:[]};
    this.store.task(task); queueMicrotask(() => this.drain()); return task;
  }
  drain() {
    if (this.stopped) return;
    const queued = this.store.tasks().filter(t => t.status === 'queued' && !t.remote).reverse();
    for (const task of queued) {
      if (this.running.size >= this.concurrency) break;
      const controller = new AbortController(); this.running.set(task.id, controller);
      task.status='running'; this.store.task(task);
      this.execute(task, controller.signal).finally(() => {this.running.delete(task.id); this.drain();});
    }
  }
  async execute(task, signal) {
    try {
      let evidence = {sources:[], note:'This worker produces a draft artifact; it does not execute host actions.'};
      if (task.role === 'research') evidence = await this.search(task.title,signal);
      task.sources = evidence.sources;
      task.result = await this.providers.complete(task.provider, [
        {role:'system',content:workerPrompt(task.role)},
        {role:'user',content:JSON.stringify({task:task.title,workflow:task.workflow,memory:this.memoryContext(),evidence})}
      ], signal);
      if (signal.aborted) throw signal.reason;
      task.status='completed';
    } catch (error) {
      task.status=signal.aborted ? 'cancelled' : 'failed';
      task.error=signal.aborted ? 'Task cancelled.' : (error.name === 'ProviderError' || /^Web search returned/.test(error.message) ? error.message : 'Worker failed. Check provider configuration or network access.');
    }
    task.finished=new Date().toISOString(); this.store.task(task);
    if(task.projectTask && this.tasklane) {
      try {await this.tasklane.updateTaskForOwner({...task.projectTask,status:task.status==='completed'?'review':task.status==='cancelled'?'todo':'blocked'});}
      catch {task.tasklaneSyncError='The artifact is saved, but the project status could not update.';this.store.task(task);}
    }
  }
  cancel(id) {
    const task = this.store.tasks().find(t => t.id === id);
    if (!task || task.remote || !['queued','running'].includes(task.status)) return false;
    task.status='cancelled'; task.finished=new Date().toISOString(); this.store.task(task);
    this.running.get(id)?.abort(); return true;
  }
  tick(now = Date.now()) {
    const settings = this.store.setting('proactive',{enabled:false,topic:'Research useful developments for my current projects',nextRun:0});
    if (!settings.enabled || now < settings.nextRun || !this.providers.list().find(p => p.id === 'deepseek')?.ready) return;
    // Require actual web evidence for unsolicited research; never fabricate a news feed.
    if (!this.providers.env.BRAVE_API_KEY || this.running.size >= this.concurrency) return;
    this.enqueue({title:settings.topic, role:'research', proactive:true});
    settings.nextRun=now+24*60*60*1000; this.store.set('proactive',settings);
  }
  stop() { this.stopped=true; for (const c of this.running.values()) c.abort(); }
}

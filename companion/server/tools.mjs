import {randomUUID} from 'node:crypto';

export const CORE_TOOLS=[{
  type:'function',function:{name:'delegate_task',description:'Queue a background worker to produce an artifact when the user requests work. Workers research, write code drafts, plan, or propose extensions. They do not execute host actions.',parameters:{type:'object',properties:{title:{type:'string',description:'Self-contained task brief, maximum 2000 characters'},role:{type:'string',enum:['research','coding','planning','extension']},provider:{type:'string',enum:['deepseek','openai','ollama']}},required:['title','role','provider'],additionalProperties:false}}
},{
  type:'function',function:{name:'inspect_fleet',description:'Inspect actual task status, results and evidence before describing progress to the user.',parameters:{type:'object',properties:{},additionalProperties:false}}
},{
  type:'function',function:{name:'learn_workflow',description:'Save a reusable, declarative worker recipe when a new task needs a repeatable method. This extends the skill library without executing host code. Tell the user what was learned. Never store credentials.',parameters:{type:'object',properties:{name:{type:'string'},instructions:{type:'string'},role:{type:'string',enum:['research','coding','planning','extension']}},required:['name','instructions','role'],additionalProperties:false}}
},{
  type:'function',function:{name:'run_workflow',description:'Launch a task using a saved workflow from the current workflow catalog.',parameters:{type:'object',properties:{workflow_id:{type:'string'},task:{type:'string'},provider:{type:'string',enum:['deepseek','openai','ollama']}},required:['workflow_id','task','provider'],additionalProperties:false}}
},{
  type:'function',function:{name:'remember_fact',description:'Remember a stable project fact or preference the user explicitly asks you to retain. Never save secrets or inferred sensitive information. Tell the user what you remembered.',parameters:{type:'object',properties:{content:{type:'string'}},required:['content'],additionalProperties:false}}
},{
  type:'function',function:{name:'tasklane_projects',description:'Inspect real Tasklane projects and tasks in Aimee’s personal workspace.',parameters:{type:'object',properties:{},additionalProperties:false}}
},{
  type:'function',function:{name:'tasklane_create_project',description:'Create a real project in Aimee’s personal Tasklane workspace.',parameters:{type:'object',properties:{name:{type:'string'},description:{type:'string'}},required:['name'],additionalProperties:false}}
},{
  type:'function',function:{name:'tasklane_add_task',description:'Add a real planning task to an existing personal Tasklane project. Does not execute work.',parameters:{type:'object',properties:{project:{type:'string'},title:{type:'string'},description:{type:'string'}},required:['project','title'],additionalProperties:false}}
}];

export function runCoreTool(core,call) {
  try {
    const args=JSON.parse(call.function.arguments || '{}');
    if(call.function.name.startsWith('tasklane_')) {
      if(!core.tasklane)return {error:'Tasklane is not built or initialized.'};
      let action;
      if(call.function.name==='tasklane_projects')action=core.tasklane.overview();
      if(call.function.name==='tasklane_create_project' && typeof args.name==='string' && args.name.length<=80)action=core.tasklane.createProjectForOwner({name:args.name,description:typeof args.description==='string'?args.description.slice(0,1000):''});
      if(call.function.name==='tasklane_add_task' && typeof args.project==='string' && typeof args.title==='string' && args.title.length<=200)action=core.tasklane.createTaskForOwner({project:args.project,title:args.title,description:typeof args.description==='string'?args.description.slice(0,4000):''});
      return action?Promise.resolve(action).catch(()=>({error:'Tasklane could not complete that action. Check the project and task details.'})):{error:'Invalid Tasklane action.'};
    }
    if(call.function.name==='remember_fact') {
      if(typeof args.content!=='string' || !args.content.trim() || args.content.length>2000 || core.store.memories().length>=200) return {error:'Memory must be 1–2000 characters; maximum 200 memories.'};
      return core.store.remember(args.content.trim());
    }
    if(call.function.name==='learn_workflow') {
      if(typeof args.name!=='string' || !args.name.trim() || args.name.length>80 || typeof args.instructions!=='string' || !args.instructions.trim() || args.instructions.length>4000 || !['research','coding','planning','extension'].includes(args.role)) return {error:'Invalid workflow.'};
      const existing=core.store.workflows().find(x=>x.name.toLowerCase()===args.name.trim().toLowerCase());
      if(!existing && core.store.workflows().length>=50) return {error:'The workflow library is full (50 recipes).'};
      const workflow={id:existing?.id || randomUUID(),name:args.name.trim(),instructions:args.instructions.trim(),role:args.role,created:new Date().toISOString()};
      core.store.workflow(workflow);return workflow;
    }
    if(call.function.name==='run_workflow') {
      const workflow=core.store.workflows().find(x=>x.id===args.workflow_id);
      if(!workflow || typeof args.task!=='string' || !args.task.trim() || args.task.length>1500 || !core.providers.list().some(p=>p.id===args.provider && p.ready)) return {error:'Invalid workflow, task or provider.'};
      return core.enqueue({title:args.task.trim(),role:workflow.role,provider:args.provider,workflow});
    }
    if(call.function.name==='inspect_fleet') return core.store.tasks().slice(0,12).map(({id,title,status,result,error,sources})=>({id,title,status,result:result?.slice(0,5000),error,sources}));
    if(call.function.name==='delegate_task') {
      if(typeof args.title!=='string' || !args.title.trim() || args.title.length>2000 || !['research','coding','planning','extension'].includes(args.role) || !core.providers.list().some(p=>p.id===args.provider && p.ready)) return {error:'Invalid task brief or unconfigured provider.'};
      return core.enqueue({title:args.title.trim(),role:args.role,provider:args.provider});
    }
    return {error:'Unknown tool.'};
  }catch{return {error:'The tool could not run. Check arguments and queue capacity.'};}
}

const $ = selector => document.querySelector(selector);
let state, lastMessages='', lastTasks='', lastMemories='', lastWorkflows='', lastProjects='', lastConnections='', voice=false, posting=false;
const escapeHTML = value => String(value ?? '').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function toast(message) {$('#toast').textContent=message;$('#toast').classList.remove('hidden');clearTimeout(toast.timer);toast.timer=setTimeout(()=>$('#toast').classList.add('hidden'),6500);}
function view(name) {document.querySelectorAll('.view').forEach(el=>el.classList.toggle('hidden',el.id !== 'view-'+name));document.querySelectorAll('nav button').forEach(el=>el.classList.toggle('active',el.dataset.view === name));$('#page-label').textContent={home:'HOME',tasks:'AGENT FLEET',projects:'PROJECTS',memory:'MEMORY',connections:'CONNECTIONS',settings:'PERSONALITY & SETTINGS'}[name];window.scrollTo(0,0);}
async function api(path,body) {const response=await fetch('/api/'+path,body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});const result=await response.json();if(!response.ok) throw new Error(result.error || 'Request failed.');return result;}
function safeLink(url) {try {const u=new URL(url);return ['https:','http:'].includes(u.protocol)?escapeHTML(u.href):'#';}catch{return '#';}}
function render() {
  const ready=state.providers.find(x=>x.id==='deepseek')?.ready;
  $('#core-state').textContent=ready?'Personality core connected':'Core needs a key';
  $('.local-label').textContent=state.cloud?.connected?'◉  Supabase memory synced':state.cloud?.configured?'◉  Local cache · sync pending':'◉  Local workspace';
  $('#task-count').textContent=state.tasks.filter(t=>['queued','running'].includes(t.status)).length;
  const serialized=JSON.stringify(state.messages);
  if(lastMessages!==serialized) {
    lastMessages=serialized;
    $('#messages').innerHTML=state.messages.length?state.messages.map(m=>`<div class="message ${escapeHTML(m.role)}"><span class="message-label">${m.role==='assistant'?'AiMe(e)':'YOU'}</span>${escapeHTML(m.content)}</div>`).join(''):`<div class="welcome"><span class="mini-spark">✳</span><div><p>Hey, you. What are we making possible today?</p><small>${ready?'Bring me the half-formed idea. We can find the shape of it together.':'Connect DeepSeek in settings to start our conversation. Your fleet and shared notebook live here too.'}</small></div></div>`;
    $('#messages').scrollTop=$('#messages').scrollHeight;
  }
  $('#send-chat').disabled=posting || state.chatBusy;
  $('#send-chat').textContent=posting || state.chatBusy?'…':'↑';
  const tasks=JSON.stringify(state.tasks);
  if(tasks!==lastTasks) {
    const open=new Set([...document.querySelectorAll('.task-card details[open]')].map(x=>x.dataset.id));
    lastTasks=tasks;
    $('#task-list').innerHTML=state.tasks.length?state.tasks.map(t=>`<article class="task-card"><div class="task-meta"><span class="status-tag ${escapeHTML(t.status)}">${escapeHTML(t.status).toUpperCase()}</span><span>${escapeHTML(t.role)} · ${escapeHTML(t.provider)}${t.proactive?' · PROACTIVE':''}</span>${['running','queued'].includes(t.status)?`<button class="soft-button" data-cancel="${t.id}">Cancel</button>`:''}</div><details data-id="${t.id}" ${open.has(t.id)?'open':''}><summary>${escapeHTML(t.title)}</summary><div class="task-result">${escapeHTML(t.result || t.error || 'Your worker is on it. Results will appear here.')}</div>${t.sources.map(s=>`<a href="${safeLink(s.url)}" target="_blank" rel="noopener noreferrer">↗ ${escapeHTML(s.title)}</a>`).join('')}</details></article>`).join(''):'<div class="empty">A little room for your next big idea.<br>Create a task above. Results and sources will appear here.</div>';
  }
  const memories=JSON.stringify(state.memories);
  if(memories!==lastMemories) {lastMemories=memories;$('#memory-list').innerHTML=state.memories.length?state.memories.map(m=>`<article class="memory-card"><button class="icon-button" data-forget="${m.id}" aria-label="Forget this memory">×</button><span class="eyebrow">KEPT WITH CARE</span><p>${escapeHTML(m.content)}</p></article>`).join(''):'<div class="empty">No memories yet. Add a preference, a project detail, or something you want AiMe(e) to keep in mind.</div>';}
  const workflows=JSON.stringify(state.workflows || []);
  if(workflows!==lastWorkflows){lastWorkflows=workflows;$('#workflow-list').innerHTML=(state.workflows || []).length?state.workflows.map(w=>`<article class="task-card"><button class="soft-button" data-delete-workflow="${w.id}">Remove recipe</button><span class="eyebrow">${escapeHTML(w.role)} WORKFLOW</span><h3>${escapeHTML(w.name)}</h3><p class="task-result">${escapeHTML(w.instructions)}</p></article>`).join(''):'<div class="empty">No learned workflows yet. Try: “Learn a reusable workflow for turning an idea into a project plan.”</div>';}
  const connections=JSON.stringify([state.providers,state.connections]);
  if(connections!==lastConnections) {
    lastConnections=connections;lastMessages='';
    const selected=$('#task-provider').value;
    $('#task-provider').innerHTML=state.providers.map(p=>`<option value="${p.id}" ${p.ready?'':'disabled'}>${escapeHTML(p.name)}${p.ready?'':' · setup required'}</option>`).join('');
    if(state.providers.some(p=>p.id===selected && p.ready)) $('#task-provider').value=selected;
    else $('#task-provider').value=state.providers.find(p=>p.ready)?.id || '';
    $('#connections-list').innerHTML=[...state.providers.map(p=>({...p,detail:p.model})),...state.connections].map(p=>`<article class="connection"><span class="eyebrow">${p.ready?'CONFIGURED':'SETUP REQUIRED'}</span><h3>${escapeHTML(p.name)}</h3><small>${escapeHTML(p.detail)}</small><span class="status-tag">${p.ready?'Ready for requests':'Not connected'}</span></article>`).join('');
    $('#key-status').textContent=ready?'DeepSeek is configured. A live request will verify access.':'No DeepSeek key configured.';
  }
  if(document.activeElement!==$('#proactive-topic')) $('#proactive-topic').value=state.proactive.topic;
  if(document.activeElement!==$('#proactive-enabled')) $('#proactive-enabled').checked=state.proactive.enabled;
  $('#proactive-status').textContent=state.proactive.enabled?`Enabled · ${state.connections[0].ready?'one research task per 24 hours while this server runs.':'waiting for a Brave Search API key in .env.'}`:'Paused. You choose when curiosity gets to work.';
  $('#discord-status').textContent=state.discord?.connected?'Connected · shared personality core and task fleet.':state.discord?.connecting?'Connecting…':'Not connected. Enter a bot token above.';
  $('#archive-start').disabled=!!state.archive?.running;
  $('#archive-status').textContent=state.archive?.lastMessage || 'No import started.';
  const projects=JSON.stringify(state.tasklane);
  if(projects!==lastProjects){lastProjects=projects;const board=state.tasklane;const selected=$('#project-task-project').value;$('#project-task-project').innerHTML=board?.projects.map(p=>`<option value="${escapeHTML(p.name)}">${escapeHTML(p.name)}</option>`).join('') || '';if(board?.projects.some(p=>p.name===selected))$('#project-task-project').value=selected;
    $('#project-board').innerHTML=board?.projects.length?board.projects.map(p=>`<article class="panel"><span class="eyebrow">PERSONAL WORKSPACE · TASKLANE</span><h2>${escapeHTML(p.name)}</h2><p class="muted">${escapeHTML(p.description)}</p><div class="project-progress"><span>${p.stats.done} of ${p.stats.total} completed · ${p.stats.progress}%</span></div>${board.tasks.filter(t=>t.project_id===p.id).map(t=>`<div class="project-row"><div><small>#${t.number} · ${escapeHTML(t.status.replaceAll('_',' '))}</small><strong>${escapeHTML(t.title)}</strong></div><button class="soft-button" data-run-project-task="${t.number}">Send to fleet</button><select aria-label="Status for task ${t.number}" data-project-status="${t.number}">${['todo','in_progress','review','blocked','done'].map(s=>`<option value="${s}" ${s===t.status?'selected':''}>${escapeHTML(s.replaceAll('_',' '))}</option>`).join('')}</select></div>`).join('') || '<p class="muted">A blank page for your next idea.</p>'}</article>`).join(''):'<div class="empty">Create a project to give your ideas a home. Tasklane manages the board; your fleet does the drafting.</div>';
  }
}
async function refresh() {try {state=await api('state');render();}catch(error){if(!state) toast(error.message);}}
document.addEventListener('click',async event=>{
  const el=event.target.closest('button');if(!el) return;
  if(el.dataset.view || el.dataset.go) view(el.dataset.view || el.dataset.go);
  if(el.dataset.prompt){$('#chat-input').value=el.dataset.prompt;$('#chat-input').focus();}
  try {if(el.dataset.cancel){await api('cancel',{id:el.dataset.cancel});await refresh();}if(el.dataset.forget){await api('forget',{id:el.dataset.forget});await refresh();}if(el.dataset.deleteWorkflow){await api('delete-workflow',{id:el.dataset.deleteWorkflow});await refresh();}}catch(error){toast(error.message);}
  if(el.dataset.runProjectTask){try{const provider=state.providers.find(p=>p.ready)?.id;if(!provider){view('settings');toast('Connect a provider first.');return;}await api('tasklane/run',{number:Number(el.dataset.runProjectTask),role:$('#project-worker-role').value,provider});await refresh();toast('Worker started. Its artifact will move the project task to review.');}catch(error){toast(error.message);}}
});
$('#settings-shortcut').onclick=()=>view('settings');
$('#model-info').onclick=()=>view('connections');
$('#chat-form').onsubmit=async event=>{
  event.preventDefault();const input=$('#chat-input');const content=input.value.trim();if(!content || posting)return;
  if(!state?.providers.find(p=>p.id==='deepseek')?.ready){view('settings');toast('Connect DeepSeek to start a conversation.');return;}
  posting=true;render();
  try {const answer=await api('chat',{content});input.value='';await refresh();if(voice)await readAloud(answer.content);}catch(error){toast(error.message);}finally{posting=false;render();}
};
$('#chat-input').addEventListener('keydown',event=>{if(event.key==='Enter'&&!event.shiftKey&&!event.isComposing){event.preventDefault();$('#chat-form').requestSubmit();}});
for(const [id,endpoint] of [['task-form','tasks'],['memory-form','memories'],['key-form','key']]) $( '#'+id).onsubmit=async event=>{
  event.preventDefault();const form=event.currentTarget;const button=form.querySelector('button[type=submit],button.primary');button.disabled=true;
  try {await api(endpoint,Object.fromEntries(new FormData(form)));if(id==='task-form')form.elements.title.value='';else form.reset();await refresh();toast({tasks:'Your task is in the fleet.',memories:'Kept in our shared notebook.',key:'Session key connected. Try a message to verify access.'}[endpoint]);}catch(error){toast(error.message);}finally{button.disabled=false;}
};
$('#proactive-form').onsubmit=async event=>{event.preventDefault();try{await api('proactive',{enabled:$('#proactive-enabled').checked,topic:$('#proactive-topic').value});await refresh();toast('Research preferences saved.');}catch(error){toast(error.message);}};
$('#discord-form').onsubmit=async event=>{event.preventDefault();const form=event.currentTarget;const button=form.querySelector('button');button.disabled=true;try{await api('discord/connect',{token:form.elements.token.value});form.reset();await refresh();toast('AiMee is connected to Discord.');}catch(error){toast(error.message);}finally{button.disabled=false;}};
$('#archive-start').onclick=async()=>{try{await api('discord/archive',{});await refresh();toast('Import started. Progress appears here.');}catch(error){toast(error.message);}};
for(const [id,path] of [['project-form','tasklane/project'],['project-task-form','tasklane/task']])$('#'+id).onsubmit=async event=>{event.preventDefault();const form=event.currentTarget;try{await api(path,Object.fromEntries(new FormData(form)));form.reset();await refresh();toast(id==='project-form'?'Project created.':'Task added.');}catch(error){toast(error.message);}};
document.addEventListener('change',async event=>{if(!event.target.dataset.projectStatus)return;try{await api('tasklane/status',{number:Number(event.target.dataset.projectStatus),status:event.target.value});await refresh();}catch(error){toast(error.message);}});
$('#register-tasklane').onclick=async()=>{try{const result=await api('tasklane/register',{});toast(`Synced ${result.commands} Tasklane commands to your Discord server.`);}catch(error){toast(error.message);}};
for(const id of ['model-upload','runtime-upload'])$('#'+id).onchange=async event=>{const file=event.target.files[0];if(!file)return;try{toast('Importing local assets…');const response=await fetch('/api/assets/import',{method:'POST',headers:{'Content-Type':'application/octet-stream','X-Asset-Type':id==='model-upload'?'model':'runtime'},body:file});const result=await response.json();if(!response.ok)throw new Error(result.error);location.reload();}catch(error){toast(error.message);}};
$('#clear-chat').onclick=async()=>{try {await api('clear-chat',{});await refresh();}catch(error){toast(error.message);}};
let currentAudio;
async function readAloud(content){
  const speaking=value=>document.dispatchEvent(new CustomEvent('aimee-speaking',{detail:value}));
  if(state.speech?.provider==='elevenlabs'){
    const response=await fetch('/api/speech',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({content:content.slice(0,1200)})});if(!response.ok){const result=await response.json();throw new Error(result.error);}
    currentAudio?.pause();const url=URL.createObjectURL(await response.blob());currentAudio=new Audio(url);currentAudio.onplay=()=>speaking(true);currentAudio.onended=currentAudio.onerror=currentAudio.onpause=()=>{speaking(false);URL.revokeObjectURL(url);};await currentAudio.play();return;
  }
  if('speechSynthesis' in window){speechSynthesis.cancel();const utterance=new SpeechSynthesisUtterance(content);utterance.onstart=()=>speaking(true);utterance.onend=utterance.onerror=()=>speaking(false);speechSynthesis.speak(utterance);}
}
$('#voice-toggle').onclick=()=>{if(state.speech?.provider!=='elevenlabs'&&!('speechSynthesis'in window)){toast('Speech playback is unavailable in this browser.');return;}voice=!voice;$('#voice-toggle').setAttribute('aria-pressed',String(voice));$('#voice-toggle').textContent=voice?'◖ Reading replies aloud':'◖ Read replies aloud';if(!voice){if('speechSynthesis'in window)speechSynthesis.cancel();currentAudio?.pause();}};
const Recognition=window.SpeechRecognition || window.webkitSpeechRecognition;
$('#mic').onclick=()=>{if(!Recognition){toast('Dictation is unavailable in this browser. You can type your message below.');return;}const recognition=new Recognition();recognition.lang=navigator.language;recognition.onresult=e=>{$('#chat-input').value=e.results[0][0].transcript;};recognition.onerror=()=>toast('Dictation could not start. Check microphone permission.');recognition.start();toast('Listening. Browser dictation may use its own online speech service.');};
$('#date-label').textContent=new Date().toLocaleDateString(undefined,{weekday:'long',month:'long',day:'numeric'}).toUpperCase()+' / YOUR SPACE TO BEGIN';
refresh();setInterval(refresh,2500);

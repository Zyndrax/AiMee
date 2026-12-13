export class ProviderError extends Error {}

export class Providers {
  constructor(env = process.env, fetcher = fetch) {
    this.env = env; this.fetcher = fetcher; this.sessionKey = '';
  }
  list() {
    return [
      { id:'deepseek', name:'DeepSeek', model:this.env.DEEPSEEK_MODEL || 'deepseek-flash', ready:!!(this.sessionKey || this.env.DEEPSEEK_API_KEY) },
      { id:'openai', name:'OpenAI', model:this.env.OPENAI_MODEL || 'gpt-4.1-mini', ready:!!this.env.OPENAI_API_KEY },
      { id:'ollama', name:'Ollama · local', model:this.env.OLLAMA_MODEL || 'llama3.2', ready:this.env.OLLAMA_ENABLED === 'true' }
    ];
  }
  async complete(id, messages, signal) {
    const message = await this.turn(id,messages,signal);
    if (typeof message.content !== 'string' || !message.content.trim()) throw new ProviderError('The provider returned an empty response.');
    return message.content;
  }
  async turn(id, messages, signal, tools) {
    const provider = this.list().find(x => x.id === id);
    if (!provider?.ready) throw new ProviderError(`${provider?.name || id} is not configured. Add its API key or enable the local provider.`);
    const url = {deepseek:'https://api.deepseek.com/chat/completions', openai:'https://api.openai.com/v1/chat/completions', ollama:'http://127.0.0.1:11434/v1/chat/completions'}[id];
    const key = {deepseek:this.sessionKey || this.env.DEEPSEEK_API_KEY, openai:this.env.OPENAI_API_KEY, ollama:'local'}[id];
    const timeout = AbortSignal.timeout(120_000);
    const body={model:provider.model, messages, max_tokens:4000, stream:false};
    if(id === 'deepseek') body.thinking={type:'disabled'};
    if(tools?.length) body.tools=tools;
    const response = await this.fetcher(url, {method:'POST', headers:{'Content-Type':'application/json', Authorization:`Bearer ${key}`}, body:JSON.stringify(body), signal:signal ? AbortSignal.any([signal, timeout]) : timeout});
    if (!response.ok) throw new ProviderError(`${provider.name} returned HTTP ${response.status}. Check your key, account balance, and model setting.`);
    const data = await response.json();
    const message = data.choices?.[0]?.message;
    if (!message || (!message.content?.trim() && !message.tool_calls?.length)) throw new ProviderError('The provider returned an empty response.');
    return message;
  }
}

export async function research(query, signal, env = process.env, fetcher = fetch) {
  if (!env.BRAVE_API_KEY) return { sources:[], note:'Web search is not configured. This is a model-only draft, not live research.' };
  const url = new URL('https://api.search.brave.com/res/v1/web/search');
  url.searchParams.set('q', query); url.searchParams.set('count','5');
  const response = await fetcher(url, {headers:{'X-Subscription-Token':env.BRAVE_API_KEY}, signal:AbortSignal.any([signal || new AbortController().signal, AbortSignal.timeout(20_000)])});
  if (!response.ok) throw new Error(`Web search returned HTTP ${response.status}.`);
  const data = await response.json();
  return {sources:(data.web?.results || []).slice(0,5).map(x => ({title:x.title,url:x.url,description:x.description})),note:'Search snippets retrieved; source pages have not been independently inspected.'};
}

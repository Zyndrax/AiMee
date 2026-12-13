"""One-shot coding consultation. Reads a key from stdin, never saves it."""
import json
import pathlib
import sys
import urllib.request
import urllib.error

prompt = '''Act as a senior coding collaborator for AiMe(e), a cross-platform AI companion. We are building a dependency-light Node 24 local server with SQLite persistence, a browser dashboard, a DeepSeek personality core, bounded concurrent multi-provider workers, proactive research schedules, and later Discord text/voice, Live2D, Tauri desktop/Android. Provide a concise design critique, a JavaScript concurrency queue implementation with cancellation via AbortController, and a distinctive personality system prompt: warm, witty, candid, playful, never clingy, truthful about capabilities. Self-extension must generate proposals for isolated testing, not execute arbitrary model output in the host. Return Markdown. No credentials or external actions.'''
key = sys.stdin.readline().strip()
request = urllib.request.Request('https://api.deepseek.com/chat/completions', data=json.dumps({'model':'deepseek-flash','messages':[{'role':'user','content':prompt}], 'thinking':{'type':'disabled'}, 'max_tokens':4000}).encode(), headers={'Content-Type':'application/json','Authorization':'Bearer '+key})
try:
    with urllib.request.urlopen(request, timeout=90) as response:
        result = json.load(response)
    content = result['choices'][0]['message']['content']
    if not content or not content.strip():
        raise ValueError('Empty response')
    pathlib.Path('docs').mkdir(exist_ok=True)
    pathlib.Path('docs/deepseek-consultation.md').write_text(content, encoding='utf-8')
    print('DeepSeek coding consultation saved to docs/deepseek-consultation.md')
except urllib.error.HTTPError as error:
    print(f'DeepSeek request failed with HTTP {error.code}; no credentials logged.')
    sys.exit(1)
except Exception as error:
    print(f'DeepSeek request failed: {type(error).__name__}; no credentials logged.')
    sys.exit(1)

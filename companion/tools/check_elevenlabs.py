"""Configure ElevenLabs locally and verify access without printing credentials."""
import sys,json,pathlib,urllib.request,urllib.error
key=sys.stdin.readline().strip()
path=pathlib.Path('.env')
lines=[line for line in (path.read_text() if path.exists() else '').splitlines() if not line.startswith(('ELEVENLABS_API_KEY=','ELEVENLABS_VOICE_ID='))]
lines+=['ELEVENLABS_API_KEY='+key,'ELEVENLABS_VOICE_ID=vKLe0YHNYbVhk6y9v3QX']
path.write_text('\n'.join(lines)+'\n')
try:
 request=urllib.request.Request('https://api.elevenlabs.io/v1/voices/vKLe0YHNYbVhk6y9v3QX',headers={'xi-api-key':key})
 with urllib.request.urlopen(request,timeout=30) as response:voice=json.load(response)
 print(json.dumps({'voice_id':voice.get('voice_id'),'name':voice.get('name'),'configured':True,'verified':True}))
except urllib.error.HTTPError as error:
 try:
  detail=json.load(error).get('detail',{})
  status=detail.get('status') if isinstance(detail,dict) else str(detail)[:120]
 except:status='unknown'
 print(json.dumps({'configured':True,'verified':False,'http_status':error.code,'status':status}))
except Exception as error:print(json.dumps({'configured':True,'verified':False,'error':type(error).__name__}))

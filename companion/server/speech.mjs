export function wavFromPCM(pcm,{rate=48000,channels=2}={}) {
  const header=Buffer.alloc(44);header.write('RIFF',0);header.writeUInt32LE(36+pcm.length,4);header.write('WAVEfmt ',8);header.writeUInt32LE(16,16);header.writeUInt16LE(1,20);header.writeUInt16LE(channels,22);header.writeUInt32LE(rate,24);header.writeUInt32LE(rate*channels*2,28);header.writeUInt16LE(channels*2,32);header.writeUInt16LE(16,34);header.write('data',36);header.writeUInt32LE(pcm.length,40);return Buffer.concat([header,pcm]);
}
export function toDiscordPCM(mono,sourceRate=24000) {
  if(mono.length%2 || !Number.isFinite(sourceRate) || sourceRate<8000 || sourceRate>96000)throw new Error('Invalid PCM format.');
  const samples=mono.length/2;const frames=Math.floor(samples*48000/sourceRate);const out=Buffer.alloc(frames*4);
  for(let frame=0;frame<frames;frame++) {
    const at=frame*sourceRate/48000;const first=Math.min(Math.floor(at),samples-1),second=Math.min(first+1,samples-1);
    const value=Math.round(mono.readInt16LE(first*2)*(1-(at-first))+mono.readInt16LE(second*2)*(at-first));
    out.writeInt16LE(value,frame*4);out.writeInt16LE(value,frame*4+2);
  }
  return out;
}
export class Speech {
  constructor(env=process.env){this.env=env;}
  get eleven(){return !!this.env.ELEVENLABS_API_KEY;}
  get ready(){return this.eleven || (this.env.VOICE_ENABLED==='true' && !!this.env.STT_BASE_URL && !!this.env.TTS_BASE_URL);}
  async transcribe(pcm) {
    if(this.eleven){const form=new FormData();form.set('file',new Blob([wavFromPCM(pcm)],{type:'audio/wav'}),'voice.wav');form.set('model_id',this.env.ELEVENLABS_STT_MODEL || 'scribe_v2');const response=await fetch('https://api.elevenlabs.io/v1/speech-to-text',{method:'POST',headers:{'xi-api-key':this.env.ELEVENLABS_API_KEY},body:form,signal:AbortSignal.timeout(60_000)});if(!response.ok)throw new Error('ElevenLabs transcription failed.');const data=await response.json();if(typeof data.text!=='string')throw new Error('Invalid transcript.');return data.text.slice(0,6000);}
    const form=new FormData();form.set('file',new Blob([wavFromPCM(pcm)],{type:'audio/wav'}),'voice.wav');form.set('model',this.env.STT_MODEL || 'whisper-1');
    const response=await fetch(this.env.STT_BASE_URL.replace(/\/$/,'')+'/audio/transcriptions',{method:'POST',headers:this.env.SPEECH_API_KEY?{Authorization:'Bearer '+this.env.SPEECH_API_KEY}:{},body:form,signal:AbortSignal.timeout(60_000)});
    if(!response.ok)throw new Error('Speech recognition request failed.');const data=await response.json();if(typeof data.text!=='string')throw new Error('Invalid transcript.');return data.text.slice(0,6000);
  }
  async synthesize(text) {
    if(this.eleven){const pcm=await this.elevenSpeech(text,'pcm_24000');return toDiscordPCM(pcm,24000);}
    const response=await fetch(this.env.TTS_BASE_URL.replace(/\/$/,'')+'/audio/speech',{method:'POST',headers:{'Content-Type':'application/json',...(this.env.SPEECH_API_KEY?{Authorization:'Bearer '+this.env.SPEECH_API_KEY}:{})},body:JSON.stringify({model:this.env.TTS_MODEL || 'kokoro',voice:this.env.TTS_VOICE || 'af_heart',input:text.slice(0,700),response_format:'pcm'}),signal:AbortSignal.timeout(60_000)});
    if(!response.ok)throw new Error('Speech synthesis request failed.');const data=Buffer.from(await response.arrayBuffer());
    if(data.length>8_000_000)throw new Error('Speech result is too large.');return toDiscordPCM(data,Number(this.env.TTS_PCM_RATE || 24000));
  }
  async elevenSpeech(text,format='mp3_44100_128') {
    const voice=this.env.ELEVENLABS_VOICE_ID || 'vKLe0YHNYbVhk6y9v3QX';
    const response=await fetch(`https://api.elevenlabs.io/v1/text-to-speech/${encodeURIComponent(voice)}?output_format=${format}`,{method:'POST',headers:{'xi-api-key':this.env.ELEVENLABS_API_KEY,'Content-Type':'application/json'},body:JSON.stringify({text:text.slice(0,1200),model_id:this.env.ELEVENLABS_TTS_MODEL || 'eleven_flash_v2_5',voice_settings:{stability:.42,similarity_boost:.75,use_speaker_boost:true}}),signal:AbortSignal.timeout(60_000)});
    if(!response.ok)throw new Error(`ElevenLabs speech returned HTTP ${response.status}.`);const result=Buffer.from(await response.arrayBuffer());if(result.length>8_000_000)throw new Error('Speech output is too large.');return result;
  }
}

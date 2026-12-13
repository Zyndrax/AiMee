import {test} from 'node:test';
import assert from 'node:assert/strict';
import {wavFromPCM,toDiscordPCM} from '../server/speech.mjs';
import {runCoreTool} from '../server/tools.mjs';
import {Core} from '../server/core.mjs';
import {Store} from '../server/store.mjs';

test('voice WAV header describes real PCM bytes and sample format',()=>{
  const pcm=Buffer.alloc(1920);const wav=wavFromPCM(pcm);
  assert.equal(wav.toString('ascii',0,4),'RIFF');assert.equal(wav.toString('ascii',8,12),'WAVE');assert.equal(wav.readUInt32LE(24),48000);assert.equal(wav.readUInt16LE(22),2);assert.equal(wav.readUInt32LE(40),1920);assert.equal(wav.length,1964);
});
test('local mono TTS is resampled to Discord 48k stereo',()=>{
  const mono=Buffer.alloc(4);mono.writeInt16LE(1000,0);mono.writeInt16LE(2000,2);
  const output=toDiscordPCM(mono,24000);assert.equal(output.length,16);
  assert.equal(output.readInt16LE(0),1000);assert.equal(output.readInt16LE(2),1000);assert.equal(output.readInt16LE(4),1500);assert.equal(output.readInt16LE(8),2000);
  assert.throws(()=>toDiscordPCM(mono,0));
});
test('learned workflows persist and launch an actual worker with their recipe',async()=>{
  const store=new Store(':memory:');let captured;
  const core=new Core(store,{env:{},list:()=>[{id:'deepseek',ready:true}],complete:async(id,messages)=>{captured=messages;return 'Draft';}});
  const call=(name,args)=>runCoreTool(core,{function:{name,arguments:JSON.stringify(args)}});
  const workflow=call('learn_workflow',{name:'Idea to plan',instructions:'List constraints, milestones and first action.',role:'planning'});
  assert.equal(store.workflows().length,1);
  call('run_workflow',{workflow_id:workflow.id,task:'Make a companion',provider:'deepseek'});
  await new Promise(resolve=>setTimeout(resolve,20));assert.match(captured[1].content,/List constraints/);assert.equal(store.tasks()[0].status,'completed');core.stop();store.close();
});

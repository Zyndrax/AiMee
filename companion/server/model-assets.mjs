import {unzipSync} from 'fflate';
import {mkdir,writeFile} from 'node:fs/promises';
import {resolve,sep} from 'node:path';

export async function importAssets(bytes,kind) {
  if(!['model','runtime'].includes(kind))throw new Error('Choose a model ZIP or an official SDK ZIP.');
  let expanded=0;
  const files=unzipSync(new Uint8Array(bytes),{filter:entry=>{
    if(kind==='runtime')return entry.name.endsWith('/live2dcubismcore.min.js') && entry.originalSize<2_000_000;
    if(entry.name.split('/').some(p=>p==='..') || entry.name.startsWith('/') || entry.name.includes(':'))throw new Error('Unsafe ZIP path.');
    if(!/\.(json|png|moc3|pdf)$/i.test(entry.name))return false;
    expanded+=entry.originalSize;if(expanded>250_000_000 || entry.originalSize>64_000_000)throw new Error('Model archive is too large.');return true;
  }});
  if(kind==='runtime') {
    const name=Object.keys(files).find(p=>p.endsWith('/live2dcubismcore.min.js'));
    if(!name)throw new Error('No Cubism Core runtime found in this SDK ZIP.');
    await mkdir('data/runtime',{recursive:true});await writeFile('data/runtime/live2dcubismcore.min.js',files[name]);return {ok:true,type:'runtime'};
  }
  const manifestName=Object.keys(files).find(p=>p.endsWith('.model3.json'));
  if(!manifestName)throw new Error('No Live2D .model3.json found.');
  const prefix=manifestName.slice(0,manifestName.lastIndexOf('/')+1),root=resolve('data/models/mk6');
  const manifest=JSON.parse(new TextDecoder().decode(files[manifestName]));
  if(!Array.isArray(manifest.HitAreas))manifest.HitAreas=[];
  if(!manifest.FileReferences?.Moc || !Array.isArray(manifest.FileReferences.Textures))throw new Error('Invalid model manifest.');
  for(const name of [manifest.FileReferences.Moc,...manifest.FileReferences.Textures])if(!files[prefix+name])throw new Error('A model asset is missing.');
  await mkdir(root,{recursive:true});
  for(const [name,data] of Object.entries(files)) {
    if(!name.startsWith(prefix))continue;const relative=name.slice(prefix.length),target=resolve(root,relative);
    if(!target.startsWith(root+sep))throw new Error('Unsafe asset path.');await mkdir(resolve(target,'..'),{recursive:true});await writeFile(target,data);
  }
  const relativeNames=Object.keys(files).filter(p=>p.startsWith(prefix)).map(p=>p.slice(prefix.length));
  manifest.FileReferences.Expressions=relativeNames.filter(p=>p.endsWith('.exp3.json')).map(File=>({Name:File.split('/').at(-1).replace('.exp3.json',''),File}));
  if(relativeNames.includes('Motions/idle.motion3.json'))manifest.FileReferences.Motions={...manifest.FileReferences.Motions,Idle:[{File:'Motions/idle.motion3.json'}]};
  if(relativeNames.includes('Mk6.cdi3.json')) {
    const ids=JSON.parse(new TextDecoder().decode(files[prefix+'Mk6.cdi3.json'])).Parameters.map(p=>p.Id);
    manifest.Groups=[{Target:'Parameter',Name:'EyeBlink',Ids:ids.filter(id=>['ParamEyeLOpen','ParamEyeROpen'].includes(id))},{Target:'Parameter',Name:'LipSync',Ids:ids.filter(id=>id==='ParamMouthOpenY')}];
  }
  await writeFile(resolve(root,'AiMee.model3.json'),JSON.stringify(manifest,null,2));return {ok:true,type:'model'};
}

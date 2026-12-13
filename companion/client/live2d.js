import {Application,Ticker,Assets} from 'pixi.js';
import 'pixi.js/unsafe-eval'; // CSP-safe polyfills: avoid runtime code generation.
import {applyRenderOrderCompatibility} from './cubism-compat.js';

async function mount() {
  const canvas=document.querySelector('#live2d-canvas');
  const stage=document.querySelector('.companion-art');
  if(!canvas || !stage) return;
  const status=document.querySelector('#model-status');
  try {
    const runtime=document.createElement('script');runtime.src='/runtime/live2dcubismcore.min.js';
    await new Promise((resolve,reject)=>{runtime.onload=resolve;runtime.onerror=reject;document.head.append(runtime);});
    const {Live2DModel,cubism5Ready,Cubism5ModelSettings}=await import('@naari3/pixi-live2d-display');
    Live2DModel.registerTicker(Ticker);
    const app=new Application();
    await app.init({canvas,backgroundAlpha:0,antialias:true,resolution:Math.min(devicePixelRatio,2),autoDensity:true,resizeTo:stage,preference:'webgl'});
    Assets.setPreferences({preferWorkers:false,preferCreateImageBitmap:false});
    const modelUrl='/model/AiMee.model3.json?v='+Date.now();
    status.textContent='Initializing the character engine…';
    await Promise.race([cubism5Ready(),new Promise((resolve,reject)=>setTimeout(()=>reject(new Error('Cubism initialization timed out.')),10000))]);
    const settings=await (await fetch(modelUrl)).json();settings.url=new URL(modelUrl,location.href).href;
    const parsedSettings=new Cubism5ModelSettings(settings);
    if(!settings.FileReferences.Pose)parsedSettings.pose=undefined;
    if(!settings.Layout)parsedSettings.layout={};
    const model=await new Promise((resolve,reject)=>{
      const timer=setTimeout(()=>reject(new Error('Model loading timed out.')),30000);
      const loading=Live2DModel.fromSync(parsedSettings,{autoHitTest:false,autoFocus:false,onLoad:()=>{clearTimeout(timer);resolve(loading);},onError:error=>{clearTimeout(timer);reject(error);}});
      loading.on('settingsJSONLoaded',()=>{status.textContent='Loading character data…';});
      loading.on('settingsLoaded',()=>{status.textContent='Loading character model…';});
      loading.on('modelLoaded',()=>{status.textContent='Loading character textures…';});
      loading.on('textureLoaded',()=>{status.textContent='Preparing your companion…';});
    });
    // Cubism 5.3 moved render orders from Drawables to Model. The renderer's
    // framework still uses the earlier accessor; bridge old-format models only.
    const frameworkModel=model.internalModel.coreModel;
    applyRenderOrderCompatibility(frameworkModel);
    model.setRenderer(app.renderer);app.stage.addChild(model);model.anchor.set(.5,.5);
    let minX=Infinity,minY=Infinity,maxX=-Infinity,maxY=-Infinity;
    for(let i=0;i<frameworkModel.getDrawableCount();i++){
      if(frameworkModel.getDrawableOpacity(i)<.01)continue;
      const vertices=model.internalModel.getDrawableVertices(i);
      for(let j=0;j<vertices.length;j+=2){minX=Math.min(minX,vertices[j]);maxX=Math.max(maxX,vertices[j]);minY=Math.min(minY,vertices[j+1]);maxY=Math.max(maxY,vertices[j+1]);}
    }
    const bounds=Number.isFinite(minX)&&maxX>minX&&maxY>minY?{x:minX,y:minY,width:maxX-minX,height:maxY-minY}:{x:0,y:0,width:model.internalModel.width,height:model.internalModel.height};
    model.pivot.set(bounds.x+bounds.width/2,bounds.y);
    const fit=()=>{const width=stage.clientWidth,height=stage.clientHeight;app.renderer.resize(width,height);const scale=Math.min(width*.9/bounds.width,height*1.9/bounds.height);model.scale.set(scale);model.position.set(width/2,height*.04);};
    fit();new ResizeObserver(fit).observe(stage);
    stage.classList.add('model-ready');status.textContent='Mk6 by 0x4682B4 · local Live2D model';
    const select=document.querySelector('#model-expression');
    for(const expression of settings.FileReferences.Expressions || []){const option=document.createElement('option');option.value=expression.Name;option.textContent=expression.Name;select.append(option);}
    select.hidden=false;select.onchange=()=>{if(select.value)model.expression(select.value);else model.internalModel.motionManager.expressionManager?.resetExpression();};
    stage.addEventListener('pointermove',event=>{const rect=stage.getBoundingClientRect();model.focus(event.clientX-rect.left,event.clientY-rect.top);});
    document.addEventListener('aimee-speaking',event=>{
      const speaking=event.detail;
      if(speaking) model.expression('Happy');
      window.clearInterval(mount.lips);
      if(speaking) mount.lips=window.setInterval(()=>{model.internalModel.coreModel.setParameterValueById('ParamMouthOpenY',.15+Math.random()*.5);},90);
      else model.internalModel.coreModel.setParameterValueById('ParamMouthOpenY',0);
    });
  }catch(error){stage.classList.add('model-preview');status.textContent='Mk6 by 0x4682B4 · static preview · runtime setup required';console.warn('Live2D initialization failed:',error?.message || 'runtime unavailable');}
}
mount();

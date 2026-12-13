const {app,BrowserWindow,shell}=require('electron');
const path=require('node:path');
const fs=require('node:fs');
let runtime,window;
app.setName('AiMee');
app.whenReady().then(async()=>{
  const source=path.resolve(__dirname,'..');
  const runtimeDirectory=app.isPackaged?path.join(app.getPath('userData'),'runtime'):source;
  fs.mkdirSync(runtimeDirectory,{recursive:true});process.chdir(runtimeDirectory);
  const envFile=path.join(runtimeDirectory,'.env');if(fs.existsSync(envFile))process.loadEnvFile(envFile);
  let origin;
  try {const response=await fetch('http://127.0.0.1:4317/',{signal:AbortSignal.timeout(700)});if((await response.text()).includes('<title>AiMe(e)'))origin='http://127.0.0.1:4317';}catch{}
  if(!origin){runtime=(await import('../server/index.mjs')).createApp();await new Promise(resolve=>runtime.server.listen(0,'127.0.0.1',resolve));origin=`http://127.0.0.1:${runtime.server.address().port}`;}
  window=new BrowserWindow({width:1360,height:940,minWidth:390,minHeight:600,backgroundColor:'#f5f3ec',title:'AiMee',autoHideMenuBar:true,webPreferences:{nodeIntegration:false,contextIsolation:true,sandbox:true}});
  window.webContents.setWindowOpenHandler(({url})=>{if(/^https?:\/\//.test(url))shell.openExternal(url);return {action:'deny'};});
  window.webContents.on('will-navigate',(event,url)=>{if(new URL(url).origin!==origin)event.preventDefault();});
  await window.loadURL(origin);
});
app.on('window-all-closed',()=>app.quit());
app.on('before-quit',()=>{runtime?.core.stop();runtime?.server.close();});

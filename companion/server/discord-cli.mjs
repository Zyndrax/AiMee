import {Store} from './store.mjs';
import {Providers} from './providers.mjs';
import {Core} from './core.mjs';
import {startDiscord} from './discord-bot.mjs';

const store=new Store();const core=new Core(store,new Providers());
try {
  const bot=await startDiscord(core);console.log('AiMee Discord text and configured voice interface connected.');
  process.on('SIGINT',()=>{bot.stop();core.stop();process.exit(0);});
}catch{console.error('Discord could not connect. Set the bot token locally and enable Message Content Intent.');core.stop();store.close();process.exitCode=1;}

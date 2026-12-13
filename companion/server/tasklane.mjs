import {readFile,writeFile,mkdir} from 'node:fs/promises';
import {randomBytes} from 'node:crypto';

export async function initializeTasklane(core) {
  try {
    const engine=await import('../integrations/tasklane/dist/aimee.js');
    await mkdir('data',{recursive:true});let secrets;
    try {secrets=JSON.parse(await readFile('data/tasklane-secrets.json','utf8'));}
    catch {secrets={encryptionKey:randomBytes(32).toString('base64')};await writeFile('data/tasklane-secrets.json',JSON.stringify(secrets),{mode:0o600});}
    engine.initialize({databasePath:'data/tasklane.sqlite',encryptionKey:secrets.encryptionKey,complete:messages=>core.providers.complete('deepseek',messages)});
    core.tasklane=engine;return engine;
  }catch{console.warn('Tasklane is not built. Run npm run tasklane:setup to enable projects.');return null;}
}

import {test} from 'node:test';
import assert from 'node:assert/strict';
import {randomBytes} from 'node:crypto';

test('embedded Tasklane shares its project services with the companion',async t=>{
  let engine;try{engine=await import('../integrations/tasklane/dist/aimee.js');}catch{return t.skip('Build Tasklane first.');}
  engine.initialize({databasePath:':memory:',encryptionKey:randomBytes(32).toString('base64'),complete:async()=> 'A plan'});
  await engine.createProjectForOwner({name:'Companion build',description:'A real project'});
  const {task}=await engine.createTaskForOwner({project:'Companion build',title:'Wire the companion'});
  assert.equal(task.number,1);await engine.updateTaskForOwner({number:1,status:'review'});
  const overview=await engine.overview();assert.equal(overview.tasks[0].status,'review');assert.equal(overview.projects[0].stats.total,1);
  await assert.rejects(engine.overview('discord'),/Connect/);
});

import {test} from 'node:test';
import assert from 'node:assert/strict';
import {applyRenderOrderCompatibility} from '../client/cubism-compat.js';
test('new Cubism Core render orders remain live through the older framework accessor',()=>{
  let orders=new Int32Array([1,0]);const raw={drawables:{},offscreens:{count:0},getRenderOrders:()=>orders};
  const model={getModel:()=>raw};applyRenderOrderCompatibility(model);assert.deepEqual([...model.getDrawableRenderOrders()],[1,0]);orders=new Int32Array([0,1]);assert.deepEqual([...model.getDrawableRenderOrders()],[0,1]);
});
test('legacy render order access stays intact; unsupported offscreens fail explicitly',()=>{
  const get=()=>[0];const legacy={getModel:()=>({drawables:{renderOrders:[0]}}),getDrawableRenderOrders:get};applyRenderOrderCompatibility(legacy);assert.equal(legacy.getDrawableRenderOrders,get);
  assert.throws(()=>applyRenderOrderCompatibility({getModel:()=>({drawables:{},offscreens:{count:1},getRenderOrders:()=>[0]})}),/offscreen/);
});

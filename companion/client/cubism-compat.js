export function applyRenderOrderCompatibility(frameworkModel) {
  const raw=frameworkModel.getModel();
  if(!raw.drawables.renderOrders && typeof raw.getRenderOrders==='function'){
    if(raw.offscreens?.count>0)throw new Error('This renderer does not support Cubism offscreen objects yet.');
    frameworkModel.getDrawableRenderOrders=()=>raw.getRenderOrders();
  }
}

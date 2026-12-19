import {mock} from './mock';
export const MOCK=import.meta.env.VITE_MOCK==='true';
const base=(import.meta.env.VITE_API_URL||'http://localhost:8000').replace(/\/$/,'');
async function request(path,body){
  const r=await fetch(base+path,body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  if(!r.ok)throw Error(`${r.status}: ${await r.text()}`);
  return r.json();
}
export const api=MOCK?{
  ...mock,
  chaos:async()=>{throw Error('Live backend required for attacks (VITE_MOCK=false)');},
  rotateKeys:async()=>{throw Error('Live backend required for key rotation');},
}:{
  state:()=>request('/api/state'),
  send:b=>request('/api/send',b),
  toggle:b=>request('/api/toggle-link',b),
  chaos:b=>request('/api/chaos',b),
  rotateKeys:(target)=>request(target?`/api/rotate-keys?target=${encodeURIComponent(target)}`:'/api/rotate-keys',{}),
  reset:()=>request('/api/reset',{}),
  policy:b=>request('/api/policy',b),
  subscribe(fn,onStatus){
    let ws,timer,closed=false;
    function connect(){
      ws=new WebSocket(base.replace(/^http/,'ws')+'/ws');
      ws.onopen=()=>{onStatus?.(true);api.state().then(data=>fn({type:'state',data})).catch(()=>{});};
      ws.onmessage=e=>{try{fn(JSON.parse(e.data));}catch{}};
      ws.onclose=()=>{onStatus?.(false);if(!closed)timer=setTimeout(connect,1500);};
      ws.onerror=()=>ws.close();
    }
    connect();
    return()=>{closed=true;clearTimeout(timer);ws?.close();};
  },
};

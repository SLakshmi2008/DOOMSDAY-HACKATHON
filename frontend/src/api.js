import {mock} from './mock';
const params=new URLSearchParams(typeof window!=='undefined'?window.location.search:'');
const modeParam=params.get('mode');
export const MOCK=modeParam?modeParam==='mock':import.meta.env.VITE_MOCK==='true';
const defaultBase=(typeof window!=='undefined'&&window.location.origin&&window.location.origin.startsWith('http')&&!window.location.port?.startsWith('517'))
  ?window.location.origin
  :(import.meta.env.VITE_API_URL||'http://localhost:8000');
export const API_BASE=(params.get('api')||defaultBase).replace(/\/$/,'');
async function request(path,body){
  const r=await fetch(API_BASE+path,body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  if(!r.ok)throw Error(`${r.status}: ${await r.text()}`);
  return r.json();
}
export const api=MOCK?{
  ...mock,
  chaos:async()=>{throw Error('Live backend required for attacks (switch to Live mode)');},
  rotateKeys:async()=>{throw Error('Live backend required for key rotation');},
  benchmark:async()=>{throw Error('Live backend required for benchmark');},
}:{
  state:()=>request('/api/state'),
  send:b=>request('/api/send',b),
  toggle:b=>request('/api/toggle-link',b),
  chaos:b=>request('/api/chaos',b),
  rotateKeys:(target)=>request(target?`/api/rotate-keys?target=${encodeURIComponent(target)}`:'/api/rotate-keys',{}),
  benchmark:(trials=250)=>request(`/api/benchmark?trials=${trials}`),
  twistBlackout:(scenario,adapt=true)=>request('/api/twist/blackout',{scenario,adapt}),
  twistCompare:(scenario)=>request('/api/twist/compare',{scenario}),
  twistRecover:(target)=>request('/api/twist/recover',target?{target}:{}),
  reset:()=>request('/api/reset',{}),
  policy:b=>request('/api/policy',b),
  subscribe(fn,onStatus){
    let ws,timer,closed=false;
    function connect(){
      ws=new WebSocket(API_BASE.replace(/^http/,'ws')+'/ws');
      ws.onopen=()=>{onStatus?.(true);api.state().then(data=>fn({type:'state',data})).catch(()=>{});};
      ws.onmessage=e=>{try{fn(JSON.parse(e.data));}catch{}};
      ws.onclose=()=>{onStatus?.(false);if(!closed)timer=setTimeout(connect,1500);};
      ws.onerror=()=>ws.close();
    }
    connect();
    return()=>{closed=true;clearTimeout(timer);ws?.close();};
  },
};

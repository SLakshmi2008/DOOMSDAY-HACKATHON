import React,{useEffect,useState,useRef} from 'react';
import {createRoot} from 'react-dom/client';
import {api,API_BASE,MOCK} from './api';
import './style.css';

const route=m=>{if(Array.isArray(m.path))return m.path;try{return JSON.parse(m.path_json||'[]')}catch{return []}};
const time=t=>t==null?'—':new Date(typeof t==='number'?t*1000:t).toLocaleTimeString();

function Badge({value}){
  return <span className={'badge '+String(value).toLowerCase()}>{value}{value==='DELIVERED'?' ✓':''}</span>;
}

function SecurityBadge({m}){
  if(m.replay_detected) return <span className="badge replay">REPLAY BLOCKED 🚫</span>;
  if(m.status==='BLOCKED' || m.signature_valid===false) return <span className="badge tampered">BLOCKED 🚫</span>;
  if(m.integrity_verified && m.crypto_real) return <span className="badge verified">VERIFIED + SHA-256 ✓</span>;
  if(m.signature_valid===true && m.crypto_real) return <span className="badge verified">VERIFIED ✓</span>;
  return null;
}

function ConnectionSettings(){
  const [url,setUrl]=useState(API_BASE);
  const [mode,setMode]=useState(MOCK?'mock':'live');
  const [err,setErr]=useState('');
  function apply(e){
    e.preventDefault();
    try{
      const parsed=new URL(url.trim());
      if(!['http:','https:'].includes(parsed.protocol))throw Error('Use http:// or https://');
      const next=new URL(window.location.href);
      next.searchParams.set('mode',mode);
      next.searchParams.set('api',parsed.href.replace(/\/$/,''));
      window.location.href=next.href;
    }catch(ex){setErr(ex.message);}
  }
  return (
    <details className="panel config">
      <summary>Connection settings · {MOCK?'Standalone mock mode':`Live backend (${API_BASE})`}</summary>
      <form onSubmit={apply} className="config-row">
        <label>Mode
          <select value={mode} onChange={e=>setMode(e.target.value)}>
            <option value="live">Live Python backend</option>
            <option value="mock">Offline mock (no backend)</option>
          </select>
        </label>
        <label>Backend URL
          <input type="url" value={url} onChange={e=>setUrl(e.target.value)} required/>
        </label>
        <button type="submit">Apply / reload</button>
      </form>
      {err && <p role="alert" className="alert">{err}</p>}
    </details>
  );
}

function Message({m}){
  return (
    <article className="message">
      <div className="flex flex-wrap gap-2 items-center">
        <Badge value={m.priority}/>
        <Badge value={m.status}/>
        <SecurityBadge m={m}/>
      </div>
      <p className="mt-2 break-words">{m.text}</p>
      <small>{m.src} → {m.dst} · {route(m).join(' → ')||'Awaiting route'}</small>
      <small>
        ACK: {time(m.ack_at)} · Retries: {m.retries??0}
        {m.confidence!=null?` · AI ${(m.confidence*100).toFixed(0)}%`:''}
        {m.key_version?` · Key v${m.key_version}`:''}
      </small>
      {(m.ciphertext_preview || m.nonce) && (
        <details className="crypto-details">
          <summary>Inspect Encrypted Packet ({m.crypto_real?'Real Crypto':'Simulated'})</summary>
          <div className="crypto-mono">Mode: {m.encryption_mode||'—'}</div>
          <div className="crypto-mono">Ciphertext: {m.ciphertext_preview||'—'}</div>
          {m.signature_preview && <div className="crypto-mono">Ed25519 Sig: {m.signature_preview}</div>}
          <div className="crypto-mono">Nonce: {m.nonce||'—'} · SigValid: {String(m.signature_valid)} · Replay: {String(Boolean(m.replay_detected))}</div>
          {m.integrity_sha256 && <div className="crypto-mono" style={{color:'#6ee7b7'}}>SHA-256 Seal: {m.integrity_sha256} ({m.integrity_verified?'OK':'FAIL'})</div>}
          {m.verify_error && <div className="crypto-mono" style={{color:'#fda4af'}}>Reason: {m.verify_error}</div>}
        </details>
      )}
    </article>
  );
}

function Map({s,toggle,pulse,busy}){
  const nodes=s.nodes, lookup=Object.fromEntries(nodes.map(n=>[n.id,n]));
  const xs=nodes.map(n=>n.x),ys=nodes.map(n=>n.y);
  const box=nodes.length?[Math.min(...xs)-55,Math.min(...ys)-55,Math.max(...xs)-Math.min(...xs)+110,Math.max(...ys)-Math.min(...ys)+110].join(' '):'0 0 650 400';
  const points=pulse?.path.map(id=>lookup[id]).filter(Boolean)||[];
  const action=(type,n)=>!busy&&toggle(type,n);
  const colorOf=n=>n.quarantined?'#f87171':n.status==='DEGRADED'?'#fbbf24':n.online?'#34d399':'#6b7280';

  return (
    <svg viewBox={box} className="w-full network" aria-label="Interactive network topology">
      {s.edges.map(e=>{
        const a=lookup[e.from],b=lookup[e.to];
        if(!a||!b)return null;
        const active=e.online&&a.online&&b.online&&!a.quarantined&&!b.quarantined;
        return (
          <g key={e.id} role="button" tabIndex={0} aria-label={`${e.online?'Cut':'Restore'} link ${e.id}`} onClick={()=>action('edge',e)} onKeyDown={ev=>{if(ev.key==='Enter'||ev.key===' '){ev.preventDefault();action('edge',e)}}}>
            <title>{e.id}: {e.latency_ms} ms — click to toggle</title>
            <line x1={a.x} y1={a.y} x2={b.x} y2={b.y} stroke={active?'#377b72':'#49505d'} strokeWidth="3" strokeDasharray={active?'none':'6 5'}/>
            <line x1={a.x} y1={a.y} x2={b.x} y2={b.y} stroke="transparent" strokeWidth="18"/>
          </g>
        );
      })}
      {points.length>1&&(
        <g key={pulse.key} pointerEvents="none">
          <polyline points={points.map(n=>`${n.x},${n.y}`).join(' ')} fill="none" stroke="#a78bfa" strokeWidth="4"/>
          <circle r="6" fill="#e9d5ff">
            <animateMotion dur="1.4s" fill="freeze" path={points.map((n,i)=>`${i?'L':'M'}${n.x},${n.y}`).join(' ')}/>
          </circle>
        </g>
      )}
      {nodes.map(n=>{
        const c=colorOf(n);
        return (
          <g key={n.id} role="button" tabIndex={0} aria-label={`${n.online?'Cut':'Restore'} ${n.id}`} onClick={()=>action('node',n)} onKeyDown={e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();action('node',n)}}}>
            <title>{n.label} — {n.quarantined?'Quarantined':n.online?'Online':'Offline'}{n.quarantine_reason?` (${n.quarantine_reason})`:''}</title>
            <circle cx={n.x} cy={n.y} r="24" fill="#111827" stroke={c} strokeWidth="3"/>
            <circle cx={n.x} cy={n.y} r="7" fill={c}/>
            <text x={n.x} y={n.y+39} textAnchor="middle" fill="#e5e7eb" fontSize="13">{n.id}</text>
          </g>
        );
      })}
    </svg>
  );
}

function App(){
  const [s,setS]=useState(null);
  const [src,setSrc]=useState('E-616');
  const [dst,setDst]=useState('E-838');
  const [target,setTarget]=useState('R-2');
  const [lossPct,setLossPct]=useState(0);
  const [text,setText]=useState('');
  const [busy,setBusy]=useState(false);
  const [error,setError]=useState('');
  const [connected,setConnected]=useState(MOCK);
  const [pulse,setPulse]=useState(null);
  const [notice,setNotice]=useState('');
  const [bench,setBench]=useState(null);
  const [twistScenario,setTwistScenario]=useState('partial');
  const [twistAdapt,setTwistAdapt]=useState(true);
  const [compare,setCompare]=useState(null);

  const seen=useRef(new Set());
  const pulseQueue=useRef([]);
  const animating=useRef(false);
  const timer=useRef();
  const noticeTimer=useRef();
  const initialized=useRef(false);

  // Queued packet pulse animation (merged from Teammate 2's latest upload!)
  function animate(m){
    if(m.status!=='DELIVERED'||seen.current.has(m.id))return;
    const p=route(m);
    if(p.length<2)return;
    seen.current.add(m.id);
    pulseQueue.current.push({key:m.id,path:p});
    if(animating.current)return;
    animating.current=true;
    function next(){
      const item=pulseQueue.current.shift();
      if(!item){setPulse(null);animating.current=false;return;}
      setPulse(item);
      timer.current=setTimeout(next,1500);
    }
    next();
  }

  function snapshot(data){
    if(!data?.nodes)return;
    if(initialized.current)data.messages?.forEach(animate);
    else{
      data.messages?.filter(m=>m.status==='DELIVERED').forEach(m=>seen.current.add(m.id));
      initialized.current=true;
    }
    if(data.policy?.global_packet_loss!=null){
      setLossPct(Math.round(data.policy.global_packet_loss*100));
    }
    setS(data);
  }
  function notify(msg){
    setNotice(msg);
    clearTimeout(noticeTimer.current);
    noticeTimer.current=setTimeout(()=>setNotice(''),5000);
  }

  useEffect(()=>{
    let active=true;
    api.state().then(d=>active&&snapshot(d)).catch(e=>active&&setError(e.message));
    const stop=api.subscribe(e=>{
      if(!active)return;
      if(e.type==='state')snapshot(e.data);
      if(e.type==='message'){
        animate(e.data);
        setS(old=>old?{
          ...old,
          messages:[e.data,...(old.messages||[]).filter(m=>m.id!==e.data.id)],
          queue:[...(old.queue||[]).filter(m=>m.id!==e.data.id),...(e.data.status==='QUEUED'?[e.data]:[])]
        }:old);
      }
      if(e.type==='flush')notify(`${e.data.count} queued message(s) delivered in priority order!`);
      if(e.type==='alert')notify(`SECURITY: ${e.data.attack} on ${e.data.node_or_link} → ${e.data.action} (${(e.data.confidence*100).toFixed(0)}%)`);
    },setConnected);
    return()=>{active=false;stop();clearTimeout(timer.current);clearTimeout(noticeTimer.current);};
  },[]);

  async function run(fn){
    if(busy)return;
    setBusy(true);setError('');
    try{await fn();}catch(e){setError(e.message);}finally{setBusy(false);}
  }
  const refresh=async()=>snapshot(await api.state());
  const toggle=(type,n)=>run(async()=>{
    const r=await api.toggle({target_type:type,target_id:n.id,online:!n.online});
    snapshot(r.state);
    if(r.flushed_count)notify(`${r.flushed_count} queued message(s) delivered`);
  });
  const send=e=>{
    e.preventDefault();
    if(!text.trim()||src===dst)return;
    run(async()=>{
      const r=await api.send({src,dst,text:text.trim()});
      animate({...r.message,path:r.path||route(r.message)});
      setText('');
      await refresh();
    });
  };
  const triggerAttack=action=>run(async()=>{
    const r=await api.chaos({action,target});
    const err=r.crypto_verification?.error;
    notify(`${action.toUpperCase()} on ${target} BLOCKED${err?` (${err})`:''} · ML=${r.analysis?.classification} (${Math.round((r.analysis?.confidence||0)*100)}%)`);
    await refresh();
  });
  const rotate=()=>run(async()=>{
    const r=await api.rotateKeys();
    notify(`Rotated X25519 + Ed25519 keys for all ${r.rotation?.rotated_count||7} nodes (gen #${r.rotation?.key_generation})!`);
    await refresh();
  });
  const runBench=()=>run(async()=>{
    const r=await api.benchmark(250);
    setBench(r);
    notify(`Benchmark complete: ${r.trials_per_level} msgs/level (0%–70% packet loss).`);
  });
  const triggerBlackout=(scenario,adapt=twistAdapt)=>run(async()=>{
    setTwistScenario(scenario);
    setTwistAdapt(adapt);
    const r=await api.twistBlackout(scenario,adapt);
    snapshot(r.state);
    const iso=r.isolated_universes?.length?`Isolated: ${r.isolated_universes.join(', ')}`:'None isolated';
    const rt=r.recovered_path_to_e838?.length?`Recovered path: ${r.recovered_path_to_e838.join(' → ')}`:'E-838 cut off (DTN queue active)';
    notify(`BLACKOUT (${r.blackout_relays.join(' + ')} offline) · ${iso} · ${rt}`);
  });
  const toggleAdapt=()=>run(async()=>{
    const next=!twistAdapt;
    setTwistAdapt(next);
    await api.policy({
      twist_mode:next,
      twist_label:next?'TWO_UNIVERSE_RELAY_BLACKOUT':'BASELINE_NO_ADAPTATION',
      dtn_enabled:next,
      max_retries:next?5:1,
      max_hops:next?8:3,
    });
    notify(next?'TWIST ADAPTATION ON: multi-path reroute + retries + SHA-256 DTN enabled!':'ORIGINAL BASELINE: DTN OFF, retries=1, max_hops=3 (messages will drop!)');
    await refresh();
  });
  const runCompare=()=>run(async()=>{
    const r=await api.twistCompare(twistScenario);
    setCompare(r);
    notify(`Before vs. After comparison ready for ${r.scenario.toUpperCase()} blackout (${r.blackout_relays.join(' + ')}).`);
  });
  const recoverOne=()=>run(async()=>{
    const r=await api.twistRecover();
    if(r.state)snapshot(r.state);
    notify(r.recovered?`Recovered relay ${r.recovered}! Flushed ${r.flushed_count} queued message(s) by priority (SHA-256 verified).`:'All relays are already online.');
  });
  const applyLoss=val=>{
    setLossPct(val);
    api.chaos({action:'loss',value:val/100}).catch(e=>setError(e.message));
  };
  const reset=()=>run(async()=>{
    await api.reset();
    seen.current.clear();
    pulseQueue.current=[];
    animating.current=false;
    clearTimeout(timer.current);
    setPulse(null);setNotice('');setLossPct(0);setBench(null);setCompare(null);setTwistAdapt(true);
    await refresh();
  });

  const m=s?.metrics||{};
  const q=[...(s?.queue||[])].sort((a,b)=>(a.priority_rank??9)-(b.priority_rank??9)||a.created_at-b.created_at);
  const logs=s?.logs||[];

  return (
    <main>
      <header className="flex flex-wrap justify-between items-center gap-3">
        <div>
          <div className="eyebrow">WAKANDA PROTOCOL / OBJECTIVES 02 · 03 · 04</div>
          <h1>SHURI<span>NET</span></h1>
          <p className="muted">Zero-Trust, AI-Healing Resilient Emergency Communication Mesh</p>
        </div>
        <div className="flex flex-wrap gap-2 items-center">
          <Badge value={s?.modules?.crypto_module?'E2EE: X25519 + AES-GCM + Ed25519':'CRYPTO PENDING'}/>
          <Badge value={MOCK?'MOCK MODE':connected?'LIVE':'DISCONNECTED'}/>
          <button disabled={busy||MOCK} onClick={runBench}>Run Benchmark</button>
          <button disabled={busy} onClick={reset}>Reset demo</button>
        </div>
      </header>

      <ConnectionSettings/>

      {error&&<div role="alert" className="alert">{error} <button onClick={()=>run(refresh)}>Retry</button></div>}
      {notice&&<div role="status" className="notice">{notice}</div>}

      <section className="metrics">
        <div className="panel"><small>Sent</small><strong>{m.total_sent??'—'}</strong></div>
        <div className="panel"><small>Delivered %</small><strong>{m.delivery_rate_pct==null?'—':m.delivery_rate_pct.toFixed(1)+'%'}</strong></div>
        <div className="panel"><small>Queued (Offline)</small><strong>{m.queued??'—'}</strong></div>
        <div className="panel"><small>Attacks Blocked</small><strong className={m.blocked?'danger-text':''}>{m.blocked??0}</strong></div>
        <div className="panel"><small>Auto-Quarantines</small><strong className={m.auto_quarantines?'danger-text':''}>{m.auto_quarantines??0}</strong></div>
        <div className="panel"><small>ML Attack F1</small><strong>{s?.ml_stats?.f1_score==null?'—':(Number(s.ml_stats.f1_score)*100).toFixed(1)+'%'}</strong></div>
      </section>

      <section className={'panel twist-panel'+(s?.policy?.twist_mode?' active':'')}>
        <div className="flex flex-wrap justify-between items-center gap-2">
          <div>
            <div className="eyebrow" style={{color:s?.policy?.twist_mode?'#6ee7b7':'#c4b5fd'}}>
              ROUND 3 DOOM PROTOCOL TWIST · PROJECT ZERO HOUR
            </div>
            <h2>Two-Universe Relay Blackout</h2>
          </div>
          <Badge value={s?.policy?.twist_mode?'TWIST ADAPTED ✓':'ORIGINAL BASELINE'}/>
        </div>
        <div className="flex flex-wrap gap-2 mt-3">
          <button className="btn-danger" disabled={busy||MOCK} onClick={()=>triggerBlackout('partial',twistAdapt)}>
            1. Partial Blackout (R-1 + R-2)
          </button>
          <button className="btn-danger" disabled={busy||MOCK} onClick={()=>triggerBlackout('total',twistAdapt)}>
            2. Total Blackout (R-2 + R-4)
          </button>
          <button className={twistAdapt?'btn-recover':'btn-warn'} disabled={busy||MOCK} onClick={toggleAdapt}>
            Adapt Mode: {twistAdapt?'ON':'OFF'}
          </button>
          <button className="btn-twist" disabled={busy||MOCK} onClick={runCompare}>
            Compare Before vs. After
          </button>
          <button className="btn-recover" disabled={busy||MOCK} onClick={recoverOne}>
            Recover 1 Relay &amp; Flush
          </button>
        </div>
        {s?.reachability && (
          <div className="reach-row">
            {Object.entries(s.reachability).map(([id,info])=>(
              <span key={id} className={'reach-pill reach-'+info.state.toLowerCase()} title={info.reason}>
                {id}: {info.state}
              </span>
            ))}
          </div>
        )}
        {compare && (
          <div className="compare-grid">
            <div className="compare-card bad">
              <h3 style={{color:'#fda4af'}}>{compare.original.label}</h3>
              <div><strong>Delivered:</strong> {compare.original.delivered}/{compare.total_messages} · <strong>Lost:</strong> {compare.original.lost}</div>
              <div><strong>Critical SOS Preserved:</strong> {compare.original.critical_preserved_pct}%</div>
              <div><strong>Integrity Verified:</strong> {compare.original.integrity_verified_pct}%</div>
              <div><strong>Path:</strong> {compare.original.path}</div>
              <small>{compare.original.note}</small>
            </div>
            <div className="compare-card good">
              <h3 style={{color:'#6ee7b7'}}>{compare.adapted.label}</h3>
              <div><strong>Delivered:</strong> {compare.adapted.delivered}/{compare.total_messages} · <strong>Queued Safely:</strong> {compare.adapted.queued_saved} · <strong>Lost:</strong> {compare.adapted.lost}</div>
              <div><strong>Critical SOS Preserved:</strong> {compare.adapted.critical_preserved_pct}%</div>
              <div><strong>Integrity Verified (E2EE + Ed25519):</strong> {compare.adapted.integrity_verified_pct}%</div>
              <div><strong>Path:</strong> {compare.adapted.path}</div>
              <small>{compare.adapted.note}</small>
            </div>
          </div>
        )}
      </section>

      {bench && (
        <section className="panel" style={{marginBottom:'12px'}}>
          <div className="flex justify-between items-center">
            <h2>Proof Benchmark: Naive Single-Path vs. ShuriNet ({bench.trials_per_level} msgs/level, max retries={bench.max_retries})</h2>
            <button onClick={()=>setBench(null)}>Close</button>
          </div>
          <table className="bench-table">
            <thead>
              <tr>
                <th>Packet Loss / Hop</th>
                <th>Naive Direct (No Retry)</th>
                <th>ShuriNet Immediate (Multi-Path + Retry)</th>
                <th>ShuriNet + DTN Queue</th>
              </tr>
            </thead>
            <tbody>
              {bench.results.map(r=>(
                <tr key={r.loss_pct}>
                  <td><strong>{r.loss_pct}%</strong></td>
                  <td>
                    <div className="bench-bar-wrap">
                      <span className="bench-bar" style={{width:`${Math.max(2,r.naive_delivery_pct)}px`,background:'#fb7185'}}/>
                      <span>{r.naive_delivery_pct}%</span>
                    </div>
                  </td>
                  <td>
                    <div className="bench-bar-wrap">
                      <span className="bench-bar" style={{width:`${Math.max(2,r.shurinet_immediate_pct)}px`,background:'#fcd34d'}}/>
                      <span>{r.shurinet_immediate_pct}%</span>
                    </div>
                  </td>
                  <td>
                    <div className="bench-bar-wrap">
                      <span className="bench-bar" style={{width:`${Math.max(2,r.shurinet_with_dtn_pct)}px`,background:'#34d399'}}/>
                      <strong>{r.shurinet_with_dtn_pct}%</strong>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}

      <div className="layout">
        <section className="panel">
          <h2>Network topology</h2>
          <p className="muted">Click any node or link to cut / restore connection. Quarantined nodes are automatically bypassed.</p>
          {s?(
            <>
              <Map s={s} toggle={toggle} pulse={pulse} busy={busy}/>
              <div className="flex flex-wrap gap-2">
                {s.nodes.map(n=>(
                  <button key={n.id} disabled={busy} onClick={()=>toggle('node',n)}>
                    {n.quarantined?'Release':n.online?'Cut':'Restore'} {n.id}
                  </button>
                ))}
              </div>
            </>
          ):<p>Loading network…</p>}
          <div className="legend">● Online (green) · Degraded (amber) · Quarantined (red) · Offline (gray)</div>
        </section>

        <section className="panel">
          <h2>Encrypted Emergency Sender</h2>
          <form onSubmit={send} className="grid gap-3 mt-2">
            <div className="grid grid-cols-2 gap-2">
              <label>Source<select value={src} onChange={e=>setSrc(e.target.value)}>{s?.nodes.map(n=><option key={n.id}>{n.id}</option>)}</select></label>
              <label>Destination<select value={dst} onChange={e=>setDst(e.target.value)}>{s?.nodes.map(n=><option key={n.id}>{n.id}</option>)}</select></label>
            </div>
            <label>Message<textarea rows="3" value={text} onChange={e=>setText(e.target.value)} placeholder="Type emergency message…"/></label>
            <div className="flex flex-wrap gap-2">
              {[['SOS Medical','SOS medical emergency, oxygen running out!'],['Road Blocked','Road blocked near bridge, reroute convoy'],['Routine Check-in','Routine status check, all good']].map(([k,v])=>(
                <button type="button" key={k} onClick={()=>setText(v)}>{k}</button>
              ))}
            </div>
            <button className="primary" disabled={busy||!s||!text.trim()||src===dst}>Encrypt, Sign &amp; Send</button>
          </form>
        </section>

        <section className="panel">
          <h2>Offline waiting queue <span className="count">{q.length}</span></h2>
          <p className="muted">CRITICAL → HIGH → NORMAL · oldest first (SQLite DTN)</p>
          <div className="feed">{q.length?q.map(m=><Message key={m.id} m={m}/>):<p className="empty">Queue clear — no waiting messages</p>}</div>
        </section>

        <section className="panel">
          <h2>Delivery &amp; Packet Inspector</h2>
          <div className="feed">
            {[...(s?.messages||[])].sort((a,b)=>(b.created_at||0)-(a.created_at||0)).map(m=><Message key={m.id} m={m}/>)}
            {!s?.messages?.length&&<p className="empty">No messages yet — send one or trigger an attack below!</p>}
          </div>
        </section>

        <section className="panel full-span">
          <h2>Security, Red-Team Attacks &amp; Self-Healing (Objectives 3 &amp; 4)</h2>
          <p className="muted">Every attack runs real crypto verification (X25519 + AES-256-GCM + Ed25519) and RandomForest ML anomaly detection.</p>
          <div className="sec-grid">
            <div>
              <label>Target Node
                <select value={target} onChange={e=>setTarget(e.target.value)}>
                  {(s?.nodes||[]).map(n=><option key={n.id} value={n.id}>{n.id} — {n.status}</option>)}
                </select>
              </label>
              <div className="flex flex-wrap gap-2 mt-3">
                <button className="btn-danger" disabled={busy||MOCK} onClick={()=>triggerAttack('tamper')}>MITM Tamper</button>
                <button className="btn-danger" disabled={busy||MOCK} onClick={()=>triggerAttack('replay')}>Replay Attack</button>
                <button className="btn-danger" disabled={busy||MOCK} onClick={()=>triggerAttack('spoof')}>Spoof Node</button>
                <button className="btn-warn" disabled={busy||MOCK} onClick={()=>triggerAttack('jam')}>RF Jam Flood</button>
                <button className="btn-key" disabled={busy||MOCK} onClick={rotate}>Rotate Keys</button>
              </div>
              <div className="slider-row">
                <small style={{minWidth:'120px'}}>Packet Loss: <strong>{lossPct}%</strong></small>
                <input type="range" min="0" max="80" step="5" value={lossPct} disabled={MOCK} onChange={e=>applyLoss(Number(e.target.value))}/>
              </div>
              <small style={{display:'block',marginTop:'8px'}}>
                IsolationForest zero-day F1: <strong>{s?.ml_stats?.zero_day_detector?.binary_f1!=null?(s.ml_stats.zero_day_detector.binary_f1*100).toFixed(1)+'%':'—'}</strong> · Link-Health AUC: <strong>{s?.ml_stats?.link_health_predictor?.roc_auc!=null?(s.ml_stats.link_health_predictor.roc_auc*100).toFixed(1)+'%':'—'}</strong>
              </small>
            </div>
            <div>
              <small style={{display:'block',marginBottom:'6px',fontWeight:700,color:'#cbd5e1'}}>
                SHA-256 Hash-Chained Security Audit Log ({logs.length})
              </small>
              <div className="log-feed">
                {logs.length?logs.map(l=>(
                  <div key={l.seq} className={'log-row log-'+String(l.level||'info').toLowerCase()}>
                    <span className="log-hash">#{l.seq} [{l.hash}]</span>
                    <strong>{l.category}:</strong> {l.message}
                  </div>
                )):<div className="empty">No security events logged yet.</div>}
              </div>
            </div>
          </div>
        </section>
      </div>

      <footer>
        {MOCK?'Simulation only — mock mode.':'Live ShuriNet Hub — Real X25519 + AES-256-GCM + Ed25519 encryption, SQLite DTN queue, SHA-256 hash-chained audit log, RandomForest + IsolationForest + TF-IDF ML.'}
      </footer>
    </main>
  );
}

createRoot(document.getElementById('root')).render(<App/>);

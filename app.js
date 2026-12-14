import { setupTracker } from './tracking.js?v=2.1';
import { visible, detectView, chooseSide, EXERCISES, SKELETON, analyze, RepCounter, frameFeatures, toPx, round, claudePrompt } from './analysis.js?v=2.1';

const WASM = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm';
const MODELS = {
  lite: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task',
  full: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task',
  heavy: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task',
};
const $ = (s) => document.querySelector(s);

// ---------- 설정 ----------
const settings = (() => {
  const d = { ex: 'squat', height: 175, model: 'full', voice: true, tWork: 60, tRest: 20, tRounds: 8 };
  try { return { ...d, ...JSON.parse(localStorage.getItem('formcheck') || '{}') }; } catch { return d; }
})();
const save = () => { try { localStorage.setItem('formcheck', JSON.stringify(settings)); } catch {} };

function bindSettings() {
  document.querySelectorAll('#exSeg button').forEach((b) => {
    b.classList.toggle('on', b.dataset.ex === settings.ex);
    b.onclick = () => { if(settings.ex!==b.dataset.ex)$('#kg').value=''; settings.ex = b.dataset.ex; save(); bindSettings(); };
  });
  $('#hint').textContent = settings.ex==='squat'?'측면은 깊이와 상체, 정면은 무릎 간격을 확인해요.':'측면에서 촬영해 주세요.';
  $('#height').value = settings.height;
  $('#height').onchange = (e) => { const v = +e.target.value; if (v >= 120 && v <= 220) { settings.height = v; save(); } else e.target.value=settings.height; };
  $('#model').value = settings.model;
  $('#model').onchange = (e) => { settings.model = e.target.value; save(); };
  $('#voice').checked = settings.voice;
  $('#voice').onchange = (e) => { settings.voice = e.target.checked; save(); };
}
bindSettings();

let current = 'home';
function show(id) {
  document.querySelectorAll('.screen').forEach((s) => s.classList.toggle('on', s.id === id));
  if(current==='timer'&&id!=='timer') tReset();
  $('nav').classList.toggle('hidden',!['home','settings','history','timer'].includes(id));
  document.querySelectorAll('nav button').forEach(b=>b.setAttribute('aria-current',b.dataset.page===id?'page':'false'));
  current = id; window.scrollTo(0, 0);
}

// ---------- 포즈 모델 ----------
let landmarker = null, lmModel = null;
let queue=Promise.resolve();
function getLandmarker() {
  const model=settings.model;
  queue=queue.catch(()=>{}).then(()=>loadModel(model));
  return queue;
}
async function loadModel(model) {
  const {PoseLandmarker,FilesetResolver}=await import('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs');
  if (landmarker && lmModel === model) return landmarker;
  if (landmarker) { landmarker.close(); landmarker = null; }
  const fs = await FilesetResolver.forVisionTasks(WASM);
  const opts = (delegate) => ({
    baseOptions: { modelAssetPath: MODELS[model], delegate },
    runningMode: 'VIDEO', numPoses: 1,
    minPoseDetectionConfidence: 0.5, minPosePresenceConfidence: 0.5, minTrackingConfidence: 0.5,
  });
  try { landmarker = await PoseLandmarker.createFromOptions(fs, opts('GPU')); }
  catch { landmarker = await PoseLandmarker.createFromOptions(fs, opts('CPU')); }
  lmModel = model;
  return landmarker;
}
let lastTs = 0;
const nextTs = (step = 1) => (lastTs = Math.max(lastTs + step, Math.floor(performance.now())));

// ---------- 그리기 ----------
function drawPose(ctx, lm, opt) {
  const { W, H, side = 'L', cfg, view = 'side', trail = [], label = null } = opt;
  ctx.clearRect(0, 0, W, H);
  if (!lm) return;
  const u = Math.max(W, H) / 400;
  const o = side === 'L' ? 0 : 1;
  const near = new Set([11, 13, 15, 23, 25, 27, 29, 31].map((i) => i + o));

  if (view === 'side' && cfg.scaleBy==='leg' && lm[29+o].v>=.55 && lm[31+o].v>=.55) {
    const mx = (lm[29 + o].x + lm[31 + o].x) / 2;
    ctx.save(); ctx.setLineDash([6 * u, 6 * u]); ctx.strokeStyle = 'rgba(255,255,255,.45)'; ctx.lineWidth = 1.2 * u;
    ctx.beginPath(); ctx.moveTo(mx, 0); ctx.lineTo(mx, H); ctx.stroke(); ctx.restore();
  }
  if (trail.length > 1) {
    ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = 2.5 * u; ctx.lineJoin = 'round';
    ctx.beginPath(); trail.forEach((p, i) => (i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y))); ctx.stroke();
  }
  for (const [a, b] of SKELETON) {
    if(lm[a].v<.55||lm[b].v<.55)continue;
    const isNear = near.has(a) && near.has(b);
    ctx.strokeStyle = isNear ? '#c6ff3d' : 'rgba(198,255,61,.35)';
    ctx.lineWidth = (isNear ? 3.2 : 2) * u;
    ctx.beginPath(); ctx.moveTo(lm[a].x, lm[a].y); ctx.lineTo(lm[b].x, lm[b].y); ctx.stroke();
  }
  for (let i = 11; i < 33; i++) {
    if(lm[i].v<.55)continue;
    ctx.fillStyle = opt.warn && i===({knee:25,hip:23,elbow:13}[cfg.signal]+o) ? '#ff6565' : near.has(i) ? '#fff' : 'rgba(255,255,255,.4)';
    ctx.beginPath(); ctx.arc(lm[i].x, lm[i].y, (near.has(i) ? 3.6 : 2.4) * u, 0, 7); ctx.fill();
  }
  if (label != null && Number.isFinite(label)) {
    const j = { knee: 25, hip: 23, elbow: 13 }[cfg.signal] + o;
    const txt = `${Math.round(label)}°`;
    ctx.font = `700 ${14 * u}px -apple-system, sans-serif`;
    const tw = ctx.measureText(txt).width;
    const x = lm[j].x + 10 * u, y = lm[j].y - 10 * u;
    ctx.fillStyle = 'rgba(0,0,0,.65)'; ctx.fillRect(x - 4 * u, y - 15 * u, tw + 8 * u, 20 * u);
    ctx.fillStyle = '#c6ff3d'; ctx.fillText(txt, x, y);
  }
}

function sizeCanvas(c) {
  const dpr = window.devicePixelRatio || 1;
  const w = c.clientWidth, h = c.clientHeight;
  c.width = Math.round(w * dpr); c.height = Math.round(h * dpr);
  const ctx = c.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

const once = (el, ev, ms = 3000) => new Promise((res) => {
  let done = false;
  const f = () => { if (!done) { done = true; el.removeEventListener(ev, f); res(); } };
  el.addEventListener(ev, f); setTimeout(f, ms);
});

const speak = (n) => {
  if (!settings.voice || !('speechSynthesis' in window)) return;
  try { const u = new SpeechSynthesisUtterance(String(n)); u.lang = 'ko-KR'; u.rate = 1.2; speechSynthesis.cancel(); speechSynthesis.speak(u); } catch {}
};

// ---------- 실시간 카메라 ----------
let live=null, cameraId=0, pending=null;
function release(stream){stream?.getTracks().forEach(track=>track.stop());}
function loadOK(){return $('#kg').reportValidity();}
$('#btnLive').onclick=()=>{if(loadOK()) startLive('environment');};
$('#pick').onclick=()=>{if(loadOK()) $('#file').click();};
$('#btnFlip').onclick=async()=>{
  if(live?.counter.count&&!confirm('카메라를 전환하면 현재 세트가 초기화돼요. 전환할까요?'))return;
  const next=live?.facing==='environment'?'user':'environment';
  await stopLive(false); if(current==='live')startLive(next);
};
$('#btnStop').onclick=()=>stopLive(true);
window.addEventListener('pagehide',()=>{if(current==='live'){stopLive(false);goHome();}if(current==='busy')cancelFile();});
async function startLive(facing){
  const id=++cameraId,cfg=EXERCISES[settings.ex], v=$('#lv'),c=$('#lc'),toast=$('#lToast');
  show('live');
  $('#btnFlip').disabled=true; $('#btnStop').disabled=false; $('#btnStop').textContent='취소';
  $('#lExName').textContent=cfg.name; $('#lSigName').textContent=cfg.signalName;
  $('#lCount').textContent='0'; $('#lAng').textContent=$('#lVel').textContent='–';
  const notice=msg=>{toast.classList.toggle('hidden',!msg);toast.textContent=msg;};
  notice('카메라 켜는 중…');
  let stream, error='카메라 권한을 확인한 뒤 다시 시도해 주세요.';
  try {
    stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:facing,width:{ideal:1280},height:{ideal:720}},audio:false});
    if(id!==cameraId)return release(stream);
    pending=stream; v.srcObject=stream;
    v.style.transform=c.style.transform=facing==='user'?'scaleX(-1)':'';
    await v.play();
    if(id!==cameraId)return release(stream);
    error='모델을 준비하지 못했어요. 연결 상태를 확인해 주세요.';
    notice('분석 모델 준비 중…');
    const lmk=await getLandmarker();
    if(id!==cameraId)return release(stream);
    const W=v.videoWidth,H=v.videoHeight;
    c.width=W;c.height=H;
    const ctx=c.getContext('2d');
    const L=live={stream,facing,cfg,W,H,counter:new RepCounter(cfg),frames:[],chunks:[]};
    pending=null;$('#btnFlip').disabled=false;
    let last=-1, ready=null, side=null, ema=null;
    const loop=()=>{
      if(id!==cameraId||live!==L)return;
      try {
        if(v.currentTime!==last && v.readyState>=2){
          last=v.currentTime;
          const pose=lmk.detectForVideo(v,nextTs()).landmarks?.[0];
          const raw=pose?toPx(pose,W,H):null;
          const now=performance.now(),view=raw?detectView([{lm:raw}]):'side';
          if(raw&&!L.started){
            side=['L','R'].sort((a,b)=>Number(visible(raw,cfg,b,W,H,view))-Number(visible(raw,cfg,a,W,H,view)) || (a===chooseSide([{lm:raw}])?-1:1))[0];
          }
          const good=visible(raw,cfg,side,W,H,view);
          const wrong=view==='front'&&cfg.key!=='squat';
          if(!good||wrong){
            ready=null;ema=null;L.counter.reset();ctx.clearRect(0,0,W,H);
            notice(wrong?'옆에서 촬영해 주세요':cfg.scaleBy==='arm'?'어깨와 팔이 잘 보이게 해 주세요':'전신이 화면 안에 들어오게 해 주세요');
            if(L.started)L.frames.push({t:(now-L.started)/1000,lm:null});
          }else{
            const f=frameFeatures(raw,side,view,cfg);
            const angle=f[cfg.signal];
            drawPose(ctx,raw,{W,H,side,cfg,view,label:angle});
            $('#lAng').textContent=Math.round(angle)+'°';
            if(!L.started){
              ready??=now;
              const left=Math.ceil(5-(now-ready)/1000);
              notice((view==='side'?'측면':'정면')+' 인식 · '+left+'초 후 시작');
              if(left>0)return requestAnimationFrame(loop);
              L.started=now;$('#btnStop').textContent='종료하고 리포트';
              try{
                const mimeType=['video/mp4','video/webm;codecs=vp9','video/webm'].find(m=>window.MediaRecorder&&MediaRecorder.isTypeSupported(m));
                if(mimeType){
                  L.recorder=new MediaRecorder(stream,{mimeType});
                  L.recorder.ondataavailable=e=>{if(e.data.size)L.chunks.push(e.data);};
                  L.recorder.start(1000);
                }
              }catch{L.recorder=null;}
            }
            notice('');
            const t=(now-L.started)/1000;
            L.frames.push({t,lm:raw});
            ema=ema==null?angle:ema*.4+angle*.6;
            const hit=L.counter.push(ema,t,f.barY);
            if(hit){
              $('#lCount').textContent=hit.count;speak(hit.count);
              const pxm=(cfg.scaleBy==='arm'?f.segArm/.332:f.segLeg/.779)*100/settings.height;
              $('#lVel').textContent=hit.dy>0&&pxm>0?(hit.dy/pxm/hit.con).toFixed(2)+' m/s':'–';
            }
          }
        }
        requestAnimationFrame(loop);
      }catch{stopLive(false);notice('분석이 중단됐어요. 홈으로 돌아가 다시 시도해 주세요.');$('#btnStop').disabled=false;}
    };
    requestAnimationFrame(loop);
  }catch{
    release(stream);
    if(id===cameraId){pending=null;v.srcObject=null;notice(error);}
  }
}
async function stopLive(report){
  const id=++cameraId,L=live;live=null;
  $('#btnFlip').disabled=$('#btnStop').disabled=true;
  release(pending);pending=null;
  let stopped;
  if(L?.recorder&&L.recorder.state!=='inactive'){
    stopped=once(L.recorder,'stop',2000);L.recorder.stop();
  }
  release(L?.stream);$('#lv').srcObject=null;
  $('#lc').width=1;
  if(!report)return;
  if(!L?.started)return goHome();
  await stopped;
  if(cameraId!==id)return;
  const url=L.chunks.length?URL.createObjectURL(new Blob(L.chunks,{type:L.recorder.mimeType})):null;
  const A=analyze(L.frames,L.W,L.H,L.cfg.key,settings.height);
  renderResult(A,url,L.facing==='user');saveSet(A,'live');
}

let fileId=0, fileUrl=null;
function detach(){const v=$('#av');v.pause();v.removeAttribute('src');v.load();}
function cancelFile(){
  fileId++;detach();if(fileUrl)URL.revokeObjectURL(fileUrl);fileUrl=null;goHome();
}
$('#btnCancel').onclick=cancelFile;
$('#file').onchange=async e=>{
  const file=e.target.files[0];e.target.value='';if(!file)return;
  const id=++fileId,v=$('#av'),msg=$('#busyMsg'),prog=$('#prog');
  show('busy');$('#btnCancel').textContent='취소';prog.style.width='0%';msg.textContent='영상 읽는 중…';
  try{
    const loaded=once(v,'loadedmetadata',5000);
    v.src=fileUrl=URL.createObjectURL(file);await loaded;
    if(id!==fileId)return;
    const W=v.videoWidth,H=v.videoHeight,dur=v.duration;
    if(!W||!Number.isFinite(dur)||dur<=0)throw Error('영상 형식을 읽을 수 없어요.');
    msg.textContent='모델 준비 중…';
    const lmk=await getLandmarker();if(id!==fileId)return;
    const c=$('#ac'),ctx=c.getContext('2d');c.width=W;c.height=H;
    const cfg=EXERCISES[settings.ex],frames=[],step=dur>45?1/15:1/30;
    for(let t=0;t<dur;t+=step){
      const seek=once(v,'seeked',3000);v.currentTime=t;await seek;
      if(id!==fileId)return;
      if(v.seeking||v.readyState<2)throw Error('영상을 읽다가 멈췄어요.');
      const pose=lmk.detectForVideo(v,nextTs(Math.round(step*1000))).landmarks?.[0];
      const lm=pose?toPx(pose,W,H):null;
      frames.push({t:v.currentTime,lm});drawPose(ctx,lm,{W,H,cfg});
      const pct=Math.round(t/dur*100);prog.style.width=pct+'%';msg.textContent='분석 중 · '+pct+'%';
    }
    const A=analyze(frames,W,H,cfg.key,settings.height);
    detach();renderResult(A,fileUrl,false);fileUrl=null;saveSet(A,'file');
  }catch(err){
    if(id!==fileId)return;
    detach();URL.revokeObjectURL(fileUrl);fileUrl=null;
    msg.textContent=/^영상/.test(err.message)?err.message:'분석에 실패했어요. 연결 상태와 영상 형식을 확인해 주세요.';
    $('#btnCancel').textContent='홈으로 돌아가기';
  }
};


// ---------- 결과 ----------
let clipEnd=null, clearTracking=()=>{};
function replayTools(A,url,mirrored){
  const v=$('#rv');
  $('#replayTools').classList.toggle('hidden',!url);
  $('#quality').textContent='유효 프레임 '+Math.round(100*A.coverage)+'% · '+(A.view==='side'?'측면':'정면')+' · '+(A.cfg.bar==='shoulder'?'어깨':'손목')+' 기준 추정치'+(A.cfg.scaleBy==='leg'&&A.view==='side'&&A.reps.some(r=>!Number.isFinite(r.driftCm))?' · 발이 가려진 반복은 경로 평가 제외':'');
  clipEnd=null;clearTracking();
  if(!url)return;
  clearTracking=setupTracker($('#tracking'),v,A,mirrored);
  $('#download').href=url; $('#download').download='formcheck';
  $('#rate').value=1;v.playbackRate=1;$('#rate').onchange=e=>v.playbackRate=+e.target.value;
  $('#clips').replaceChildren(...A.reps.map(r=>{
    const b=document.createElement('button');b.textContent=r.idx+'회'+(r.flags.length?' 확인':'');b.classList.toggle('warn',!!r.flags.length);
    b.onclick=()=>{
      $('#clips .on')?.classList.remove('on');b.classList.add('on');
      clipEnd=r.tEnd;v.currentTime=r.tStart;v.playbackRate=+$('#rate').value;v.play().catch(()=>{});
    };return b;
  }));
  for(const [id,d] of [['prevFrame',-1],['nextFrame',1]])$('#'+id).onclick=()=>{
    v.pause();clipEnd=null;
    const i=findFrame(A.F,v.currentTime);v.currentTime=A.F[Math.max(0,Math.min(i+d,A.F.length-1))].t;
  };
}
let resultUrl = null, replayRaf = 0, lastResult = null;
$('#btnHome').onclick = () => {
  clearTracking();lastResult=null;$('#download').removeAttribute('href');
  cancelAnimationFrame(replayRaf);
  const v = $('#rv'); v.pause(); v.removeAttribute('src'); v.load();
  if (resultUrl) URL.revokeObjectURL(resultUrl); resultUrl = null;
  show('home'); refreshHistCount();
};

function findFrame(F, t) {
  let lo = 0, hi = F.length - 1;
  while (lo < hi) { const m = (lo + hi) >> 1; if (F[m].t < t) lo = m + 1; else hi = m; }
  return lo;
}

function renderResult(A, url, mirrored) {
  show('result');
  resultUrl = url;
  lastResult = A.error ? null : A;
  const err = $('#rError'), body = $('#rBody');
  if (A.error) { err.textContent = A.error; err.classList.remove('hidden'); body.classList.add('hidden'); return; }
  err.classList.add('hidden'); body.classList.remove('hidden');
  const { cfg, summary: S, reps, F } = A;
  $('#btnClaude').disabled=!S.count;
  $('#rTitle').textContent = `${cfg.name} 분석 결과`;

  // 리플레이
  const wrap = $('#replayWrap');
  if (url) {
    wrap.classList.remove('hidden');
    const v = $('#rv'), c = $('#rc');
    v.src = url; v.currentTime = 0;
    v.style.transform = c.style.transform = mirrored ? 'scaleX(-1)' : '';
    c.width = A.W; c.height = A.H;
    const ctx = c.getContext('2d');
    const tick = () => {
      if (current !== 'result') return;
      const t = v.currentTime;
      if(clipEnd!=null&&t>=clipEnd){v.pause();clipEnd=null;}
      if (F.length && t >= F[0].t - 0.2 && t <= F[F.length - 1].t + 0.2) {
        const i = findFrame(F, t);
        if(Math.abs(F[i].t-t)>.23){ctx.clearRect(0,0,A.W,A.H);replayRaf=requestAnimationFrame(tick);return;}
        const rep = reps.find((r) => i >= r.s && i <= r.e);
        const from = rep ? rep.s : Math.max(0, i - 45);
        const trail = F.slice(from, i + 1).map((f) => ({ x: f.barX, y: f.barY }));
        drawPose(ctx, F[i].lm, { W: A.W, H: A.H, side: A.side, cfg, view: A.view, trail, warn:rep?.flags.length, label: F[i][cfg.signal] });
        const done = reps.filter((r) => F[r.e].t <= t).length;
        const u = Math.max(A.W, A.H) / 400;
        ctx.save();
        if (mirrored) { ctx.translate(A.W, 0); ctx.scale(-1, 1); }
        ctx.fillStyle = 'rgba(0,0,0,.6)'; ctx.fillRect(8 * u, 8 * u, 70 * u, 40 * u);
        ctx.fillStyle = '#c6ff3d'; ctx.font = `800 ${28 * u}px -apple-system, sans-serif`;
        ctx.fillText(String(done), 16 * u, 38 * u);
        ctx.fillStyle = '#fff'; ctx.font = `600 ${10 * u}px -apple-system, sans-serif`;
        ctx.fillText('REPS', 44 * u, 38 * u);
        ctx.restore();
      } else ctx.clearRect(0, 0, A.W, A.H);
      replayRaf = requestAnimationFrame(tick);
    };
    cancelAnimationFrame(replayRaf); replayRaf = requestAnimationFrame(tick);
  } else wrap.classList.add('hidden');

  replayTools(A,url,mirrored);
  // KPI
  $('#kReps').innerHTML = `${S.count}<small>회</small>`;
  $('#kScore').innerHTML = S.count ? `${Math.round(S.avgScore)}<small>/100</small>` : '–';
  $('#kVel').innerHTML = Number.isFinite(S.avgMcv) ? `${S.avgMcv.toFixed(2)}<small>m/s</small>` : '–';
  $('#kLoss').innerHTML = Number.isFinite(S.velLoss) ? `${Math.round(S.velLoss)}<small>%</small>` : '<small>3회 이상 필요</small>';

  const good = $('#good'), fix = $('#fix');
  good.innerHTML = S.strengths.length ? S.strengths.map((s) => `<li><span class="dot" style="background:var(--good)"></span>${s}</li>`).join('')
    : '<li class="cue">아직 뚜렷한 강점을 찾지 못했어요.</li>';
  if (!S.count) fix.innerHTML = `<li><b>반복이 검출되지 않았어요</b><span class="cue">${cfg.name}을(를) 선택했는지, 몸 전체가 보이는지 확인해 주세요.</span></li>`;
  else fix.innerHTML = S.fixes.length ? S.fixes.map((f) => `<li><b><span class="dot" style="background:var(--warn)"></span>${f.title} · ${f.n}/${S.count}회</b><span class="cue">${f.cue}</span></li>`).join('')
    : '<li>측정 항목에서 지적할 부분이 없어요. 👍</li>';
  $('#fatigue').textContent = S.fatigue || '';
  $('#viewNote').textContent = A.view === 'side'
    ? '측면 촬영으로 인식했어요.'
    : '정면 촬영으로 인식했어요. 상체 각도·바 경로는 측면 영상에서만 평가해요.';

  // 표
  const sigHead = { knee: '무릎', hip: '고관절', elbow: '팔꿈치' }[cfg.signal];
  $('#repTable').innerHTML = `<tr><th>#</th><th>점수</th><th>속도</th><th>내림/올림</th><th>${sigHead}</th><th>지적</th></tr>` +
    reps.map((r) => {
      const col = r.score >= 85 ? 'var(--good)' : r.score >= 70 ? 'var(--warn)' : 'var(--bad)';
      return `<tr><td>${r.idx}</td><td class="score" style="color:${col}">${r.score}</td><td>${Number.isFinite(r.mcv) ? r.mcv.toFixed(2) : '–'}</td>
        <td>${r.ecc.toFixed(1)}s / ${r.con.toFixed(1)}s</td><td>${Math.round(r.minAng)}°</td>
        <td class="flags">${r.flags.map((f) => f.msg).join('<br>') || '<span style="color:var(--good)">—</span>'}</td></tr>`;
    }).join('');

  $('#sigTitle').textContent = `${cfg.signalName} 변화`;
  requestAnimationFrame(() => { drawVelChart(A); drawSigChart(A); });
}

function drawVelChart(A) {
  const c = $('#velChart'); c.style.minWidth=A.reps.length*48+'px'; const { ctx, w, h } = sizeCanvas(c);
  const reps = A.reps; ctx.clearRect(0, 0, w, h);
  if (!reps.length) return;
  const vals = reps.map((r) => (Number.isFinite(r.mcv) ? r.mcv : 0));
  const maxV = Math.max(...vals) * 1.2 || 1;
  const pad = { l: 8, r: reps.length >= 3 ? 38 : 8, t: 18, b: 38 };
  const bw = (w - pad.l - pad.r) / reps.length;
  const ref = Math.max(...vals.slice(0, 2));
  vals.forEach((val, i) => {
    const loss = ref ? (ref - val) / ref : 0;
    ctx.fillStyle = loss >= 0.3 ? '#f87171' : loss >= 0.2 ? '#fbbf24' : '#c6ff3d';
    const bh = (val / maxV) * (h - pad.t - pad.b);
    const x = pad.l + i * bw + bw * 0.18, y = h - pad.b - bh;
    ctx.beginPath(); ctx.roundRect ? ctx.roundRect(x, y, bw * 0.64, bh, 4) : ctx.rect(x, y, bw * 0.64, bh); ctx.fill();
    ctx.fillStyle = '#e9edf2'; ctx.font = '600 11px -apple-system, sans-serif'; ctx.textAlign = 'center';
    ctx.fillText(Number.isFinite(reps[i].mcv)?val.toFixed(2):'–', x + bw * 0.32, y - 5);
    ctx.fillStyle = '#8b95a3'; ctx.fillText(`${i + 1}회`, x + bw * 0.32, h - 22);
    const sc = reps[i].score;
    ctx.fillStyle = sc >= 85 ? '#4ade80' : sc >= 70 ? '#fbbf24' : '#f87171';
    ctx.fillText(reps[i].flags.length ? `${sc}점 ⚠` : `${sc}점`, x + bw * 0.32, h - 6);
  });
  if (reps.length >= 3 && ref > 0) {
    ctx.save(); ctx.setLineDash([6, 4]); ctx.lineWidth = 1.5; ctx.strokeStyle = '#8b95a3';
    ctx.font = '600 10px -apple-system, sans-serif'; ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
    [[0.8, '−20%'], [0.7, '−30%']].forEach(([k, name]) => {
      const y = h - pad.b - ((ref * k) / maxV) * (h - pad.t - pad.b);
      ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
      ctx.fillStyle = '#8b95a3'; ctx.fillText(name, w - pad.r + 4, y);
    });
    ctx.restore();
  }
}

function drawSigChart(A) {
  const c = $('#sigChart'); const { ctx, w, h } = sizeCanvas(c);
  const { F, reps, cfg } = A; ctx.clearRect(0, 0, w, h);
  if (F.length < 2) return;
  const pad = { l: 34, r: 8, t: 8, b: 20 };
  const t0 = F[0].t, t1 = F[F.length - 1].t;
  const X = (t) => pad.l + ((t - t0) / (t1 - t0 || 1)) * (w - pad.l - pad.r);
  const Y = (a) => pad.t + (1 - (a - 30) / (185 - 30)) * (h - pad.t - pad.b);
  ctx.fillStyle = 'rgba(198,255,61,.08)';
  for (const r of reps) ctx.fillRect(X(F[r.s].t), pad.t, X(F[r.e].t) - X(F[r.s].t), h - pad.t - pad.b);
  ctx.font = '10px -apple-system, sans-serif'; ctx.fillStyle = '#8b95a3'; ctx.textAlign = 'right';
  for (const a of [60, 90, 120, 150, 180]) {
    ctx.strokeStyle = '#2a303a'; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(pad.l, Y(a)); ctx.lineTo(w - pad.r, Y(a)); ctx.stroke();
    ctx.fillText(`${a}°`, pad.l - 4, Y(a) + 3);
  }
  ctx.strokeStyle = '#c6ff3d'; ctx.lineWidth = 2; ctx.beginPath();
  F.forEach((f, i) => { const a = Math.max(30, Math.min(185, f[cfg.signal])); i ? ctx.lineTo(X(f.t), Y(a)) : ctx.moveTo(X(f.t), Y(a)); });
  ctx.stroke();
  ctx.textAlign = 'center'; ctx.fillStyle = '#8b95a3';
  ctx.fillText(`${round(t1 - t0, 1)}초`, w - 20, h - 5);
  reps.forEach((r) => { ctx.fillStyle = '#e9edf2'; ctx.fillText(r.idx, X(F[r.b].t), Y(F[r.b][cfg.signal]) + 14); });
}

$('#btnClaude').onclick = async () => {
  if (!lastResult) return;
  const text = claudePrompt(lastResult);
  try { await navigator.clipboard.writeText(text); $('#btnClaude').firstChild.textContent = '복사 완료! Claude 앱에 붙여넣으세요'; }
  catch {
    const ta = document.createElement('textarea'); ta.value = text; document.body.appendChild(ta); ta.select();
    try { document.execCommand('copy'); $('#btnClaude').firstChild.textContent = '복사 완료! Claude 앱에 붙여넣으세요'; } catch {}
    ta.remove();
  }
  setTimeout(() => { $('#btnClaude').firstChild.textContent = 'Claude에게 코칭 받기'; }, 3000);
};

// ---------- 기록 (IndexedDB, 기기 안에만 저장) ----------
const db = (() => {
  let p = null;
  const open = () => (p ??= new Promise((res, rej) => {
    const r = indexedDB.open('formcheck', 1);
    r.onupgradeneeded = () => r.result.createObjectStore('sets', { keyPath: 'id' });
    r.onsuccess = () => res(r.result);
    r.onerror = () => { p = null; rej(r.error); };
  }));
  const run = async (mode, fn) => {
    const d = await open();
    return new Promise((res, rej) => {
      const t = d.transaction('sets', mode);
      const req = fn(t.objectStore('sets'));
      t.oncomplete = () => res(req.result);
      t.onerror = t.onabort = () => rej(t.error);
    });
  };
  return {
    remove:id=>run('readwrite',s=>s.delete(id)),
    addMany:rows=>run('readwrite',s=>rows.map(r=>s.add(r)).at(-1)),
    put: (rec) => run('readwrite', (s) => s.put(rec)),
    all: () => run('readonly', (s) => s.getAll()),
    count: () => run('readonly', (s) => s.count()),
  };
})();

const num = (x, d = 3) => (Number.isFinite(x) ? round(x, d) : null);

// 기록 형식 v1 — 나중에 백업·클라우드로 그대로 내보낼 수 있게 순수 JSON만 담는다
function toRecord(A, source) {
  const S = A.summary;
  return {
    v: 2, kg:num($('#kg').valueAsNumber,2), coverage:num(A.coverage),
    id: crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}-${Math.random().toString(36).slice(2)}`,
    createdAt: new Date().toISOString(),
    ex: A.cfg.key, view: A.view, source, heightCm: A.heightCm, model: settings.model,
    count: S.count, avgScore: num(S.avgScore, 1), avgMcv: num(S.avgMcv), bestMcv: num(S.bestMcv), velLoss: num(S.velLoss, 1),
    reps: A.reps.map((r) => ({
      idx:r.idx, tStart:r.tStart, tBottom:r.tBottom, tEnd:r.tEnd, score: r.score, mcv: num(r.mcv), pv: num(r.pv), ecc: num(r.ecc, 2), con: num(r.con, 2),
      romCm: num(r.romCm, 1), minAng: num(r.minAng, 1), peakAng: num(r.peakAng, 1), maxLean: num(r.maxLean, 1),
      driftCm: num(r.driftCm, 1), thighMin: num(r.thighMin, 1), valgus: num(r.valgus, 2), hipFirst: num(r.hipFirst, 1),
      flags: r.flags.map((f) => ({ code: f.code, msg: f.msg })),
    })),
  };
}

async function saveSet(A, source) {
  const note=$('#savedNote');
  currentRecord=null; $('#editSet').hidden=true;$('#coach').textContent='';
  if(A.error||!A.reps.length){note.textContent='';return;}
  const record=toRecord(A,source);
  try{
    await db.put(record);
    if(lastResult!==A)return;
    currentRecord=record;$('#editSet').hidden=false;note.textContent='기기 저장 완료 · '+kgLabel(record.kg);
    const prev=(await db.all()).filter(r=>r.id!==record.id&&r.ex===record.ex&&r.view===record.view&&r.kg===record.kg&&r.v===2).sort((a,b)=>b.createdAt.localeCompare(a.createdAt))[0];
    if(lastResult!==A)return;
    const diff=prev?round(record.avgScore-prev.avgScore,1):0;
    $('#coach').textContent=(prev?'같은 방향·중량의 직전 세트 대비 '+(diff>0?'+':'')+diff+'점. ':'')+(A.summary.fixes[0]?.cue||'다음 세트도 같은 각도에서 촬영해 보세요.');
  }catch{if(lastResult===A)note.textContent='기기 저장 상태를 확인할 수 없어요.';}
}

const METRICS = {
  avgMcv: { name: '평균 속도', fmt: (v) => `${v.toFixed(2)} m/s` },
  avgScore: { name: '자세 점수', fmt: (v) => `${Math.round(v)}점` },
  velLoss: { name: '속도 손실', fmt: (v) => `${Math.round(v)}%` },
};
const dayKey = d => new Date(d).toLocaleDateString('sv-SE');
const kgLabel = kg => kg == null ? '중량 미입력' : kg+' kg';
const exportFile = (data,type,name) => {
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([data],{type})); a.download=name; a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),30000);
};
let currentRecord=null;
function entry(r,all) {
  const b=document.createElement('button'); b.className='entry';
  const score=document.createElement('strong'); score.textContent=Math.round(r.avgScore)+'점';
  const meta=document.createElement('div'); meta.className='meta';
  const no=all.filter(x=>x.ex===r.ex && dayKey(x.createdAt)===dayKey(r.createdAt) && x.createdAt<=r.createdAt).length;
  const time=new Date(r.createdAt).toLocaleTimeString('ko-KR',{hour:'2-digit',minute:'2-digit'});
  meta.textContent=time+' · '+no+'세트 · '+(r.view==='side'?'측면':'정면')+(r.avgMcv!=null?' · '+r.avgMcv.toFixed(2)+' m/s':'')+(r.rpe?' · RPE '+r.rpe:'')+' ›';
  b.append(score,EXERCISES[r.ex].name+' · '+kgLabel(r.kg)+' × '+r.count+'회',meta);
  b.onclick=()=>edit(r); return b;
}
async function refreshHistCount() {
  try {
    const all=(await db.all()).sort((a,b)=>b.createdAt.localeCompare(a.createdAt));
    const monday=new Date(); monday.setDate(monday.getDate()-(monday.getDay()+6)%7); monday.setHours(0,0,0,0);
    const week=all.filter(r=>new Date(r.createdAt)>=monday && new Date(r.createdAt)<=new Date());
    $('#weekly').innerHTML=week.length+' <small>세트</small>';
    $('#volume').textContent='총 볼륨 '+week.reduce((n,r)=>n+(r.kg||0)*r.count,0).toLocaleString()+' kg';
    $('#week').replaceChildren(...[...'월화수목금토일'].map((label,i)=>{
      const span=document.createElement('span'), date=new Date(monday); date.setDate(date.getDate()+i);
      span.textContent=label;
      span.classList.toggle('done',week.some(r=>dayKey(r.createdAt)===dayKey(date)));
      span.classList.toggle('today',dayKey(Date.now())===dayKey(date)); return span;
    }));
    $('#recent').replaceChildren(...all.slice(0,2).map(r=>entry(r,all)));
    if(!all.length) $('#recent').textContent='첫 세트를 분석하면 여기에 기록돼요.';
  } catch { $('#recent').textContent='이 브라우저에서는 기록을 열 수 없어요.'; }
}
refreshHistCount();
const editor=$('#editor');
function edit(r) {
  $('#editTitle').textContent=EXERCISES[r.ex].name+' · '+r.count+'회';
  $('#editDate').textContent=new Date(r.createdAt).toLocaleString('ko-KR')+' · '+(r.view==='side'?'측면':'정면');
  $('#rir').value=r.rir??''; $('#restSec').value=r.restSec??'';
  $('#editKg').value=r.kg??''; $('#rpe').value=r.rpe??''; $('#memo').value=r.memo||'';
  $('#repDetails').replaceChildren(...r.reps.map((rep,i)=>{
    const p=document.createElement('p');
    p.textContent=(i+1)+'회 · '+rep.score+'점 · '+(rep.mcv==null?'—':rep.mcv.toFixed(2)+' m/s')+' · '+rep.minAng+'° · '+rep.ecc+' / '+rep.con+'초 '+rep.flags.map(f=>f.msg).join(', ');
    return p;
  }));
  $('#editForm').onsubmit=async e=>{
    e.preventDefault();
    const updated={...r,rir:num($('#rir').valueAsNumber,0),restSec:num($('#restSec').valueAsNumber,0),kg:$('#editKg').valueAsNumber,rpe:$('#rpe').valueAsNumber,memo:$('#memo').value.trim()};
    if(!Number.isFinite(updated.kg)) updated.kg=null;
    if(!Number.isFinite(updated.rpe)) updated.rpe=null;
    try { await db.put(updated); saved(updated); } catch {alert('저장하지 못했어요.');}
  };
  $('#removeSet').onclick=async()=>{
    if(!confirm('이 세트를 삭제할까요? 삭제 후 되돌릴 수 없어요.'))return;
    try {await db.remove(r.id); saved(null);} catch {alert('삭제하지 못했어요.');}
  };
  function saved(next) {
    editor.close();
    if(currentRecord?.id===r.id) {
      currentRecord=next; $('#editSet').hidden=!next;
      $('#savedNote').textContent=next?'저장 완료 · '+kgLabel(next.kg):'기록에서 삭제했어요.';
      $('#coach').textContent='';
    }
    if(current==='history') loadHistory(); else refreshHistCount();
  }
  editor.showModal();
}
$('#editSet').onclick=()=>currentRecord && edit(currentRecord);
$('#closeEdit').onclick=()=>editor.close();
$('#backup').onclick=async()=>exportFile(JSON.stringify(await db.all()),'application/json','formcheck.json');
$('#csv').onclick=async()=>{
  const rows=(await db.all()).map(r=>[r.createdAt,r.ex,r.view,r.kg,r.count,r.rpe,r.avgScore,r.avgMcv,r.velLoss].join(','));
  exportFile(['date,exercise,view,kg,reps,RPE,score,m/s,loss%',...rows].join('\n'),'text/csv','formcheck.csv');
};
$('#restore').onclick=()=>$('#backupFile').click();
$('#backupFile').onchange=async e=>{
  const file=e.target.files[0]; e.target.value=''; if(!file)return;
  try {
    if(file.size>20000000)throw Error();
    const data=JSON.parse(await file.text());
    const isNum=n=>n==null||Number.isFinite(n);
    const valid=r=>[1,2].includes(r.v)&&Object.hasOwn(EXERCISES,r.ex)&&['side','front'].includes(r.view)&&
      typeof r.id==='string'&&typeof r.createdAt==='string'&&Number.isFinite(Date.parse(r.createdAt))&&
      [r.kg,r.rpe,r.avgScore,r.avgMcv,r.velLoss].every(isNum)&&Array.isArray(r.reps)&&r.count===r.reps.length&&
      r.reps.every(p=>isNum(p.mcv)&&Array.isArray(p.flags)&&p.flags.every(f=>typeof f.msg==='string'));
    if(!Array.isArray(data)||!data.every(valid)) throw Error();
    const ids=new Set((await db.all()).map(r=>r.id));
    const fresh=data.filter(r=>!ids.has(r.id)&&ids.add(r.id));
    if(fresh.length)await db.addMany(fresh);
    $('#storageStatus').textContent=fresh.length+'세트를 추가했어요.'; loadHistory();
  }catch{$('#storageStatus').textContent='복원 실패 · 폼체크 JSON 백업 파일을 확인해 주세요.';}
};
const hist={ex:settings.ex,m:'avgMcv',recs:[]};
async function loadHistory(){
  try{hist.recs=await db.all();renderHistory();}
  catch{$('#histList').textContent='기록을 불러오지 못했어요.';}
}
$('#btnHistory').onclick=()=>{hist.ex=settings.ex;show('history');loadHistory();};
$('#btnHistHome').onclick=()=>goHome();
$('#viewFilter').onchange=$('#weightFilter').onchange=()=>renderHistory();
function renderHistory() {
  for(const [id,key] of [['hExSeg','ex'],['hMetric','m']]){
    document.querySelectorAll('#'+id+' button').forEach(b=>{
      b.classList.toggle('on',b.dataset[key]===hist[key]);
      b.onclick=()=>{hist[key]=b.dataset[key];renderHistory();};
    });
  }
  const ex=hist.recs.filter(r=>r.ex===hist.ex).sort((a,b)=>a.createdAt.localeCompare(b.createdAt));
  const vf=$('#viewFilter'),wf=$('#weightFilter'), old=wf.value;
  if(ex.length&&!ex.some(r=>r.view===vf.value))vf.value=ex.at(-1).view;
  const sets=ex.filter(r=>r.view===vf.value);
  const weights=[...new Set(sets.map(r=>r.kg).filter(Number.isFinite))].sort((a,b)=>a-b);
  wf.replaceChildren(new Option('전체 중량',''),...weights.map(kg=>new Option(kgLabel(kg),String(kg))));
  if(weights.some(w=>String(w)===old))wf.value=old;
  const recs=sets.filter(r=>!wf.value||r.kg===Number(wf.value));
  $('#trendChart').hidden=recs.filter(r=>r[hist.m]!=null).length<2;
  $('#trendChart').classList.toggle('hidden',$('#trendChart').hidden);
  requestAnimationFrame(()=>drawTrend(recs));
  const weighted=recs.filter(r=>r.kg>0 && r.count>0 && r.ex!=='pushup');
  const estimates=weighted.filter(r=>r.count<=10).map(r=>r.count===1?r.kg:r.kg*(1+r.count/30));
  $('#best').textContent=weighted.length?'최고 중량 '+Math.max(...weighted.map(r=>r.kg))+' kg'+(estimates.length?' · 추정 1RM 최고 '+round(Math.max(...estimates),1)+' kg (Epley, 1~10회)':''):'';
  const list=$('#histList');list.replaceChildren();
  if(!recs.length){list.textContent='아직 '+EXERCISES[hist.ex].name+' 기록이 없어요.';return;}
  let day='';
  for(const r of recs.reverse()){
    if($('#calendar').value && dayKey(r.createdAt)!==$('#calendar').value)continue;
    const d=dayKey(r.createdAt);
    if(d!==day){const h=document.createElement('li');h.className='day';h.textContent=d;list.append(h);day=d;}
    const li=document.createElement('li');li.append(entry(r,ex));list.append(li);
  }
  if(!list.children.length)list.textContent="선택한 날짜의 기록이 없어요.";
}


$('#calendar').onchange=()=>renderHistory();
$('#clearDate').onclick=()=>{$('#calendar').value='';renderHistory();};
function drawTrend(recs) {
  const c = $('#trendChart'); const { ctx, w, h } = sizeCanvas(c); ctx.clearRect(0, 0, w, h);
  const M = METRICS[hist.m];
  const pts = recs.filter((r) => r[hist.m] != null).slice(-30);
  $('#trendNote').textContent = pts.length < 2 ? '2세트 이상 쌓이면 추세가 보여요.' : `최근 ${pts.length}세트의 ${M.name}`;
  if (pts.length < 2) return;
  const vals = pts.map((r) => r[hist.m]);
  let lo = Math.min(...vals), hi = Math.max(...vals);
  const span = hi - lo || Math.abs(hi) * 0.1 || 1;
  lo -= span * 0.15; hi += span * 0.15;
  if (hist.m !== 'avgMcv') lo = Math.max(0, lo);
  if (hist.m === 'avgScore') hi = Math.min(100, hi);
  const pad = { l: 52, r: 12, t: 10, b: 22 };
  const X = (i) => pad.l + (i / (pts.length - 1)) * (w - pad.l - pad.r);
  const Y = (v) => pad.t + (1 - (v - lo) / (hi - lo)) * (h - pad.t - pad.b);
  ctx.font = '10px -apple-system, sans-serif'; ctx.textAlign = 'right';
  for (let k = 0; k <= 2; k++) {
    const v = lo + ((hi - lo) * k) / 2;
    ctx.strokeStyle = '#2a303a'; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(pad.l, Y(v)); ctx.lineTo(w - pad.r, Y(v)); ctx.stroke();
    ctx.fillStyle = '#8b95a3'; ctx.fillText(M.fmt(v), pad.l - 4, Y(v) + 3);
  }
  ctx.strokeStyle = '#c6ff3d'; ctx.lineWidth = 2; ctx.lineJoin = 'round'; ctx.beginPath();
  vals.forEach((v, i) => (i ? ctx.lineTo(X(i), Y(v)) : ctx.moveTo(X(i), Y(v))));
  ctx.stroke();
  vals.forEach((v, i) => {
    ctx.fillStyle = hist.m === 'avgScore' ? scoreHex(v) : '#c6ff3d';
    ctx.beginPath(); ctx.arc(X(i), Y(v), 3.5, 0, Math.PI * 2); ctx.fill();
  });
  const md = (r) => { const d = new Date(r.createdAt); return `${d.getMonth() + 1}/${d.getDate()}`; };
  ctx.fillStyle = '#8b95a3';
  ctx.textAlign = 'left'; ctx.fillText(md(pts[0]), pad.l, h - 6);
  ctx.textAlign = 'right'; ctx.fillText(md(pts[pts.length - 1]), w - pad.r, h - 6);
}

// ---------- 인터벌 타이머 ----------
const TIMER_PREP = 5;
const PH = { prep: '준비', work: '운동', rest: '휴식', done: '완료' };
const tm = { phases: [], i: 0, endAt: 0, remain: 0, running: false, iv: 0, ac: null, wake: null, lastBeep: -1 };
const fmtT = (s) => `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;

// 타이머 소리 합성 (순수 함수, 샘플 배열을 돌려줌). 운동 = 링 종 2번, 휴식 = 낮은 2음 차임, 카운트 = 우드블록, 완료 = 종 3번
function synthSound(kind, sr) {
  let seed = 7;
  const rnd = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296) * 2 - 1;
  const len = { tick: 0.12, work: 1.9, rest: 1.6, done: 2.6 }[kind];
  const out = new Float32Array(Math.ceil(len * sr));
  const atk = Math.max(1, Math.floor(0.002 * sr));
  const tone = (t0, f, a, tau, det) => {
    const s0 = Math.floor(t0 * sr);
    for (let i = 0; s0 + i < out.length; i++) {
      const t = i / sr, env = Math.min(1, i / atk) * Math.exp(-t / tau);
      if (env < 1e-4 && i > atk) break;
      out[s0 + i] += a * env * 0.5 * (Math.sin(2 * Math.PI * (f - det) * t) + Math.sin(2 * Math.PI * (f + det) * t));
    }
  };
  const click = (t0, a, tau, k) => {
    const s0 = Math.floor(t0 * sr); let y = 0;
    for (let i = 0; s0 + i < out.length; i++) {
      const env = Math.exp(-i / sr / tau); if (env < 1e-4) break;
      y += k * (rnd() - y); out[s0 + i] += a * env * y;
    }
  };
  const bell = (t0, f0, g) => {
    for (const [r, a, tau] of [[1, 1, 1.1], [2.76, 0.45, 0.55], [5.4, 0.2, 0.28], [8.93, 0.1, 0.15]]) tone(t0, f0 * r, a * g, tau, 1.2 * r);
    click(t0, 0.35 * g, 0.004, 0.6);
  };
  if (kind === 'tick') { tone(0, 1250, 0.9, 0.03, 0); tone(0, 2900, 0.35, 0.015, 0); click(0, 0.5, 0.006, 0.5); }
  if (kind === 'work') { bell(0, 880, 1); bell(0.28, 880, 0.9); }
  if (kind === 'rest') {
    for (const [r, a, tau] of [[1, 1, 1.0], [2, 0.3, 0.5], [3, 0.12, 0.3]]) tone(0, 587.3 * r, 0.8 * a, tau, 0.8 * r);
    for (const [r, a, tau] of [[1, 1, 1.0], [2, 0.3, 0.5], [3, 0.12, 0.3]]) tone(0.2, 440 * r, 0.7 * a, tau, 0.6 * r);
  }
  if (kind === 'done') { bell(0, 880, 1); bell(0.3, 880, 0.9); bell(0.6, 880, 1); }
  let peak = 0; for (const v of out) peak = Math.max(peak, Math.abs(v));
  if (peak > 0) for (let i = 0; i < out.length; i++) out[i] *= 0.85 / peak;
  return out;
}

function soundBuf(kind) {
  const ac = tm.ac; tm.buf ??= {};
  if (!tm.buf[kind]) {
    const d = synthSound(kind, ac.sampleRate), b = ac.createBuffer(1, d.length, ac.sampleRate);
    b.getChannelData(0).set(d); tm.buf[kind] = b;
  }
  return tm.buf[kind];
}
function playSound(kind) {
  const ac = tm.ac; if (!ac) return;
  const s = ac.createBufferSource(); s.buffer = soundBuf(kind); s.connect(ac.destination); s.start();
}
async function requestWake() { try { tm.wake = await navigator.wakeLock?.request('screen'); } catch { tm.wake = null; } }
function releaseWake() { try { tm.wake?.release(); } catch {} tm.wake = null; }

function tPlan() {
  const P = [{ k: 'prep', d: TIMER_PREP, r: 1 }];
  for (let r = 1; r <= settings.tRounds; r++) {
    P.push({ k: 'work', d: settings.tWork, r });
    if (r < settings.tRounds && settings.tRest > 0) P.push({ k: 'rest', d: settings.tRest, r });
  }
  return P;
}

function tRender(left) {
  const p = tm.phases[tm.i];
  $('#tClock').className = `tclock ${p ? p.k : ''}`;
  $('#tPhase').textContent = p ? PH[p.k] : PH.done;
  $('#tTime').textContent = fmtT(p ? Math.ceil(left / 1000) : 0);
  $('#tRound').textContent = !p ? `${settings.tRounds}라운드 완료` : p.k === 'prep' ? `총 ${settings.tRounds}라운드` : `라운드 ${p.r} / ${settings.tRounds}`;
  $('#tProg').style.width = p ? `${Math.max(0, Math.min(100, (1 - left / (p.d * 1000)) * 100))}%` : '100%';
}

function tReset() {
  clearInterval(tm.iv); tm.running = false;
  tm.phases = tPlan(); tm.i = 0; tm.remain = tm.phases[0].d * 1000; tm.lastBeep = -1;
  $('#btnTStart').textContent = '시작';
  $('#btnTReset').classList.add('hidden'); $('#tSetup').classList.remove('hidden');
  const total = settings.tWork * settings.tRounds + settings.tRest * (settings.tRounds - 1);
  $('#tTotal').textContent = `총 ${fmtT(total)} (준비 ${TIMER_PREP}초 제외)`;
  tRender(tm.remain); releaseWake();
}

function tFinish() {
  clearInterval(tm.iv); tm.running = false; tm.i = tm.phases.length;
  playSound('done'); tRender(0);
  $('#btnTStart').textContent = '다시 시작';
  $('#btnTReset').classList.add('hidden'); $('#tSetup').classList.remove('hidden');
  releaseWake();
}

function tTick() {
  const now = Date.now();
  let left = tm.endAt - now;
  while (left <= 0) {
    tm.i++;
    const p = tm.phases[tm.i];
    if (!p) { tFinish(); return; }
    tm.endAt += p.d * 1000; left = tm.endAt - now; tm.lastBeep = -1;
    playSound(p.k === 'work' ? 'work' : 'rest');
  }
  const s = Math.ceil(left / 1000);
  if (s >= 1 && s <= 3 && s !== tm.lastBeep) { tm.lastBeep = s; playSound('tick'); }
  tRender(left);
}

function bindTimer() {
  for (const [id, k, lo, hi] of [['#tWork', 'tWork', 5, 3600], ['#tRest', 'tRest', 0, 3600], ['#tRounds', 'tRounds', 1, 99]]) {
    $(id).value = settings[k];
    $(id).onchange = (e) => {
      const v = Math.round(+e.target.value);
      if (v >= lo && v <= hi) { settings[k] = v; save(); } else e.target.value = settings[k];
      tReset();
    };
  }
}

$('#btnTimer').onclick = () => { if(current==='timer')return;bindTimer(); tReset(); show('timer'); };
function goHome(){show('home');refreshHistCount();}
$('#btnTimerHome').onclick=$('#navHome').onclick=$('#apply').onclick=goHome;
$('#prefs').onclick=$('#navSettings').onclick=()=>show('settings');
$('#allSets').onclick=()=>$('#btnHistory').click();
show('home');
$('#btnTReset').onclick = () => tReset();
$('#btnTStart').onclick = () => {
  if (!tm.ac) { const AC = window.AudioContext || window.webkitAudioContext; if (AC) tm.ac = new AC(); }
  tm.ac?.resume?.();
  if (tm.ac) ['tick', 'work', 'rest', 'done'].forEach(soundBuf);
  if (tm.running) {
    tm.remain = tm.endAt - Date.now(); tm.running = false; clearInterval(tm.iv);
    $('#btnTStart').textContent = '계속'; releaseWake(); return;
  }
  if (tm.i >= tm.phases.length) tReset();
  tm.endAt = Date.now() + tm.remain; tm.running = true;
  $('#btnTStart').textContent = '일시정지';
  $('#btnTReset').classList.remove('hidden'); $('#tSetup').classList.add('hidden');
  tm.iv = setInterval(tTick, 200); tTick(); requestWake();
};
document.addEventListener('visibilitychange', () => {
  if (document.visibilityState === 'visible' && tm.running) { requestWake(); tTick(); }
});

if (location.search.includes('debug')) window.__fc = { renderResult, analyze, saveSet, db };

// ---------- 설치 ----------
if ('serviceWorker' in navigator) navigator.serviceWorker.register('./sw.js?v=2.1',{updateViaCache:'none'}).catch(() => {});
const standalone = matchMedia('(display-mode: standalone)').matches || navigator.standalone;
if (!standalone) {
  const ios = /iphone|ipad|ipod/i.test(navigator.userAgent);
  $('#installHint').textContent = ios
    ? '설치: Safari 공유 버튼 → "홈 화면에 추가"'
    : '설치: 브라우저 메뉴 → "홈 화면에 추가" 또는 "앱 설치"';
}
const scoreHex = (s) => (s >= 85 ? '#4ade80' : s >= 70 ? '#fbbf24' : '#f87171');

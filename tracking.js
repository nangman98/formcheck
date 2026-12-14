// Match a user-selected, textured plate hub. Never replace pose metrics.
export function match(gray,w,h,template,x,y,radius=16) {
  let best=Infinity,point=null;
  const n=Math.sqrt(template.length),r=(n-1)/2;
  for(let j=Math.max(r,y-radius);j<=Math.min(h-1-r,y+radius);j++){
    for(let i=Math.max(r,x-radius);i<=Math.min(w-1-r,x+radius);i++){
      let d=0,k=0;
      for(let v=-r;v<=r;v++)for(let u=-r;u<=r;u++)d+=Math.abs(gray[(j+v)*w+i+u]-template[k++]);
      d=d/template.length+.12*Math.hypot(i-x,j-y);
      if(d<best){best=d;point={x:i,y:j};}
    }
  }
  return best<28?point:null;
}
export function setupTracker(root,v,A,mirrored) {
  let active=true, mode=0,center,trail=[],job=0;
  root.replaceChildren();
  if(!v||A.view!=='side'||A.cfg.key==='pushup'||!A.reps.length)return ()=>{};
  root.innerHTML='<details><summary>원판 추적 · 실험 기능</summary><p>원판이 선명하게 보이는 반복을 고르세요. 원판 지름을 확인하고 중심과 가장자리를 차례로 누르세요.</p><select aria-label="추적 반복"></select> <input type="number" aria-label="원판 지름 cm" min="5" max="100" value="45"> cm <button class="chip">위치 지정</button><canvas style="width:100%;display:block;margin-top:10px"></canvas><p role="status"></p></details>';
  const [select,input,btn,canvas,msg]=['select','input','button','canvas','[role]'].map(s=>root.querySelector(s));
  A.reps.forEach(r=>select.add(new Option(r.idx+'회',r.idx-1)));
  const ctx=canvas.getContext('2d',{willReadFrequently:true});
  const w=canvas.width=Math.round(420*A.W/Math.max(A.W,A.H)),h=canvas.height=Math.round(420*A.H/Math.max(A.W,A.H));
  canvas.style.display='none';
  if(mirrored)canvas.style.transform='scaleX(-1)';
  const src=document.createElement('video');src.muted=true;src.playsInline=true;src.src=v.src;
  const frame=async(t,id)=>{
    await new Promise((res,rej)=>{
      const timer=setTimeout(()=>{src.onseeked=null;rej(Error());},3500);
      src.onseeked=()=>{clearTimeout(timer);res();};src.currentTime=t;
    });
    if(!active||id!==job)throw Error();
    ctx.drawImage(src,0,0,w,h);
    const rgba=ctx.getImageData(0,0,w,h).data,gray=new Uint8Array(w*h);
    for(let i=0;i<gray.length;i++)gray[i]=rgba[4*i+1];
    return gray;
  };
  function draw(){
    ctx.strokeStyle='#c6ff3d';ctx.lineWidth=2;ctx.beginPath();
    trail.forEach((p,i)=>i?ctx.lineTo(p.x,p.y):ctx.moveTo(p.x,p.y));ctx.stroke();
    const p=trail.at(-1);ctx.beginPath();ctx.arc(p.x,p.y,5,0,7);ctx.stroke();
  }
  let rep,initial;
  function clear(){job++;mode=0;canvas.style.display='none';msg.textContent='';}
  input.onchange=select.onchange=clear;
  const failed=id=>{if(active&&id===job)msg.textContent='추적 중단 · 선명하고 대비가 높은 중심을 다시 선택해 주세요.';};
  btn.onclick=async()=>{
    if(!input.value||!input.reportValidity())return;
    clear();const id=job;rep=A.reps[+select.value];v.pause();
    try{
      initial=await frame(rep.tBottom,id);canvas.style.display='block';mode=1;msg.textContent='원판 중심을 누르세요.';
    }catch{failed(id);}
  };
  canvas.onclick=async e=>{
    if(!mode)return;
    const box=canvas.getBoundingClientRect(),ratio=(e.clientX-box.left)/box.width;
    const x=Math.round((mirrored?1-ratio:ratio)*w),y=Math.round((e.clientY-box.top)/box.height);
    if(mode===1){
      if(x<7||x>=w-7||y<7||y>=h-7)return;
      center={x,y};trail=[center];draw();mode=2;msg.textContent='원판 가장자리를 누르세요.';return;
    }
    const radius=Math.hypot(center.x-x,center.y-y);
    if(radius<10){msg.textContent='중심에서 더 먼 가장자리를 눌러 주세요.';return;}
    const scale=+input.value/(200*radius),id=job,patch=[];
    for(let j=-7;j<=7;j++)for(let i=-7;i<=7;i++)patch.push(initial[(center.y+j)*w+center.x+i]);
    mode=0;if(Math.max(...patch)-Math.min(...patch)<35)return failed(id);
    msg.textContent='올리는 구간 추적 중…';
    try{
      const n=Math.ceil(rep.con*20);
      for(let i=1;i<=n;i++){
        const gray=await frame(rep.tBottom+rep.con*i/n,id),p=trail.at(-1);
        const next=match(gray,w,h,patch,p.x,p.y);
        if(!next)return failed(id);
        trail.push(next);draw();
      }
      const speed=(center.y-trail.at(-1).y)*scale/rep.con;
      if(speed<=0)return failed(id);
      msg.textContent='원판 중심 추정 '+speed.toFixed(2)+' m/s · 선이 원판을 따라갔는지 확인하세요. 기록과 점수에는 반영하지 않아요.';
    }catch{failed(id);}
  };
  return ()=>{active=false;job++;src.removeAttribute('src');src.load();};
}

import test from 'node:test';
import assert from 'node:assert/strict';
import {analyze,EXERCISES,RepCounter,detectReps} from './analysis.js';
import {match} from './tracking.js';
function signal(samples,exercise='squat'){
  const cfg=EXERCISES[exercise],counter=new RepCounter(cfg);
  const frames=samples.map(([t,s])=>{counter.push(s,t,50);return {t,[cfg.signal]:s};});
  const reps=detectReps(frames,cfg);
  assert.equal(counter.count,reps.length);
  return reps.length;
}
test('partial start',()=>assert.equal(signal([[0,140],[.2,145],[.4,150],[.6,160]]),0));
test('brief spikes',()=>assert.equal(signal([[0,170],[.05,115],[.1,160]]),0));
test('missing interval',()=>assert.equal(signal([[0,170],[.3,100],[1.2,165]]),0));
test('deadlift starts at floor',()=>assert.equal(signal([[0,80],[.3,120],[.6,170]],'deadlift'),1));
test('bench and pushup',()=>{for(const k of ['bench','pushup'])assert.equal(signal([[0,170],[.3,90],[.6,170]],k),1);});
function squat(v){
  const frames=Array.from({length:81},(_,i)=>{
    const a=(5+80*Math.abs(i-40)/40)*Math.PI/180;
    const lm=Array.from({length:33},()=>({x:200,y:500,v}));
    for(let j of [0,1]){
      lm[25+j].y=400;
      lm[23+j].y=400-100*Math.sin(a);lm[23+j].x=200-100*Math.cos(a);
      lm[11+j].y=lm[23+j].y-155;
    }
    return {t:i/30,lm};
  });
  return analyze(frames,400,600,'squat',175);
}
test('low visibility rejected',()=>assert.ok(squat(.01).error));
test('near parallel is not below parallel',()=>{
  const a=squat(.95);assert.equal(a.coverage,1);assert.equal(a.reps.length,1);
  assert.ok(a.reps[0].thighMin>0);assert.ok(!a.summary.strengths.join('').includes('평행 이하'));
});
test('plate center translation and loss',()=>{
  const gray=new Uint8Array(40*40),patch=Array.from({length:225},(_,i)=>i%2?130:255);
  patch.forEach((p,i)=>gray[(10+Math.floor(i/15))*40+12+i%15]=p);
  assert.deepEqual(match(gray,40,40,patch,20,24),{x:19,y:17});
  assert.equal(match(gray.fill(0),40,40,patch,20,24),null);
});

// 폼체크 분석 엔진 — MediaPipe Pose 33개 랜드마크(픽셀 좌표)를 받아
// 반복 검출, 관절 각도, 바 경로, 속도(VBT), 자세 점수를 계산한다.
// 브라우저와 Node 양쪽에서 동작하는 순수 함수 모듈.

export const EXERCISES = {
  squat: {
    key: 'squat', name: '스쿼트', signal: 'knee', signalName: '무릎 각도',
    down: 125, up: 155, bar: 'shoulder', scaleBy: 'leg',
  },
  deadlift: {
    key: 'deadlift', name: '데드리프트', signal: 'hip', signalName: '고관절 각도',
    down: 125, up: 155, bar: 'wrist', scaleBy: 'leg',
  },
  pushup: {key:'pushup', name:'푸시업', signal:'elbow', signalName:'팔꿈치 각도',
    down:110, up:150, bar:'shoulder', scaleBy:'arm'},
  bench: {
    key: 'bench', name: '벤치프레스', signal: 'elbow', signalName: '팔꿈치 각도',
    down: 110, up: 145, bar: 'wrist', scaleBy: 'arm',
  },
};

export const SKELETON = [
  [11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24],
  [23, 25], [25, 27], [24, 26], [26, 28], [27, 29], [29, 31], [27, 31], [28, 30], [30, 32], [28, 32],
];

const L_IDX = [11, 13, 15, 23, 25, 27, 29, 31];
const deg = (r) => (r * 180) / Math.PI;
const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
const mid = (a, b) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, v: Math.min(a.v, b.v) });

export const round = (x, d = 0) => {
  if (!Number.isFinite(x)) return NaN;
  const p = 10 ** d;
  return Math.round(x * p) / p;
};

export function angle(a, b, c) {
  const v1x = a.x - b.x, v1y = a.y - b.y, v2x = c.x - b.x, v2y = c.y - b.y;
  const d = Math.hypot(v1x, v1y) * Math.hypot(v2x, v2y);
  if (!d) return NaN;
  return deg(Math.acos(Math.max(-1, Math.min(1, (v1x * v2x + v1y * v2y) / d))));
}

export function pct(arr, q) {
  const s = arr.filter(Number.isFinite).sort((a, b) => a - b);
  if (!s.length) return NaN;
  const i = Math.min(s.length - 1, Math.max(0, Math.round(q * (s.length - 1))));
  return s[i];
}

const mean = (arr) => {
  const s = arr.filter(Number.isFinite);
  return s.length ? s.reduce((a, b) => a + b, 0) / s.length : NaN;
};

export function toPx(lms, W, H) {
  return lms.map((l) => ({ x: l.x * W, y: l.y * H, v: l.visibility ?? 1 }));
}

export function chooseSide(frames) {
  let l = 0, r = 0;
  for (const f of frames) {
    if (!f.lm) continue;
    for (const i of L_IDX) { l += f.lm[i].v; r += f.lm[i + 1].v; }
  }
  return l >= r ? 'L' : 'R';
}

export function smoothFrames(valid, w = 2) {
  const n = valid.length;
  return valid.map((f, i) => {
    const lo = Math.max(0, i - w), hi = Math.min(n - 1, i + w);
    const lm = f.lm.map((_, j) => {
      let sx = 0, sy = 0, sv = 0, c = 0;
      for (let k = lo; k <= hi; k++) {
        const p = valid[k].lm[j];
        sx += p.x; sy += p.y; sv += p.v; c++;
      }
      return { x: sx / c, y: sy / c, v: sv / c };
    });
    return { t: f.t, lm };
  });
}

export function detectView(S) {
  const r = S.map((f) => {
    const lm = f.lm;
    const sw = Math.abs(lm[11].x - lm[12].x);
    const tl = dist(mid(lm[11], lm[12]), mid(lm[23], lm[24]));
    return tl > 0 ? sw / tl : NaN;
  });
  return pct(r, 0.5) > 0.45 ? 'front' : 'side';
}

export function frameFeatures(lm, side, view, cfg) {
  const o = side === 'L' ? 0 : 1;
  const P = (i) => lm[i + o];
  const sh = P(11), el = P(13), wr = P(15), hip = P(23), kn = P(25), an = P(27), heel = P(29), toe = P(31);
  const knee = angle(hip, kn, an);
  const hipA = angle(sh, hip, kn);
  const elbow = angle(sh, el, wr);
  const lean = deg(Math.atan2(Math.abs(sh.x - hip.x), hip.y - sh.y));
  const thigh = deg(Math.atan2(kn.y - hip.y, Math.abs(kn.x - hip.x)));
  let bar;
  if (cfg.bar === 'shoulder') bar = view === 'front' ? mid(lm[11], lm[12]) : sh;
  else bar = view === 'front' ? mid(lm[15], lm[16]) : wr;
  const midX = view === 'front' ? (lm[27].x + lm[28].x) / 2 : (heel.x + toe.x) / 2;
  return {
    bodyLine: angle(sh,hip,an), footOK: heel.v >= .55 && toe.v >= .55,
    knee, hip: hipA, elbow, lean, thigh,
    barX: bar.x, barY: bar.y, midX,
    kneeW: Math.abs(lm[25].x - lm[26].x),
    ankleW: Math.abs(lm[27].x - lm[28].x),
    segLeg: dist(hip, kn) + dist(kn, an) + dist(sh, hip),
    segArm: dist(sh, el) + dist(el, wr),
  };
}

// Both counters use identical timing and angle thresholds. A gap breaks a rep.
export class RepCounter {
  constructor(cfg) { this.cfg = cfg; this.count = 0; this.reset(); }
  reset() { this.last = null; this.top = null; this.low = null; this.bottom = null; }
  push(s, t, barY, i = 0) {
    if (!Number.isFinite(s) || !Number.isFinite(t)) { this.reset(); return null; }
    if (this.last != null && (t - this.last > 0.45 || t < this.last)) this.reset();
    this.last = t;
    const point = { s, t, barY, i };
    if (s >= this.cfg.up) {
      let hit = null;
      if (this.low && t - (this.top || this.low).t >= 0.4 && t - this.bottom.t >= 0.12) {
        hit = { count: ++this.count, con:t-this.bottom.t, dy:this.bottom.barY-barY,
          s:(this.top || this.low).i, b:this.bottom.i, e:i };
      }
      this.top = point; this.low = this.bottom = null;
      return hit;
    }
    if (s <= this.cfg.down && (this.top || this.cfg.key === 'deadlift')) {
      this.low ??= point;
      if (!this.bottom || s < this.bottom.s) this.bottom = point;
    }
    return null;
  }
}

export function detectReps(F, cfg) {
  const counter = new RepCounter(cfg), reps = [];
  F.forEach((f,i) => {
    const hit = counter.push(f[cfg.signal], f.t, f.barY, i);
    if (hit) reps.push({s:hit.s,b:hit.b,e:hit.e});
  });
  return reps;
}

export function visible(lm, cfg, side, W, H, view='side') {
  if (!lm) return false;
  const indices = cfg.scaleBy === 'arm' ? [11,13,15] : [11,23,25,27];
  if (cfg.key === 'deadlift') indices.push(15);
  if (cfg.key === 'pushup') indices.push(23,27);
  const valid = j => {
    const p = lm[j];
    return p && p.v >= 0.55 && p.x >= 0 && p.x <= W && p.y >= 0 && p.y <= H;
  };
  return indices.every(j => valid(j + (side === 'R' ? 1 : 0))) &&
    (view !== 'front' || [25,26,27,28].every(valid));
}

function idxAtTime(F, from, to, t) {
  for (let k = from; k <= to; k++) if (F[k].t >= t) return k;
  return to;
}

function repMetrics(F, r, cfg, view, pxm, i) {
  const fs = F[r.s], fb = F[r.b], fe = F[r.e];
  const ecc = fb.t - fs.t;
  const con = fe.t - fb.t;
  const dispM = (fb.barY - fe.barY) / pxm;
  const mcv = con > 0.05 && dispM > 0 ? dispM / con : NaN;

  let pv = 0;
  for (let k = r.b + 3; k <= r.e; k++) {
    const dt = F[k].t - F[k - 3].t;
    if (dt > 0) pv = Math.max(pv, (F[k - 3].barY - F[k].barY) / pxm / dt);
  }

  const range = F.slice(r.s, r.e + 1);
  const conRange = F.slice(r.b, r.e + 1);
  const minAng = fb[cfg.signal];
  const peakAng = Math.max(...F.slice(r.e,r.e+15).filter(f=>f.t-fe.t<=0.35).map(f=>f[cfg.signal]));
  const maxLean = Math.max(...range.map((f) => f.lean));
  const driftCm = range.every(f => f.footOK) ? (Math.max(...conRange.map((f) => Math.abs(f.barX - f.midX))) / pxm) * 100 : NaN;
  const thighMin = Math.min(...range.map((f) => f.thigh));
  const vlo = Math.max(r.s, r.b - 3), vhi = Math.min(r.e, r.b + 3);
  const valgus = Math.min(...F.slice(vlo, vhi + 1).map((f) => (f.ankleW > 1 ? f.kneeW / f.ankleW : Infinity)));
  const k1 = idxAtTime(F, r.b, r.e, fb.t + con / 3);
  const hipFirst = F[k1].lean - fb.lean;

  const flags = [];
  const side = view === 'side';
  if (cfg.key === 'squat') {
    if (side && thighMin > 8) flags.push({ code: 'depth', ded: thighMin > 20 ? 25 : 15, msg: `깊이 부족 (허벅지가 수평보다 ${round(thighMin)}° 위)` });
    if (side && maxLean > 55) flags.push({ code: 'lean', ded: 10, msg: `상체가 많이 숙여짐 (최대 ${round(maxLean)}°)` });
    if (side && driftCm > 8) flags.push({ code: 'drift', ded: 10, msg: `추정 경로가 발 중앙에서 ${round(driftCm)}cm 벗어남` });
    if (!side && valgus < 0.85) flags.push({ code: 'valgus', ded: 15, msg: `무릎이 안쪽으로 모임 (무릎/발목 간격 ${round(valgus, 2)})` });
  } else if (cfg.key === 'deadlift') {
    if (side && driftCm > 5) flags.push({ code: 'drift', ded: driftCm > 8 ? 20 : 10, msg: `추정 경로가 발 중앙에서 ${round(driftCm)}cm 멀어짐` });
    if (side && hipFirst > 7) flags.push({ code: 'hipFirst', ded: 15, msg: `엉덩이가 먼저 올라감 (초반 상체 +${round(hipFirst)}°)` });
    if (peakAng < 165) flags.push({ code: 'lockout', ded: 10, msg: `락아웃 불완전 (고관절 ${round(peakAng)}°)` });
  } else if (cfg.scaleBy === 'arm') {
    if (cfg.key==='pushup' && range.some(f=>f.bodyLine<155))
      flags.push({ code:'line',ded:15,msg:'어깨·골반·발목 정렬 확인' });
    if (minAng > 95) flags.push({ code: 'rom', ded: 15, msg: `가동범위 부족 (팔꿈치 최소 ${round(minAng)}°)` });
    if (peakAng < 160) flags.push({ code: 'lockout', ded: 10, msg: `락아웃 불완전 (팔꿈치 ${round(peakAng)}°)` });
  }
  const score = Math.max(0, 100 - flags.reduce((a, f) => a + f.ded, 0));

  return {
    idx: i + 1, s: r.s, b: r.b, e: r.e,
    tStart: fs.t, tBottom: fb.t, tEnd: fe.t,
    ecc, con, mcv, pv, romCm: Math.abs(dispM) * 100,
    minAng, peakAng, maxLean, driftCm, thighMin, valgus, hipFirst,
    flags, score,
  };
}

const CUES = {
  line: ['몸통 정렬','측면 영상에서 어깨와 발목을 잇는 선에 골반이 있는지 확인하세요.'],
  depth: ['깊이 부족', '박스 스쿼트나 템포 스쿼트로 허벅지가 수평 아래로 내려가는 감각 익히기'],
  lean: ['상체 과도한 숙임', '가슴을 세우고 무게중심을 발 중앙에 두기'],
  drift: ['추정 경로 이탈', null],
  valgus: ['무릎 모임', '올라올 때 무릎을 발끝 방향으로 밀어내기'],
  hipFirst: ['엉덩이 먼저 상승', '바닥을 다리로 밀어낸다는 느낌으로, 가슴과 엉덩이가 같이 올라오게'],
  lockout: ['락아웃 불완전', null],
  rom: ['가동범위 부족', '바가 가슴에 닿을 때까지 내린 뒤 올리기'],
};

function cueFor(code, key) {
  if (code === 'drift') return key === 'deadlift'
    ? '광배근에 힘을 주고 바를 정강이·허벅지에 붙여 끌어올리기'
    : '바를 발 중앙 위에서 수직으로 내리고 올리기';
  if (key==='pushup' && code==='rom') return '가장 낮은 구간의 팔꿈치 각도를 영상으로 확인하세요.';
  if (code === 'lockout') return key === 'bench' || key === 'pushup' ? '마지막에 팔꿈치를 끝까지 펴기' : '끝에서 엉덩이를 끝까지 밀어 넣고 똑바로 서기';
  return CUES[code][1];
}

function summarize(reps, cfg, view) {
  const count = reps.length;
  const sum = { count, view, strengths: [], fixes: [] };
  if (!count) return sum;
  sum.avgScore = mean(reps.map((r) => r.score));
  const mcvs = reps.map((r) => r.mcv);
  sum.avgMcv = mean(mcvs);
  sum.bestMcv = Math.max(...mcvs.filter(Number.isFinite));
  if (count >= 3) {
    const ref = Math.max(...mcvs.slice(0, 2).filter(Number.isFinite));
    const last = mcvs[count - 1];
    sum.velLoss = ref > 0 && Number.isFinite(last) ? Math.max(0, ((ref - last) / ref) * 100) : NaN;
    if (Number.isFinite(sum.velLoss)) {
      if (sum.velLoss >= 30) sum.fatigue = `속도 손실 ${round(sum.velLoss)}% — 피로가 많이 쌓였어요. 근력이 목적이면 세트를 더 일찍 끝내도 좋아요.`;
      else if (sum.velLoss >= 20) sum.fatigue = `속도 손실 ${round(sum.velLoss)}% — 근력 훈련에서 흔히 세트를 끊는 구간이에요.`;
      else sum.fatigue = `속도 손실 ${round(sum.velLoss)}% — 마지막 반복까지 속도를 잘 유지했어요.`;
    }
  }
  const agg = {};
  for (const r of reps) for (const f of r.flags) agg[f.code] = (agg[f.code] || 0) + 1;
  for (const [code, n] of Object.entries(agg)) {
    sum.fixes.push({ code, n, title: CUES[code][0], cue: cueFor(code, cfg.key) });
  }
  sum.fixes.sort((a, b) => b.n - a.n);

  const side = view === 'side';
  const avgDrift = mean(reps.map((r) => r.driftCm));
  if (cfg.key === 'squat') {
    if (side && reps.every(r=>r.thighMin<=0)) sum.strengths.push('모든 반복에서 평행 이하 깊이로 추정');
    else if (side && !agg.depth) sum.strengths.push('수평 근처까지 내려갔어요. 경계 구간은 영상으로 확인해 주세요.');
    if (side && !agg.drift && reps.every(r=>Number.isFinite(r.driftCm))) sum.strengths.push(`어깨가 발 중앙 근처에 위치 (평균 이탈 ${round(avgDrift)}cm)`);
    if (side && !agg.lean) sum.strengths.push('상체 각도 안정적');
    if (!side && !agg.valgus) sum.strengths.push('무릎이 안쪽으로 모이지 않음');
  } else if (cfg.key === 'deadlift') {
    if (side && !agg.drift && reps.every(r=>Number.isFinite(r.driftCm))) sum.strengths.push(`손목이 발 중앙 근처에 위치 (평균 이탈 ${round(avgDrift)}cm)`);
    if (side && !agg.hipFirst) sum.strengths.push('엉덩이와 가슴이 같이 올라오는 좋은 타이밍');
    if (!agg.lockout) sum.strengths.push('매 반복 락아웃 완료');
  } else if (cfg.scaleBy === 'arm') {
    if (!agg.rom) sum.strengths.push('충분한 가동범위');
    if (!agg.lockout) sum.strengths.push('매 반복 락아웃 완료');
  }
  return sum;
}

export function analyze(frames, W, H, exKey, heightCm) {
  const cfg = EXERCISES[exKey];
  const bad = { error:'관절을 충분히 인식하지 못했어요. 몸이 가리지 않도록 카메라를 고정하고 다시 촬영해 주세요.' };
  const raw = frames.filter(f => f.lm);
  if (raw.length < 15) return bad;
  const view = detectView(raw);
  if (view === 'front' && cfg.key !== 'squat') return {error:'이 운동은 옆에서 촬영해 주세요. 측면에서 관절 각도를 평가할 수 있어요.'};
  const options = ['L','R'].map(side => ({side, frames:raw.filter(f => visible(f.lm,cfg,side,W,H,view))}));
  const preferred = chooseSide(raw);
  options.sort((a,b) => b.frames.length-a.frames.length || (a.side===preferred ? -1 : 1));
  const {side, frames:valid} = options[0];
  if (valid.length < 15) return bad;
  const groups = [];
  for (const f of valid) {
    const group = groups.at(-1);
    if (!group || f.t-group.at(-1).t > 0.45) groups.push([f]);
    else group.push(f);
  }
  const S = groups.flatMap(g => smoothFrames(g,2));
  const F = S.map(f => ({...f,...frameFeatures(f.lm,side,view,cfg)}))
    .filter(f => Number.isFinite(f[cfg.signal]) && (cfg.scaleBy==='arm' ? f.segArm : f.segLeg)>1);
  const coverage = F.length / frames.length;
  if (F.length < 15 || coverage < 0.5) return bad;
  const Hm = heightCm / 100;
  const pxm = cfg.scaleBy === 'arm'
    ? pct(F.map((f) => f.segArm), 0.9) / (0.332 * Hm)
    : pct(F.map((f) => f.segLeg), 0.9) / (0.779 * Hm);
  const reps = detectReps(F, cfg).map((r, i) => repMetrics(F, r, cfg, view, pxm, i));
  const summary = summarize(reps, cfg, view);
  return { coverage, cfg, side, view, pxm, F, reps, summary, W, H, heightCm };
}

export function claudePrompt(A) {
  const { cfg, summary, reps } = A;
  const lines = [];
  lines.push(`내 ${cfg.name} 세트를 영상 자세 분석 앱으로 측정한 데이터야. 코치 입장에서 자세 피드백과 다음 세트 조언을 해줘.`);
  lines.push(`키 ${A.heightCm}cm, 촬영 방향: ${A.view === 'side' ? '측면' : '정면'}, 반복 ${summary.count}회`);
  if (Number.isFinite(summary.velLoss)) lines.push(`속도 손실(처음 두 회 중 빠른 값 대비 마지막): ${round(summary.velLoss)}%`);
  lines.push('');
  for (const r of reps) {
    const parts = [
      `점수 ${r.score}`,
      `관절 추정 속도 ${Number.isFinite(r.mcv) ? round(r.mcv, 2)+"m/s" : "측정 불가"}`,
      `최고 속도 ${round(r.pv, 2)}m/s`,
      `내리기 ${round(r.ecc, 1)}s`,
      `올리기 ${round(r.con, 1)}s`,
      `최저 ${cfg.signalName} ${round(r.minAng)}°`,
    ];
    if (cfg.scaleBy==='leg' && A.view==='side' && Number.isFinite(r.driftCm)) parts.push(`최대 상체 기울기 ${round(r.maxLean)}°`, `관절 추정 경로-발중앙 최대 이탈 ${round(r.driftCm)}cm`);
    if (cfg.key === 'squat' && A.view==='side') parts.push(`허벅지 최저 각도 ${round(r.thighMin)}°(0=수평, 음수=수평 아래)`);
    const f = r.flags.map((x) => x.msg).join(', ');
    lines.push(`${r.idx}회: ${parts.join(', ')}${f ? ` / 지적: ${f}` : ''}`);
  }
  return lines.join('\n');
}

// 앱 화면과 MediaPipe 모델을 캐시해서 한 번 연 뒤에는 오프라인에서도 동작
const CACHE = 'formcheck-v2.1';
const SHELL = ['./', './index.html', './analysis.js?v=2.1', './app.js?v=2.1', './styles.css?v=2.1', './tracking.js?v=2.1', './manifest.webmanifest',
  './icons/icon-192.png', './icons/icon-512.png', './icons/apple-touch-icon.png'];

self.addEventListener('install', (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(SHELL.map(p=>new Request(p,{cache:'reload'})))));
  self.skipWaiting();
});
self.addEventListener('activate', (e) => {
  e.waitUntil(caches.keys().then((ks) => Promise.all(ks.filter((k) => k.startsWith('formcheck-') && k !== CACHE).map((k) => caches.delete(k)))));
  self.clients.claim();
});
self.addEventListener('fetch', (e) => {
  const req = e.request;
  if (req.method !== 'GET' || !req.url.startsWith('https:')) return;
  const url = new URL(req.url);
  if (url.origin === location.origin) {
    if(req.mode==='navigate') {
      e.respondWith(fetch(req,{cache:'reload'}).then(async r=>{
        if(r.ok){const ca=await caches.open(CACHE);await ca.put('./',r.clone());}
        return r;
      }).catch(()=>caches.match('./')));
      return;
    }
    // 앱 파일: 네트워크 우선(업데이트 반영), 실패 시 캐시
    e.respondWith(fetch(req).then((r) => {
      if (r.ok) { const c = r.clone(); caches.open(CACHE).then((ca) => ca.put(req, c)); }
      return r;
    }).catch(() => caches.match(req)));
  } else if (url.hostname.endsWith('jsdelivr.net') || url.hostname === 'storage.googleapis.com') {
    // 라이브러리·모델: 캐시 우선
    e.respondWith(caches.match(req).then((hit) => hit || fetch(req).then((r) => {
      if (r.ok) { const c = r.clone(); caches.open(CACHE).then((ca) => ca.put(req, c)); }
      return r;
    })));
  }
});

// เก็บหน้าเว็บและโค้ดโหมดออฟไลน์ไว้ในเครื่อง เปิดได้แม้ไม่มีเน็ต
// ตัวโมเดลถูกเก็บแยกโดยไลบรารีของ Paxa (Cache Storage ชื่อ paxa-poopeyasr)
const CACHE = 'app-v1';
const FILES = [
  './',
  './index.html',
  './manifest.webmanifest',
  './icon.svg',
  './vendor/poopeyasr/boost.js',
  './vendor/poopeyasr/cpu.js',
  './vendor/poopeyasr/engine.js',
  './vendor/poopeyasr/fetch.js',
  './vendor/poopeyasr/gpu.js',
  './vendor/poopeyasr/index.js',
  './vendor/poopeyasr/kernels.js',
  './vendor/poopeyasr/levels.js',
  './vendor/poopeyasr/mel.js',
  './vendor/poopeyasr/microphone.js',
  './vendor/poopeyasr/net.js',
  './vendor/poopeyasr/protocol.js',
  './vendor/poopeyasr/stream.js',
  './vendor/poopeyasr/subtitles.js',
  './vendor/poopeyasr/text.js',
  './vendor/poopeyasr/weights.js',
  './vendor/poopeyasr/worker.js',
];

self.addEventListener('install', (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(FILES)).then(() => self.skipWaiting()));
});

self.addEventListener('activate', (e) => {
  e.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.filter((k) => k.startsWith('app-') && k !== CACHE).map((k) => caches.delete(k))))
      .then(() => self.clients.claim()),
  );
});

// ไฟล์ของเว็บนี้: ลองเน็ตก่อนเพื่อได้ฉบับล่าสุด ถ้าไม่มีเน็ตใช้ฉบับที่เก็บไว้
self.addEventListener('fetch', (e) => {
  const url = new URL(e.request.url);
  if (e.request.method !== 'GET' || url.origin !== self.location.origin) return;
  e.respondWith(
    fetch(e.request)
      .then((res) => {
        if (res.ok) {
          const copy = res.clone();
          caches.open(CACHE).then((c) => c.put(e.request, copy));
        }
        return res;
      })
      .catch(() => caches.match(e.request, { ignoreSearch: true }).then((hit) => hit || caches.match('./index.html'))),
  );
});

const CACHE = "setup-v21";
const SHELL = ["./", "index.html", "manifest.json", "icon-192.png", "icon-512.png"];

self.addEventListener("install", e => {
  e.waitUntil(caches.open(CACHE).then(c => c.addAll(SHELL.map(u => new Request(u, {cache: "reload"})))));
  self.skipWaiting();
});
self.addEventListener("activate", e => e.waitUntil(
  caches.keys()
    .then(ks => Promise.all(ks.filter(k => k !== CACHE).map(k => caches.delete(k))))
    .then(() => self.clients.claim())));

// 화면(index.html)과 data.json 은 항상 최신 우선, 오프라인이면 마지막 저장본. 나머지는 저장본 우선
self.addEventListener("fetch", e => {
  if (e.request.method !== "GET") return;
  const page = e.request.mode === "navigate";
  if (page || new URL(e.request.url).pathname.endsWith("data.json")) {
    const key = page ? "./" : e.request;
    e.respondWith(fetch(e.request, page ? {cache: "no-cache"} : undefined).then(r => {
      if (!r.ok) throw new Error(r.status);          // 오류 화면으로 저장본을 덮어쓰지 않음
      const copy = r.clone(); caches.open(CACHE).then(c => c.put(key, copy)); return r;
    }).catch(() => caches.match(key).then(r => {
      if (!r) return Response.error();
      if (page) return r;
      const headers = new Headers(r.headers); headers.set("X-Saved", "1");   // 저장본이라고 앱에 알림
      return new Response(r.body, {headers});
    })));
  } else {
    e.respondWith(caches.match(e.request).then(r => r || fetch(e.request)));
  }
});

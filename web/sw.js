const CACHE_NAME = "quran-asr-v2";
const SHELL_URLS = [
  "./",
  "./index.html",
  "./manifest.webmanifest",
  "./css/styles.css",
  "./js/app.js",
  "./js/wasm_bridge.js",
  "./js/ort_engine.js",
  "./js/audio_worklet.js",
  "./js/storage.js",
  "./js/session_store.js",
  "./wasm/qasr_core.wasm",
  "./assets/tokens.txt",
  "./assets/quran_index.bin",
  "./vendor/ort.wasm.min.mjs",
  "./vendor/ort-wasm-simd-threaded.mjs",
  "./vendor/ort-wasm-simd-threaded.wasm"
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then(async (cache) => {
      for (const url of SHELL_URLS) {
        try {
          await cache.add(url);
        } catch {
          // Optional vendor/asset files may not be staged yet during dev
        }
      }
    })
  );
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))
    )
  );
  self.clients.claim();
});

self.addEventListener("fetch", (event) => {
  if (event.request.method !== "GET") return;
  event.respondWith(
    caches.match(event.request).then((cached) => {
      if (cached) return cached;
      return fetch(event.request).then((resp) => {
        if (resp.ok && event.request.url.startsWith(self.location.origin)) {
          const copy = resp.clone();
          caches.open(CACHE_NAME).then((c) => c.put(event.request, copy));
        }
        return resp;
      });
    })
  );
});

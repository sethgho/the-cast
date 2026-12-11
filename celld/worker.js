// cast.sethgholson.com on the homied fleet "cast" (celld on CT 113), not Cloudflare.
// scripts/build-celld.sh assembles this file, wrangler.jsonc and public/ into .celld/.
//
// It does what nginx.conf did: serve public/, map "/x/" to "/x/index.html" and
// "/x" to "/x.html", and add the cache and CORS headers that the API depends on
// (API.md: other sites read the JSON and images from here at render time).
const LONG = /\.(png|gif|jpe?g|webp|svg|wav)$/i;
const SHORT = /\.(json|js|css|md)$/i;

function candidates(path) {
  if (path.endsWith("/")) return [path + "index.html"];
  const last = path.split("/").pop() ?? "";
  if (last.includes(".")) return [];
  return [path + ".html", path + "/index.html"];
}

function decorate(res, path) {
  if (!res.ok) return res;
  const h = new Headers(res.headers);
  if (LONG.test(path)) {
    h.set("cache-control", "public, max-age=86400, s-maxage=300");
    h.set("access-control-allow-origin", "*");
  } else if (SHORT.test(path)) {
    h.set("cache-control", "public, max-age=300, s-maxage=60");
    h.set("access-control-allow-origin", "*");
    if (/\.md$/i.test(path)) h.set("content-type", "text/markdown; charset=utf-8");
  }
  return new Response(res.body, { status: res.status, statusText: res.statusText, headers: h });
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname === "/healthz") return new Response("ok\n");
    let res = await env.ASSETS.fetch(request);
    let path = url.pathname;
    if (res.status === 404) {
      for (const c of candidates(url.pathname)) {
        const u = new URL(url);
        u.pathname = c;
        const r = await env.ASSETS.fetch(new Request(u, request));
        if (r.ok) { res = r; path = c; break; }
      }
    }
    return decorate(res, path);
  },
};

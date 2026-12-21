import { createReadStream, existsSync, statSync } from "node:fs";
import { createServer, request as httpRequest } from "node:http";
import { dirname, extname, join, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";

const webRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const outputRoot = join(webRoot, "out");
const host = "127.0.0.1";
const port = 3000;
const apiHost = "127.0.0.1";
const apiPort = 8000;

const mimeTypes = {
  ".css": "text/css; charset=utf-8",
  ".html": "text/html; charset=utf-8",
  ".ico": "image/x-icon",
  ".js": "text/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".map": "application/json; charset=utf-8",
  ".png": "image/png",
  ".svg": "image/svg+xml",
  ".txt": "text/plain; charset=utf-8",
  ".woff": "font/woff",
  ".woff2": "font/woff2",
};

function sendJson(response, status, body) {
  response.writeHead(status, {
    "cache-control": "no-store",
    "content-type": "application/json; charset=utf-8",
  });
  response.end(JSON.stringify(body));
}

function proxy(request, response, path) {
  const headers = {};
  if (request.headers["content-type"] !== undefined) {
    headers["content-type"] = request.headers["content-type"];
  }
  if (request.headers.accept !== undefined) {
    headers.accept = request.headers.accept;
  }

  const upstream = httpRequest(
    {
      host: apiHost,
      port: apiPort,
      path,
      method: request.method,
      headers,
    },
    (upstreamResponse) => {
      const responseHeaders = {};
      for (const name of ["content-type", "cache-control", "x-request-id"]) {
        const value = upstreamResponse.headers[name];
        if (value !== undefined) {
          responseHeaders[name] = value;
        }
      }
      response.writeHead(upstreamResponse.statusCode ?? 502, responseHeaders);
      upstreamResponse.pipe(response);
    },
  );
  upstream.on("error", () => {
    if (!response.headersSent) {
      sendJson(response, 502, {
        error: {
          code: "E_PROXY_UNAVAILABLE",
          message: "The local retrieval API is unavailable.",
        },
      });
    } else {
      response.destroy();
    }
  });
  request.pipe(upstream);
}

function safeStaticPath(pathname) {
  let decoded;
  try {
    decoded = decodeURIComponent(pathname);
  } catch {
    return null;
  }
  if (!decoded.startsWith("/")) {
    return null;
  }
  const candidate = resolve(outputRoot, `.${decoded}`);
  if (candidate !== outputRoot && !candidate.startsWith(`${outputRoot}${sep}`)) {
    return null;
  }
  return candidate;
}

function serveStatic(request, response, pathname) {
  const candidate = safeStaticPath(pathname);
  if (candidate === null) {
    sendJson(response, 404, { error: { code: "E_NOT_FOUND", message: "Not found." } });
    return;
  }
  const candidates = [candidate, `${candidate}.html`, join(candidate, "index.html")];
  const file = candidates.find((item) => existsSync(item) && statSync(item).isFile());
  if (file === undefined) {
    sendJson(response, 404, { error: { code: "E_NOT_FOUND", message: "Not found." } });
    return;
  }
  const stats = statSync(file);
  response.writeHead(200, {
    "cache-control": "no-cache",
    "content-length": stats.size,
    "content-type": mimeTypes[extname(file)] ?? "application/octet-stream",
  });
  if (request.method === "HEAD") {
    response.end();
    return;
  }
  createReadStream(file).pipe(response);
}

const server = createServer((request, response) => {
  const url = new URL(request.url ?? "/", `http://${host}:${port}`);
  if (url.pathname === "/api/v1/ask") {
    if (request.method !== "POST") {
      sendJson(response, 405, {
        error: { code: "E_METHOD", message: "Use POST for /api/v1/ask." },
      });
      return;
    }
    proxy(request, response, "/v1/ask");
    return;
  }
  if (url.pathname === "/api/v1/evidence") {
    if (request.method !== "GET") {
      sendJson(response, 405, {
        error: { code: "E_METHOD", message: "Use GET for /api/v1/evidence." },
      });
      return;
    }
    proxy(request, response, `/v1/evidence${url.search}`);
    return;
  }
  if (request.method !== "GET" && request.method !== "HEAD") {
    sendJson(response, 405, { error: { code: "E_METHOD", message: "Use GET." } });
    return;
  }
  serveStatic(request, response, url.pathname);
});

server.listen(port, host, () => {
  console.log(`Viewer: http://${host}:${port}`);
});

import { createReadStream, existsSync, statSync } from "node:fs";
import { createServer, request as httpRequest } from "node:http";
import { dirname, extname, join, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";

const webRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const defaultOutputRoot = join(webRoot, "out");
const defaultHost = "127.0.0.1";
const defaultPort = 3000;
const defaultApiHost = "127.0.0.1";
const defaultApiPort = 8000;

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
  if (response.destroyed || response.headersSent) {
    return;
  }
  response.writeHead(status, {
    "cache-control": "no-store",
    "content-type": "application/json; charset=utf-8",
  });
  response.end(JSON.stringify(body));
}

function proxy(request, response, path, apiHost, apiPort) {
  let upstream = null;
  let upstreamResponse = null;
  let downstreamClosed = false;

  const destroyUpstream = () => {
    upstream?.destroy();
    upstreamResponse?.destroy();
  };

  const interruptDownstream = () => {
    if (downstreamClosed) {
      return;
    }
    downstreamClosed = true;
    destroyUpstream();
    if (!response.destroyed) {
      response.destroy();
    }
  };

  const completeDownstream = () => {
    if (downstreamClosed) {
      return;
    }
    downstreamClosed = true;
    if (!response.destroyed) {
      response.end();
    }
  };

  response.on("close", () => {
    if (!response.writableEnded) {
      downstreamClosed = true;
      destroyUpstream();
    }
  });
  response.on("error", () => {
    downstreamClosed = true;
    destroyUpstream();
  });
  request.on("aborted", () => {
    downstreamClosed = true;
    destroyUpstream();
    if (!response.destroyed) {
      response.destroy();
    }
  });
  request.on("error", () => {
    downstreamClosed = true;
    destroyUpstream();
    if (!response.destroyed) {
      response.destroy();
    }
  });

  const headers = {};
  if (request.headers["content-type"] !== undefined) {
    headers["content-type"] = request.headers["content-type"];
  }
  if (request.headers.accept !== undefined) {
    headers.accept = request.headers.accept;
  }

  upstream = httpRequest(
    {
      host: apiHost,
      port: apiPort,
      path,
      method: request.method,
      headers,
    },
    (incoming) => {
      if (downstreamClosed || response.destroyed) {
        incoming.destroy();
        return;
      }
      upstreamResponse = incoming;
      const responseHeaders = {};
      for (const name of ["content-type", "cache-control", "x-request-id"]) {
        const value = incoming.headers[name];
        if (value !== undefined) {
          responseHeaders[name] = value;
        }
      }
      responseHeaders["cache-control"] = responseHeaders["cache-control"] ?? "no-store";
      response.writeHead(incoming.statusCode ?? 502, responseHeaders);

      let bodyEnded = false;
      incoming.on("data", (chunk) => {
        if (response.destroyed) {
          incoming.destroy();
          return;
        }
        if (!response.write(chunk)) {
          incoming.pause();
        }
      });
      response.on("drain", () => {
        if (!incoming.destroyed) {
          incoming.resume();
        }
      });
      incoming.once("end", () => {
        bodyEnded = true;
        completeDownstream();
      });
      incoming.once("aborted", () => {
        if (!bodyEnded) {
          interruptDownstream();
        }
      });
      incoming.once("error", () => {
        if (!bodyEnded) {
          interruptDownstream();
        }
      });
      incoming.once("close", () => {
        if (!bodyEnded) {
          // A close without end is a truncated upstream response, not a
          // successful stream. Destroy the browser response so its reader
          // settles instead of waiting for more bytes.
          interruptDownstream();
        }
      });
    },
  );
  upstream.on("error", () => {
    if (downstreamClosed || response.destroyed) {
      return;
    }
    if (response.headersSent) {
      interruptDownstream();
      return;
    }
    sendJson(response, 502, {
      error: {
        code: "E_PROXY_UNAVAILABLE",
        message: "The local retrieval API is unavailable.",
      },
    });
  });
  request.pipe(upstream);
}

function safeStaticPath(pathname, outputRoot) {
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

function serveStatic(request, response, pathname, outputRoot) {
  const candidate = safeStaticPath(pathname, outputRoot);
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

export function createViewerServer({
  host = defaultHost,
  port = defaultPort,
  apiHost = defaultApiHost,
  apiPort = defaultApiPort,
  outputRoot = defaultOutputRoot,
} = {}) {
  return createServer((request, response) => {
    const url = new URL(request.url ?? "/", `http://${host}:${port}`);
    if (url.pathname === "/api/v1/ask") {
      if (request.method !== "POST") {
        sendJson(response, 405, {
          error: { code: "E_METHOD", message: "Use POST for /api/v1/ask." },
        });
        return;
      }
      proxy(request, response, "/v1/ask", apiHost, apiPort);
      return;
    }
    if (url.pathname === "/api/v1/conversation/turn") {
      if (request.method !== "POST") {
        sendJson(response, 405, {
          error: { code: "E_METHOD", message: "Use POST for /api/v1/conversation/turn." },
        });
        return;
      }
      proxy(request, response, "/v1/conversation/turn", apiHost, apiPort);
      return;
    }
    if (url.pathname === "/api/v1/verify") {
      if (request.method !== "POST") {
        sendJson(response, 405, {
          error: { code: "E_METHOD", message: "Use POST for /api/v1/verify." },
        });
        return;
      }
      proxy(request, response, "/v1/verify", apiHost, apiPort);
      return;
    }
    if (url.pathname === "/api/v1/evidence") {
      if (request.method !== "GET") {
        sendJson(response, 405, {
          error: { code: "E_METHOD", message: "Use GET for /api/v1/evidence." },
        });
        return;
      }
      proxy(request, response, `/v1/evidence${url.search}`, apiHost, apiPort);
      return;
    }
    if (request.method !== "GET" && request.method !== "HEAD") {
      sendJson(response, 405, { error: { code: "E_METHOD", message: "Use GET." } });
      return;
    }
    serveStatic(request, response, url.pathname, outputRoot);
  });
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const server = createViewerServer();
  server.listen(defaultPort, defaultHost, () => {
    console.log(`Viewer: http://${defaultHost}:${defaultPort}`);
  });
}

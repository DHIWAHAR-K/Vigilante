import { once } from "node:events";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { test } from "node:test";
import assert from "node:assert/strict";

import { createViewerServer } from "../scripts/viewer-proxy.mjs";

const startedEvent = JSON.stringify({
  request_id: "proxy-test",
  seq: 0,
  type: "started",
  corpus: {
    name: "proxy-corpus",
    manifest_digest: "a".repeat(64),
    source_count: 1,
    passage_count: 1,
  },
});
const resultEvent = JSON.stringify({
  request_id: "proxy-test",
  seq: 1,
  type: "result",
  result: {
    status: "abstained",
    mode: "extractive",
    answer: null,
    citations: [],
    ranker_version: "bm25-1",
    note: "No lexical match.",
  },
});

async function listen(server: Server): Promise<number> {
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  const address = server.address() as AddressInfo | null;
  if (address === null) {
    throw new Error("test server did not expose an address");
  }
  return address.port;
}

async function stop(server: Server): Promise<void> {
  server.closeAllConnections?.();
  if (!server.listening) {
    return;
  }
  await new Promise<void>((resolve, reject) => {
    server.close((error) => {
      if (error === undefined) {
        resolve();
      } else {
        reject(error);
      }
    });
  });
}

async function withDeadline<T>(
  promise: Promise<T>,
  timeoutMs: number,
  message: string,
): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    return await Promise.race([
      promise,
      new Promise<T>((_, reject) => {
        timer = setTimeout(() => reject(new Error(message)), timeoutMs);
      }),
    ]);
  } finally {
    if (timer !== undefined) {
      clearTimeout(timer);
    }
  }
}

test("proxy completes a normal NDJSON response", async () => {
  const upstream = createServer((request, response) => {
    request.resume();
    request.on("end", () => {
      response.writeHead(200, {
        "cache-control": "no-store",
        "content-type": "application/x-ndjson",
      });
      response.write(`${startedEvent}\n`);
      response.end(`${resultEvent}\n`);
    });
  });
  const upstreamPort = await listen(upstream);
  const proxy = createViewerServer({ apiPort: upstreamPort });
  const proxyPort = await listen(proxy);
  try {
    const response = await fetch(`http://127.0.0.1:${proxyPort}/api/v1/ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: "proxy test" }),
    });
    assert.equal(response.status, 200);
    assert.equal(response.headers.get("cache-control"), "no-store");
    assert.equal(await response.text(), `${startedEvent}\n${resultEvent}\n`);
  } finally {
    await stop(proxy);
    await stop(upstream);
  }
});

test("proxy returns a bounded error when upstream fails before headers", async () => {
  const upstream = createServer((request) => {
    request.socket.destroy();
  });
  const upstreamPort = await listen(upstream);
  const proxy = createViewerServer({ apiPort: upstreamPort });
  const proxyPort = await listen(proxy);
  try {
    const response = await fetch(`http://127.0.0.1:${proxyPort}/api/v1/ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: "proxy test" }),
    });
    assert.equal(response.status, 502);
    assert.equal(response.headers.get("cache-control"), "no-store");
    assert.deepEqual(await response.json(), {
      error: {
        code: "E_PROXY_UNAVAILABLE",
        message: "The local retrieval API is unavailable.",
      },
    });
  } finally {
    await stop(proxy);
    await stop(upstream);
  }
});

test("proxy settles instead of hanging when upstream closes after started", async () => {
  let dropUpstreamResponse: (() => void) | undefined;
  const upstream = createServer((request, response) => {
    request.resume();
    response.writeHead(200, {
      "cache-control": "no-store",
      "content-type": "application/x-ndjson",
    });
    response.write(`${startedEvent}\n`);
    dropUpstreamResponse = () => {
      response.destroy();
    };
  });
  const upstreamPort = await listen(upstream);
  const proxy = createViewerServer({ apiPort: upstreamPort });
  const proxyPort = await listen(proxy);
  try {
    const response = await fetch(`http://127.0.0.1:${proxyPort}/api/v1/ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: "proxy test" }),
    });
    assert.equal(response.status, 200);
    const reader = response.body?.getReader();
    if (reader === undefined) {
      throw new Error("expected a streamed proxy response");
    }
    const decoder = new TextDecoder();
    let received = "";
    while (!received.includes('"type":"started"')) {
      const { done, value } = await withDeadline(
        reader.read(),
        1000,
        "proxy did not deliver the started event",
      );
      if (done) {
        throw new Error("proxy ended before delivering the started event");
      }
      assert.notEqual(value, undefined);
      received += decoder.decode(value, { stream: true });
    }

    if (dropUpstreamResponse === undefined) {
      throw new Error("upstream response was not available to drop");
    }
    dropUpstreamResponse();

    const outcome = await withDeadline(
      (async () => {
        try {
          while (true) {
            const { done, value } = await reader.read();
            if (done) {
              return "ended";
            }
            if (value !== undefined) {
              received += decoder.decode(value, { stream: true });
            }
          }
        } catch {
          return "errored";
        }
      })(),
      1500,
      "proxy response did not settle after upstream dropped",
    );
    assert.ok(outcome === "ended" || outcome === "errored");
    received += decoder.decode();
    assert.equal(received.includes('"type":"result"'), false);
    assert.equal(received.includes("E_PROXY_UNAVAILABLE"), false);
  } finally {
    await stop(proxy);
    await stop(upstream);
  }
});

test("client abort destroys the upstream response", async () => {
  let upstreamClosedResolve: (() => void) | undefined;
  const upstreamClosed = new Promise<void>((resolve) => {
    upstreamClosedResolve = resolve;
  });
  const upstream = createServer((request, response) => {
    request.resume();
    response.writeHead(200, {
      "cache-control": "no-store",
      "content-type": "application/x-ndjson",
    });
    response.write(`${startedEvent}\n`);
    response.on("close", () => {
      upstreamClosedResolve?.();
    });
  });
  const upstreamPort = await listen(upstream);
  const proxy = createViewerServer({ apiPort: upstreamPort });
  const proxyPort = await listen(proxy);
  const controller = new AbortController();
  try {
    const response = await fetch(`http://127.0.0.1:${proxyPort}/api/v1/ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: "proxy test" }),
      signal: controller.signal,
    });
    const reader = response.body?.getReader();
    if (reader === undefined) {
      throw new Error("expected a streamed proxy response");
    }
    await withDeadline(reader.read(), 1000, "proxy did not deliver a first chunk");
    controller.abort();
    await withDeadline(upstreamClosed, 1000, "client abort did not reach upstream");
  } finally {
    await stop(proxy);
    await stop(upstream);
  }
});

test("proxy forwards only POST on the fixed verify route", async () => {
  const seen: string[] = [];
  const upstream = createServer((request, response) => {
    seen.push(`${request.method} ${request.url}`);
    request.resume();
    request.on("end", () => {
      response.writeHead(503, { "content-type": "application/json" });
      response.end('{"error":{"code":"E_VERIFIER_UNAVAILABLE","message":"Unavailable."}}');
    });
  });
  const apiPort = await listen(upstream);
  const viewer = createViewerServer({ apiHost: "127.0.0.1", apiPort });
  const port = await listen(viewer);
  try {
    const url = `http://127.0.0.1:${port}/api/v1/verify`;
    const posted = await fetch(url, { method: "POST", body: "{}" });
    assert.equal(posted.status, 503);
    assert.equal((await fetch(url)).status, 405);
    assert.deepEqual(seen, ["POST /v1/verify"]);
  } finally {
    await stop(viewer);
    await stop(upstream);
  }
});

import { afterEach, expect, it, vi } from "vitest";
import { readFileSync } from "node:fs";
import { GET } from "../src/app/api/fixtures/[id]/route";
const fixture = JSON.parse(
  readFileSync(
    new URL("../../tests/fixtures/valid/supported.json", import.meta.url),
    "utf8",
  ),
);
afterEach(() => vi.unstubAllGlobals());
const request = (id: string) =>
  GET(new Request("http://localhost/api/fixtures/" + id), {
    params: Promise.resolve({ id }),
  });
it.each(["supported", "contradicted", "unchecked", "no-evidence"])(
  "uses fixed loopback for %s",
  async (id) => {
    const fetcher = vi.fn().mockResolvedValue(Response.json(fixture));
    vi.stubGlobal("fetch", fetcher);
    const response = await request(id);
    expect(response.status).toBe(200);
    expect(await response.json()).toEqual(fixture);
    expect(fetcher).toHaveBeenCalledWith(
      `http://127.0.0.1:8000/fixtures/${id}`,
      expect.objectContaining({
        cache: "no-store",
        redirect: "error",
        signal: expect.any(AbortSignal),
      }),
    );
    expect(response.headers.get("cache-control")).toBe("no-store");
  },
);
it.each([
  "https://evil.example",
  "../supported",
  "SUPPORTED",
  "supported?host=evil",
  "unknown",
])("rejects non-allowlisted id %s without fetching", async (id) => {
  const fetcher = vi.fn();
  vi.stubGlobal("fetch", fetcher);
  expect((await request(id)).status).toBe(404);
  expect(fetcher).not.toHaveBeenCalled();
});
it.each(["malformed", "outage", "http", "json"])(
  "sanitizes %s failure",
  async (failure) => {
    const fetcher = vi.fn();
    if (failure === "outage")
      fetcher.mockRejectedValue(new Error("secret path"));
    else if (failure === "http")
      fetcher.mockResolvedValue(new Response("secret", { status: 500 }));
    else if (failure === "json")
      fetcher.mockResolvedValue(new Response("not JSON"));
    else fetcher.mockResolvedValue(Response.json({ secret: "invalid data" }));
    vi.stubGlobal("fetch", fetcher);
    const response = await request("supported");
    expect(response.status).toBe(503);
    expect(await response.json()).toEqual({ error: "Fixture unavailable" });
  },
);

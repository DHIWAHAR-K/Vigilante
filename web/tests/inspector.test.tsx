// @vitest-environment jsdom
import "@testing-library/jest-dom/vitest";
import { readFileSync } from "node:fs";
import { afterEach, expect, it, vi } from "vitest";
import {
  cleanup,
  render,
  screen,
  waitFor,
  within,
  act,
} from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import Inspector from "../src/app/inspector";
const fixture = (id: string) =>
  JSON.parse(readFileSync(`../tests/fixtures/valid/${id}.json`, "utf8"));
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});
function mockFixtures() {
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string) => Response.json(fixture(url.split("/").pop()!))),
  );
}
it.each(["supported", "contradicted", "unchecked", "no-evidence"])(
  "selector displays distinct %s state",
  async (id) => {
    mockFixtures();
    const user = userEvent.setup();
    render(<Inspector />);
    await screen.findByText("Validated synthetic fixture");
    if (id !== "supported")
      await user.selectOptions(screen.getByLabelText("Fixture"), id);
    if (id === "no-evidence") {
      await screen.findByText("No evidence — no claims or verdicts.");
      expect(
        screen.queryByRole("region", { name: "Selected citation" }),
      ).not.toBeInTheDocument();
    } else {
      await screen.findByText(`Preassigned label: ${id}`);
      expect(screen.queryByText("Preassigned label: supported")).toBe(
        id === "supported"
          ? screen.getByText("Preassigned label: supported")
          : null,
      );
    }
  },
);
it("selects exact passage identity in citation order and marks literal evidence", async () => {
  mockFixtures();
  const user = userEvent.setup();
  const { container } = render(<Inspector />);
  const second = await screen.findByRole("button", {
    name: "passage-2 · supported",
  });
  expect(screen.getAllByRole("button")[0]).toBe(second);
  expect(container.querySelector("mark")?.textContent).toBe(
    "The gate is closed.",
  );
  expect(
    within(
      screen.getByRole("region", { name: "Selected citation" }),
    ).queryByText("The dome is blue."),
  ).not.toBeInTheDocument();
  const first = screen.getByRole("button", { name: "passage-1 · supported" });
  second.focus();
  await user.keyboard("{Tab}{Enter}");
  expect(first).toHaveFocus();
  expect(first).toHaveAttribute("aria-pressed", "true");
  expect(container.querySelector("mark")?.textContent).toBe(
    "The dome is blue.",
  );
});
it("fixture selector works using the keyboard", async () => {
  mockFixtures();
  const user = userEvent.setup();
  render(<Inspector />);
  await screen.findByText("Validated synthetic fixture");
  await user.tab();
  expect(screen.getByLabelText("Fixture")).toHaveFocus();
  await user.selectOptions(screen.getByLabelText("Fixture"), "unchecked");
  await screen.findByText("Preassigned label: unchecked");
  expect(document.querySelector("mark")).toBeNull();
});
it.each(["malformed", "outage"])(
  "clears positive immediately and after %s",
  async (failure) => {
    let reject!: (error: Error) => void;
    let resolve!: (response: Response) => void;
    const pending = new Promise<Response>((res, rej) => {
      resolve = res;
      reject = rej;
    });
    vi.stubGlobal(
      "fetch",
      vi
        .fn()
        .mockResolvedValueOnce(Response.json(fixture("supported")))
        .mockReturnValueOnce(pending),
    );
    const user = userEvent.setup();
    render(<Inspector />);
    await screen.findByText("Preassigned label: supported");
    await user.selectOptions(screen.getByLabelText("Fixture"), "contradicted");
    expect(
      screen.queryByText("Preassigned label: supported"),
    ).not.toBeInTheDocument();
    expect(document.querySelector("mark")).toBeNull();
    await act(async () => {
      if (failure === "outage") reject(new Error("offline"));
      else resolve(Response.json({ broken: true }));
    });
    await screen.findByText(
      "Fixture unavailable. No validated answer is displayed.",
    );
    expect(
      screen.queryByText("Preassigned label: supported"),
    ).not.toBeInTheDocument();
  },
);
it("ignores late positive responses after a newer selection", async () => {
  let resolve!: (response: Response) => void;
  vi.stubGlobal(
    "fetch",
    vi
      .fn()
      .mockReturnValueOnce(
        new Promise<Response>((res) => {
          resolve = res;
        }),
      )
      .mockResolvedValueOnce(Response.json(fixture("unchecked"))),
  );
  const user = userEvent.setup();
  render(<Inspector />);
  await user.selectOptions(screen.getByLabelText("Fixture"), "unchecked");
  await screen.findByText("Preassigned label: unchecked");
  await act(async () => resolve(Response.json(fixture("supported"))));
  expect(
    screen.queryByText("Preassigned label: supported"),
  ).not.toBeInTheDocument();
});
it("renders untrusted source and claim strings as plain text", async () => {
  const value = fixture("supported");
  value.claims[0].text = "<img src=x onerror=alert(1)>";
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue(Response.json(value)));
  const { container } = render(<Inspector />);
  await waitFor(() =>
    expect(screen.getByText(value.claims[0].text)).toBeInTheDocument(),
  );
  expect(container.querySelector("img")).toBeNull();
});

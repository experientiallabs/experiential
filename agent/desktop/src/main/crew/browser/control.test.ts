import { expect, it } from "vitest";
import type { ControlView } from "./api.js";
import { BrowserControl } from "./control.js";

const quick = { kept: 60_000, soft: 50, patience: 30 };
const signal = () => new AbortController().signal;

it("a take waits for the bot's action, then holds the bot's next action until Hand back", async () => {
  const views: ControlView[] = [];
  const control = new BrowserControl((view) => views.push(view), quick);
  let finish!: () => void;
  const running = control.run({ botName: "Nova", action: "Click" }, signal(), () => new Promise<string>((resolve) => { finish = () => resolve("clicked"); }));
  await new Promise((resolve) => setTimeout(resolve, 0));
  expect(control.view()).toMatchObject({ state: "bot", botName: "Nova", action: "Click" });
  const taken = control.take();
  expect(control.view().state).toBe("taking");
  await new Promise((resolve) => setTimeout(resolve, 40));
  expect(control.view().state).toBe("waiting");
  finish();
  expect(await running).toEqual({ ok: "clicked" });
  await taken;
  expect(control.view()).toMatchObject({ state: "user", kept: true });
  const next = control.run({ botName: "Nova", action: "Type" }, signal(), async () => "typed");
  // Read-only actions still run while the user holds the browser.
  expect(await control.run({ botName: "Nova", action: "Read", readOnly: true }, signal(), async () => "read")).toEqual({ ok: "read" });
  control.handBack();
  expect(await next).toEqual({ paused: true });
  expect(views.some((view) => view.state === "waiting")).toBe(true);
});

it("a moment of the user's own use only delays the bot, and ends by itself", async () => {
  const control = new BrowserControl(() => {}, quick);
  await control.take("soft");
  expect(control.view()).toMatchObject({ state: "user", kept: false });
  control.touch();
  expect(await control.run({ botName: "Nova", action: "Click" }, signal(), async () => "done")).toEqual({ ok: "done" });
  expect(control.view().state).toBe("idle");
});

it("a sign-in request completes when the user takes the browser and hands it back, or declines", async () => {
  const control = new BrowserControl(() => {}, quick);
  const asked = control.request("Nova", "Sign in to the bank", signal());
  expect(control.view().request).toMatchObject({ botName: "Nova", reason: "Sign in to the bank" });
  await control.take();
  control.handBack();
  expect(await asked).toBe(true);
  const declined = control.request("Nova", "Enter the code", signal());
  control.decline(control.view().request!.id);
  expect(await declined).toBe(false);
  const stopped = new AbortController();
  const waiting = control.request("Nova", "Solve the check", stopped.signal);
  stopped.abort(new Error("stopped"));
  await expect(waiting).rejects.toThrow("stopped");
  expect(control.view().request).toBeUndefined();
});

it("a read-only action that began during the user's hold holds the browser once the hold ends, and a take waits for it", async () => {
  const control = new BrowserControl(() => {}, quick);
  await control.take("soft");
  let finish!: () => void;
  const waiting = control.run({ botName: "Nova", action: "Waited", readOnly: true }, signal(), () => new Promise<string>((resolve) => { finish = () => resolve("waited"); }));
  expect(control.view()).toMatchObject({ state: "user" });
  control.handBack();
  expect(control.view()).toMatchObject({ state: "bot", botName: "Nova", action: "Waited" });
  expect(control.botBusy).toBe(true);
  let held = false;
  const taken = control.take().then(() => { held = true; });
  expect(control.view().state).toBe("taking");
  await new Promise((resolve) => setTimeout(resolve, 40));
  expect(control.view()).toMatchObject({ state: "waiting", botName: "Nova" });
  expect(held).toBe(false);
  finish();
  expect(await waiting).toEqual({ ok: "waited" });
  await taken;
  expect(control.view()).toMatchObject({ state: "user", kept: true });
});

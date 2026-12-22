import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import type { CrewBot } from "../../shared.js";
import type { CrewRunPlan, CrewToolResult } from "../crew-features/types.js";
import { ComputerControl } from "./computer/control.js";
import { FrameStore } from "./computer/frames.js";
import type { LocalSandboxes } from "./computer/sandbox.js";
import { StubComputerDriver } from "./computer/stub-driver.js";
import { computerTools, frameViewer } from "./computer-tools.js";

let root: string;
beforeEach(async () => { root = await mkdtemp(join(tmpdir(), "computer-tools-")); });
afterEach(async () => { await rm(root, { recursive: true, force: true }); });

const bot: CrewBot = { id: "bot-1", name: "Nova", role: "", personality: "", model: "m", color: "green", avatar: { kind: "initial" }, pinned: false, hidden: false, unread: false, conversationId: "chat-1", extensions: {} } as unknown as CrewBot;
const plan: CrewRunPlan = { chat: { kind: "bot", id: bot.id }, conversationId: "chat-1", prompt: "", speaker: bot, teammates: [] };
const signal = () => new AbortController().signal;

function setup(driver = new StubComputerDriver()) {
  const control = new ComputerControl();
  const frames = new FrameStore(join(root, "frames"));
  const framed = vi.fn();
  const sandboxes = { run: vi.fn(async () => ({ code: 0, output: "ok" })) } as unknown as LocalSandboxes;
  const deps = { driver: () => driver, control, frames, sandboxes, sandboxFolder: () => join(root, "sandbox"), framed, settleMs: 0 };
  const tools = new Map(computerTools(plan, deps, "mac").map((tool) => [tool.name, tool]));
  const call = async (name: string, args: Record<string, unknown> = {}) => tools.get(name)!.run(args, { plan, signal: signal() });
  return { driver, control, frames, framed, deps, tools, call, sandboxes };
}

it("offers the screen tools with schemas, and every action names its target for the approval", () => {
  const { tools } = setup();
  expect([...tools.keys()]).toEqual(["computer_screenshot", "computer_displays", "computer_click", "computer_move", "computer_drag", "computer_scroll", "computer_type", "computer_key", "computer_open_app", "computer_open_url", "computer_wait", "request_hand_off"]);
  expect(tools.get("computer_click")!.parameters).toMatchObject({ required: ["x", "y", "target"] });
  expect(tools.get("computer_screenshot")!.readOnly).toBe(true);
  expect(tools.get("computer_click")!.approval).toBeUndefined();
  expect(tools.get("computer_wait")!.approval).toBe("never");
});

it("a screenshot returns the picture and saves it; a click maps picture pixels to the screen and shows the result", async () => {
  const { call, driver, frames, framed } = setup();
  await expect(call("computer_click", { x: 1, y: 1, target: "Send" })).rejects.toThrow(/Take a screenshot first/);
  const shot = await call("computer_screenshot") as CrewToolResult;
  expect(shot.text).toMatch(/^Screenshot f-[a-z0-9]+-[a-f0-9]{8} \(480×300 pixels\)\. Displays: 1 Built-in display \(this one\), 2 Studio display\.$/);
  expect(shot.images).toEqual([{ data: expect.any(String), mimeType: "image/png" }]);
  expect(framed).toHaveBeenCalledTimes(1);
  const clicked = await call("computer_click", { x: 240, y: 150, target: "Send button" }) as CrewToolResult;
  expect(driver.actions.at(-1)).toEqual({ kind: "click", at: { x: 720, y: 450 }, button: "left", count: 1 });
  expect(clicked.text).toMatch(/^Clicked Send button\. Screenshot f-\S+ \(480×300\) shows the screen now\.$/);
  expect(clicked.images).toHaveLength(1);
  expect((await frames.list("chat-1")).map((frame) => frame.caption)).toEqual(["Screenshot", "Click · Send button"]);
  await expect(call("computer_click", { x: 9999, y: 1, target: "x" })).rejects.toThrow(/outside the latest screenshot/);
});

it("checks keys, app names and addresses before acting", async () => {
  const { call, driver } = setup();
  await call("computer_screenshot");
  await call("computer_key", { keys: "cmd+shift+t" });
  expect(driver.actions.at(-1)).toEqual({ kind: "key", keys: "cmd+shift+t" });
  await expect(call("computer_key", { keys: "cmd+é" })).rejects.toThrow(/Use computer_type/);
  await expect(call("computer_open_url", { url: "file:///etc/passwd" })).rejects.toThrow(/Only http and https/);
  await expect(call("computer_open_app", { name: "Notes; rm -rf ~" })).rejects.toThrow(/just the app's name/);
  await call("computer_type", { text: "hello", target: "Search field" });
  expect(driver.actions.at(-1)).toEqual({ kind: "type", text: "hello" });
  const same = await call("computer_scroll", { x: 10, y: 10, dy: 0 }) as CrewToolResult;
  expect(typeof same === "object" && same.text).toBeTruthy();
});

it("refuses without permissions, and an action held by Take control does nothing until the bot looks again", async () => {
  const denied = setup(new StubComputerDriver(false));
  await expect(denied.call("computer_screenshot")).rejects.toThrow(/needs Screen Recording and Accessibility/);
  const { call, control, driver } = setup();
  await call("computer_screenshot");
  control.take();
  const click = call("computer_click", { x: 1, y: 1, target: "Send" });
  await new Promise((resolve) => setTimeout(resolve, 10));
  control.handBack();
  expect(await click).toMatch(/took control of the screen/);
  expect(driver.actions).toEqual([]);
});

it("a hand-off waits for the user, and the sandbox tool runs in the bot's own sandbox", async () => {
  const { call, control, deps, sandboxes } = setup();
  const asked = call("request_hand_off", { reason: "Sign in to the bank" });
  await new Promise((resolve) => setTimeout(resolve, 5));
  expect(control.state().handOffs[0]).toMatchObject({ botName: "Nova", reason: "Sign in to the bank" });
  control.take();
  control.completeHandOff(control.state().handOffs[0]!.id);
  expect(await asked).toMatch(/handed the screen back/);
  const [sandbox] = computerTools(plan, deps, "sandbox");
  expect(sandbox!.name).toBe("sandbox_exec");
  expect(await sandbox!.run({ command: "uname -a", timeout_seconds: 5 }, { plan, signal: signal() })).toBe("ok\n[exit code 0]");
  expect(sandboxes.run).toHaveBeenCalledWith("bot-1", "uname -a", 5000, expect.any(AbortSignal));
});

it("shows the bot a picture of its own chat only", async () => {
  const { frames } = setup();
  const { record } = await frames.add("chat-1", null, { data: Buffer.from("x"), mimeType: "image/jpeg", width: 10, height: 10 }, "The part of the screen you pointed at");
  await frames.add("chat-2", null, { data: Buffer.from("y"), mimeType: "image/jpeg", width: 10, height: 10 }, "Other");
  const viewer = frameViewer(plan, frames);
  expect(await viewer.run({ frame_id: record.id }, { plan, signal: signal() })).toEqual({ text: `The part of the screen you pointed at (${record.id}, 10×10).`, images: [{ data: Buffer.from("x").toString("base64"), mimeType: "image/jpeg" }] });
  const other = (await frames.list("chat-2"))[0]!;
  await expect(viewer.run({ frame_id: other.id }, { plan, signal: signal() })).rejects.toThrow(/No such picture/);
});

it("a sandbox bot with a private desktop gets the screen tools on its desktop, under the desktop's own lease", async () => {
  const { deps, control } = setup();
  const desktop = new StubComputerDriver();
  const desktopControl = new ComputerControl();
  const tools = new Map(computerTools(plan, { ...deps, desktop: { driver: () => desktop, control: desktopControl } }, "sandbox").map((tool) => [tool.name, tool]));
  expect(tools.get("computer_screenshot")!.description).toContain("your private desktop");
  control.take();
  await tools.get("computer_screenshot")!.run({}, { plan, signal: signal() });
  await tools.get("computer_click")!.run({ x: 10, y: 10, target: "Terminal" }, { plan, signal: signal() });
  expect(desktop.actions).toHaveLength(1);
  expect(desktopControl.recentActivity()).toHaveLength(2);
});

it("looks at another display when asked, and maps clicks on it to that display's points", async () => {
  const { call, driver } = setup();
  await expect(call("computer_screenshot", { display: "9" })).rejects.toThrow(/No display "9"/);
  const shot = await call("computer_screenshot", { display: "2" }) as CrewToolResult;
  expect(shot.text).toContain("(480×270 pixels)");
  expect(shot.text).toContain("2 Studio display (this one)");
  await call("computer_click", { x: 240, y: 135, target: "Window on the second display" });
  expect(driver.actions.at(-1)).toMatchObject({ kind: "click", at: { x: 1440 + 960, y: 540 } });
});

it("drops a picture taken while the user took the screen, and runs sandbox jobs in the background", async () => {
  const driver = new StubComputerDriver();
  const { call, control, deps, sandboxes } = setup(driver);
  const capture = driver.capture.bind(driver);
  driver.capture = async (...args) => { control.take(); return capture(...args); };
  await expect(call("computer_screenshot")).rejects.toThrow(/took control of the screen/);
  control.handBack();
  driver.capture = capture;
  expect(await call("computer_displays")).toContain("1: Built-in display, 1440×900 points at 0,0 (main)");
  const tools = new Map(computerTools(plan, deps, "sandbox").map((tool) => [tool.name, tool]));
  expect(await tools.get("sandbox_exec")!.run({ command: "npm run dev", background: true }, { plan, signal: signal() })).toMatch(/^Started job-[a-z0-9]+ in the background/);
  expect((sandboxes.run as unknown as { mock: { calls: string[][] } }).mock.calls.at(-1)![1]).toContain("'npm run dev'");
  await tools.get("sandbox_exec_status")!.run({ job: "job-abc123" }, { plan, signal: signal() });
  await expect(tools.get("sandbox_exec_status")!.run({ job: "x; rm -rf /" }, { plan, signal: signal() })).rejects.toThrow(/Give a job id/);
});

it("copies between the bot's folder and the rest of its sandbox, refusing paths that leave the folder", async () => {
  const { deps, sandboxes } = setup();
  const tools = new Map(computerTools(plan, deps, "sandbox").map((tool) => [tool.name, tool]));
  const copy = tools.get("sandbox_copy")!;
  expect(await copy.run({ direction: "to_sandbox", from: "report.pdf" }, { plan, signal: signal() })).toBe("Copied report.pdf into the sandbox.");
  const calls = (sandboxes.run as unknown as { mock: { calls: string[][] } }).mock.calls;
  expect(calls.at(-1)![1]).toBe(`mkdir -p "$(dirname -- "$HOME"/Desktop/)" && cp -R -- '/work/report.pdf' "$HOME"/Desktop/`);
  expect(await copy.run({ direction: "to_folder", from: "~/Downloads/data.csv", to: "inbox/data.csv" }, { plan, signal: signal() })).toBe("Copied ~/Downloads/data.csv into your folder at inbox/data.csv.");
  expect(calls.at(-1)![1]).toBe(`mkdir -p "$(dirname -- '/work/inbox/data.csv')" && cp -R -- "$HOME"'/Downloads/data.csv' '/work/inbox/data.csv'`);
  await expect(copy.run({ direction: "to_sandbox", from: "../secret" }, { plan, signal: signal() })).rejects.toThrow(/inside your folder/);
  await expect(copy.run({ direction: "to_folder", from: "relative/path" }, { plan, signal: signal() })).rejects.toThrow(/absolute sandbox path/);
});

import { expect, it, vi } from "vitest";
import type { Modifier } from "../native/helper.js";
import type { FrameRecord } from "./frames.js";
import { describeElement, PointAnywhere, type PointAnywhereDeps } from "./point-anywhere.js";
import { StubComputerDriver } from "./stub-driver.js";

function fakeHelper(points: { x: number; y: number }[]) {
  const listeners = new Set<(flags: Modifier[]) => void>();
  let index = 0;
  return {
    onFlags: (listener: (flags: Modifier[]) => void) => { listeners.add(listener); return () => listeners.delete(listener); },
    start: async () => {},
    pointer: async () => points[Math.min(index++, points.length - 1)]!,
    element: async () => ({ app: "Mail", role: "button", name: "Send" }),
    permissions: async () => ({ accessibility: true, screen: true }),
    press: (flags: Modifier[]) => { for (const listener of listeners) listener(flags); },
  };
}
const tick = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));
function deps(helper: ReturnType<typeof fakeHelper>, answer: string | null, focused = true) {
  const saved: FrameRecord[] = [];
  const result = {
    helper, driver: () => new StubComputerDriver(),
    focused: () => focused ? { chat: { kind: "bot" as const, id: "b" }, conversationId: "c", name: "Nova" } : null,
    pointerBox: vi.fn(() => ({ answer: Promise.resolve(answer), update: vi.fn(), onAction: vi.fn(), close: vi.fn() })),
    follow: vi.fn(),
    save: vi.fn(async (_conversation: string, frame: { width: number; height: number }, caption: string) => {
      const record = { id: `f-test${saved.length}-0000000${saved.length}`, conversationId: "c", botId: null, at: 0, width: frame.width, height: frame.height, mimeType: "image/png", hash: String(saved.length), caption } as FrameRecord;
      saved.push(record);
      return record;
    }),
    ask: vi.fn(async () => {}), sendRecording: vi.fn(async () => {}), recordingChanged: vi.fn(), report: vi.fn(),
  };
  return { deps: result as unknown as PointAnywhereDeps & typeof result, saved };
}

it("holding ⌃⌥ over a spot captures the display under the pointer and asks the open bot, naming the element", async () => {
  const helper = fakeHelper([{ x: 2000, y: 500 }]);
  const { deps: d, saved } = deps(helper, "What does this do?");
  const pointing = new PointAnywhere(d);
  pointing.setPointing(true);
  helper.press(["control", "option"]); await tick(300);
  helper.press([]); await tick(50);
  expect(saved[0]).toMatchObject({ caption: "The spot you pointed at", width: 480, height: 270 });
  expect(d.pointerBox).toHaveBeenCalledWith(expect.objectContaining({ title: "Ask Nova", note: "A spot" }));
  expect(d.ask).toHaveBeenCalledWith(expect.anything(), saved[0], expect.objectContaining({ width: 0, height: 0 }), "What does this do?", ' The pointer was on a button named "Send" in Mail.');
  // The box stays to show the reply.
  expect(d.follow).toHaveBeenCalledWith(expect.objectContaining({ name: "Nova" }), expect.objectContaining({ update: expect.any(Function) }));
  pointing.stop();
});

it("moving while holding draws a trail, and with no open bot it says so", async () => {
  const helper = fakeHelper([{ x: 100, y: 100 }, { x: 300, y: 260 }]);
  const { deps: d } = deps(helper, "Fix these");
  const pointing = new PointAnywhere(d);
  pointing.setPointing(true);
  helper.press(["control", "option"]); await tick(450);
  helper.press([]); await tick(50);
  const region = (d.ask.mock.calls[0] as unknown[])[2] as { width: number };
  expect(region.width).toBeGreaterThan(0);
  expect(d.save).toHaveBeenCalledWith("c", expect.anything(), "The trail you drew");
  pointing.stop();
  const none = deps(fakeHelper([{ x: 1, y: 1 }]), null, false);
  const lonely = new PointAnywhere(none.deps);
  lonely.setPointing(true);
  (none.deps.helper as ReturnType<typeof fakeHelper>).press(["control", "option"]); await tick(300);
  (none.deps.helper as ReturnType<typeof fakeHelper>).press([]); await tick(50);
  expect(none.deps.pointerBox).toHaveBeenCalledWith(expect.objectContaining({ title: "There is no bot here to ask yet" }));
  expect(none.deps.ask).not.toHaveBeenCalled();
  lonely.stop();
});

it("a triple tap of ⌃ records pictures until the next one, then sends them with the request", async () => {
  const helper = fakeHelper([{ x: 10, y: 10 }]);
  const { deps: d } = deps(helper, "Do this for every row");
  const pointing = new PointAnywhere(d);
  pointing.setShowAndTell(true);
  const triple = async () => { for (let n = 0; n < 3; n++) { helper.press(["control"]); await tick(5); helper.press([]); await tick(5); } };
  await triple();
  expect(pointing.isRecording).toBe(true);
  expect(d.recordingChanged).toHaveBeenLastCalledWith(true);
  await tick(1100);
  await triple();
  await tick(20);
  expect(pointing.isRecording).toBe(false);
  expect(d.sendRecording).toHaveBeenCalledWith(expect.objectContaining({ name: "Nova" }), expect.arrayContaining([expect.objectContaining({ caption: "Recording, step 1" })]), "Do this for every row", null);
  pointing.stop();
});

it("describes an element in plain words", () => {
  expect(describeElement(null)).toBe("");
  expect(describeElement({ role: "text field", value: "hello" })).toBe(' The pointer was on a text field showing "hello".');
});

it("says beside the pointer which permission is missing instead of capturing", async () => {
  const helper = { ...fakeHelper([{ x: 5, y: 5 }]), permissions: async () => ({ accessibility: true, screen: false }) };
  const { deps: d } = deps(helper as ReturnType<typeof fakeHelper>, null);
  const pointing = new PointAnywhere(d);
  pointing.setPointing(true);
  helper.press(["control", "option"]); await tick(300);
  helper.press([]); await tick(50);
  expect(d.pointerBox).toHaveBeenCalledWith(expect.objectContaining({ title: "exp-code needs your permission", note: "Allow Screen Recording in System Settings." }));
  expect(d.save).not.toHaveBeenCalled();
  pointing.stop();
});

it("Point at Something from the menu waits, then takes the spot under the pointer and asks the open bot", async () => {
  const helper = fakeHelper([{ x: 400, y: 300 }]);
  const { deps: d, saved } = deps(helper, "What is this?");
  const pointing = new PointAnywhere(d);
  const waited: number[] = [];
  await pointing.pointAt(3000, async (ms) => { waited.push(ms); });
  expect(waited).toEqual([3000]);
  expect(saved[0]).toMatchObject({ caption: "The spot you pointed at" });
  expect(d.ask).toHaveBeenCalledWith(expect.anything(), saved[0], expect.objectContaining({ width: 0, height: 0 }), "What is this?", expect.any(String));
});

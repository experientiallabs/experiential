// @vitest-environment happy-dom
import { act } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { addToast, TOAST_MS, ToastProvider, useToast } from "./Toast.js";
import { click, mount } from "./test-helpers.js";

afterEach(() => { document.body.innerHTML = ""; vi.useRealTimers(); });

function Pusher({ onReady }: { onReady(push: ReturnType<typeof useToast>["push"]): void }) {
  onReady(useToast().push);
  return null;
}

describe("Toast", () => {
  it("keeps the three newest", () => {
    const list = [1, 2, 3, 4].reduce((all, id) => addToast(all, { id, text: `${id}` }), [] as { id: number; text: string }[]);
    expect(list.map((toast) => toast.id)).toEqual([2, 3, 4]);
  });

  it("shows a notice with Undo, runs it once and leaves", () => {
    vi.useFakeTimers();
    let push!: ReturnType<typeof useToast>["push"];
    mount(<ToastProvider><Pusher onReady={(value) => { push = value; }} /></ToastProvider>);
    const undo = vi.fn();
    act(() => { push("Archived Nova", { undo }); });
    expect(document.querySelector("[role=status]")?.textContent).toContain("Archived Nova");
    click([...document.querySelectorAll("button")].find((button) => button.textContent === "Undo"));
    expect(undo).toHaveBeenCalledTimes(1);
    expect(document.querySelector("[role=status]")).toBeNull();
  });

  it("closes itself after the undo window", () => {
    vi.useFakeTimers();
    let push!: ReturnType<typeof useToast>["push"];
    mount(<ToastProvider><Pusher onReady={(value) => { push = value; }} /></ToastProvider>);
    act(() => { push("Saved"); });
    act(() => { vi.advanceTimersByTime(TOAST_MS - 1); });
    expect(document.querySelector("[role=status]")).not.toBeNull();
    act(() => { vi.advanceTimersByTime(2); });
    expect(document.querySelector("[role=status]")).toBeNull();
  });

  it("fails loudly without a provider", () => {
    const quiet = vi.spyOn(console, "error").mockImplementation(() => {});
    expect(() => mount(<Pusher onReady={() => {}} />)).toThrow(/ToastProvider/);
    quiet.mockRestore();
  });
});

describe("keyed toasts", () => {
  it("replace an earlier toast of the same key and leave the others", () => {
    const first = addToast([], { id: 1, text: "Copied" });
    const second = addToast(first, { id: 2, text: "No file chosen", key: "review" });
    const third = addToast(second, { id: 3, text: "No file chosen again", key: "review" });
    expect(third.map((toast) => toast.text)).toEqual(["Copied", "No file chosen again"]);
  });
});

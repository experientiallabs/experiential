// @vitest-environment happy-dom
import { afterEach, describe, expect, it, vi } from "vitest";
import { installCompositionGuard } from "./composition-guard.js";

let remove: (() => void) | null = null;
afterEach(() => { remove?.(); remove = null; document.body.innerHTML = ""; vi.restoreAllMocks(); });

function setup() {
  remove = installCompositionGuard(window);
  const dialog = document.createElement("dialog");
  const field = document.createElement("input");
  dialog.append(field);
  document.body.append(dialog);
  const seen: string[] = [];
  dialog.addEventListener("keydown", (event) => seen.push(event.key));
  const cancel = () => { const event = new Event("cancel", { cancelable: true }); dialog.dispatchEvent(event); return event.defaultPrevented; };
  return { field, seen, cancel };
}

describe("Escape while an input method composes", () => {
  it("reaches no dialog handler and the dialog's cancel is refused", () => {
    const { field, seen, cancel } = setup();
    field.dispatchEvent(new CompositionEvent("compositionstart", { bubbles: true }));
    field.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", isComposing: true, bubbles: true }));
    expect(seen).toEqual([]);
    expect(cancel()).toBe(true);
  });
  it("closes the dialog again once the composition ended", () => {
    const { field, seen, cancel } = setup();
    const now = vi.spyOn(performance, "now").mockReturnValue(1_000);
    field.dispatchEvent(new CompositionEvent("compositionstart", { bubbles: true }));
    field.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", isComposing: true, bubbles: true }));
    field.dispatchEvent(new CompositionEvent("compositionend", { bubbles: true }));
    now.mockReturnValue(2_000);
    field.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
    expect(seen).toEqual(["Escape"]);
    expect(cancel()).toBe(false);
  });
});

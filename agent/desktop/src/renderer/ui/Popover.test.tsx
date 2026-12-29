// @vitest-environment happy-dom
import { act } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ContextMenu } from "./Menu.js";
import { Popover } from "./Popover.js";
import { mount } from "./test-helpers.js";

afterEach(() => { document.body.innerHTML = ""; });

describe("Popover", () => {
  it("renders in a portal on the body, and closes on Escape and an outside press", () => {
    const close = vi.fn();
    const view = mount(<div style={{ overflow: "auto" }}><Popover anchor={{ x: 20, y: 20 }} label="Link" close={close}><p>Card</p></Popover></div>);
    const popover = document.querySelector(".ui-popover")!;
    expect(popover.parentElement).toBe(document.body);
    expect(view.container.contains(popover)).toBe(false);
    act(() => { popover.dispatchEvent(new PointerEvent("pointerdown", { bubbles: true })); });
    expect(close).not.toHaveBeenCalled();
    act(() => { window.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", cancelable: true })); });
    act(() => { document.body.dispatchEvent(new PointerEvent("pointerdown", { bubbles: true })); });
    expect(close).toHaveBeenCalledTimes(2);
  });
});

describe("ContextMenu", () => {
  it("opens the shared menu at the pointer on right click", () => {
    mount(<ContextMenu label="File" entries={[{ id: "open", label: "Open", run: () => {} }]}><span id="file">plan.md</span></ContextMenu>);
    act(() => { document.getElementById("file")!.dispatchEvent(new MouseEvent("contextmenu", { bubbles: true, cancelable: true, clientX: 40, clientY: 50 })); });
    expect(document.querySelector(".ui-menu [role=menuitem]")?.textContent).toBe("Open");
  });
});

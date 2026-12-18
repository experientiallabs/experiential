// @vitest-environment happy-dom
import { act } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ConfirmDialog } from "./ConfirmDialog.js";
import { Dialog, scrollEdges } from "./Dialog.js";
import { click, mount } from "./test-helpers.js";
import { englishUiWords, UiText } from "./text.js";

afterEach(() => { document.body.innerHTML = ""; });

function backdropClick(dialog: Element) {
  act(() => {
    dialog.dispatchEvent(new PointerEvent("pointerdown", { bubbles: true }));
    dialog.dispatchEvent(new MouseEvent("click", { bubbles: true }));
  });
}

describe("Dialog", () => {
  it("opens modal with focus on the first field, not on the close button", () => {
    mount(<Dialog title="New bot" onClose={() => {}} footer={<button>Create</button>}><label>Name <input id="name" /></label></Dialog>);
    const dialog = document.querySelector("dialog")!;
    expect(dialog.open).toBe(true);
    expect(document.activeElement?.id).toBe("name");
    expect(dialog.getAttribute("aria-labelledby")).toBe(dialog.querySelector("h2")?.id);
  });

  it("focuses the body when there is no field, so the close button never holds the first focus", () => {
    mount(<Dialog title="About" onClose={() => {}}><p>Text</p></Dialog>);
    expect(document.activeElement?.className).toBe("ui-dialog-body");
  });

  it("closes on a backdrop click unless dirty, and always on Escape and the close button", () => {
    const close = vi.fn();
    const view = mount(<Dialog title="Edit" onClose={close}><input /></Dialog>);
    const dialog = () => document.querySelector("dialog")!;
    backdropClick(dialog());
    expect(close).toHaveBeenCalledTimes(1);
    view.rerender(<Dialog title="Edit" onClose={close} dirty><input /></Dialog>);
    backdropClick(dialog());
    expect(close).toHaveBeenCalledTimes(1);
    act(() => { dialog().dispatchEvent(new Event("cancel", { cancelable: true })); });
    expect(close).toHaveBeenCalledTimes(2);
    click(document.querySelector("[aria-label=Close]"));
    expect(close).toHaveBeenCalledTimes(3);
  });

  it("submits through the form with onSubmit", () => {
    const submit = vi.fn();
    mount(<Dialog title="Rename" onClose={() => {}} onSubmit={submit} footer={<button type="submit">Save</button>}><input /></Dialog>);
    click(document.querySelector("button[type=submit]"));
    expect(submit).toHaveBeenCalledTimes(1);
  });

  it("shows header and footer hairlines only when content scrolls past them", () => {
    expect(scrollEdges({ scrollTop: 0, scrollHeight: 300, clientHeight: 300 })).toEqual({ top: false, bottom: false });
    expect(scrollEdges({ scrollTop: 0, scrollHeight: 600, clientHeight: 300 })).toEqual({ top: false, bottom: true });
    expect(scrollEdges({ scrollTop: 300, scrollHeight: 600, clientHeight: 300 })).toEqual({ top: true, bottom: false });
  });
});

describe("ConfirmDialog", () => {
  it("focuses the action, answers true once on submit", () => {
    const answer = vi.fn();
    mount(<ConfirmDialog request={{ title: "Delete Nova?", body: "Her chats go too.", action: "Delete", danger: true }} answer={answer} />);
    expect(document.activeElement?.textContent).toBe("Delete");
    expect(document.activeElement?.className).toContain("danger");
    click(document.activeElement);
    click(document.activeElement);
    expect(answer).toHaveBeenCalledTimes(1);
    expect(answer).toHaveBeenCalledWith(true);
  });
  it("answers false on Cancel", () => {
    const answer = vi.fn();
    mount(<ConfirmDialog request={{ title: "Archive?", action: "Archive" }} answer={answer} />);
    click([...document.querySelectorAll("button")].find((button) => button.textContent === "Cancel"));
    expect(answer).toHaveBeenCalledWith(false);
  });
  it("speaks the words the app provides", () => {
    mount(<UiText.Provider value={{ ...englishUiWords, cancel: "Abbrechen", close: "Schließen" }}>
      <ConfirmDialog request={{ title: "Archivieren?", action: "Archivieren" }} answer={() => {}} />
    </UiText.Provider>);
    expect([...document.querySelectorAll("button")].map((button) => button.textContent || button.getAttribute("aria-label"))).toEqual(["Schließen", "Abbrechen", "Archivieren"]);
  });
});

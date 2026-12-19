// @vitest-environment happy-dom
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { act, useState } from "react";
import { mount, press } from "../../ui/test-helpers.js";
import { PageShell } from "./PageShell.js";
import { closeWorkspace, markFromWorkspace, openWorkspace, useWorkspaceOpen, useWorkspacePageOpen } from "./store.js";

beforeEach(() => {
  const layout = document.createElement("div");
  layout.className = "app-layout";
  layout.append(document.createElement("main"));
  document.body.append(layout);
});
const mounted: { unmount(): void }[] = [];
const show = (node: Parameters<typeof mount>[0]) => { const view = mount(node); mounted.push(view); return view; };
afterEach(() => { for (const view of mounted.splice(0)) view.unmount(); closeWorkspace(); document.body.innerHTML = ""; });

function Harness({ close, chat }: { close: () => void; chat?: unknown }) {
  const [open, setOpen] = useState(true);
  const workspace = useWorkspaceOpen();
  const page = useWorkspacePageOpen();
  return <>
    <span data-testid="state">{`${workspace ? "index" : "-"} ${page ? "page" : "-"}`}</span>
    {open && <PageShell title="Board" chat={chat} close={() => { close(); setOpen(false); }}>body</PageShell>}
  </>;
}
const state = () => document.querySelector("[data-testid=state]")?.textContent;

it("draws one frame: back, the title as the heading, and the body; marks a Workspace page open", () => {
  const close = vi.fn();
  show(<Harness close={close} />);
  expect(document.querySelector(".crew-page h1")?.textContent).toBe("Board");
  expect(document.querySelector(".crew-page")?.getAttribute("aria-label")).toBe("Board");
  expect(document.querySelector(".crew-page-back")?.getAttribute("aria-label")).toBe("Back to chat");
  expect(state()).toBe("- page");
});

it("Back returns to the Workspace when the page was opened from there; Escape goes to the chat", () => {
  markFromWorkspace();
  const close = vi.fn();
  show(<Harness close={close} />);
  const back = document.querySelector<HTMLButtonElement>(".crew-page-back");
  expect(back?.getAttribute("aria-label")).toBe("Back to Workspace");
  act(() => back?.click());
  expect(close).toHaveBeenCalledOnce();
  expect(state()).toBe("index -");
  closeWorkspace();
  markFromWorkspace();
  const other = vi.fn();
  show(<Harness close={other} />);
  press("Escape", document.body);
  expect(other).toHaveBeenCalledOnce();
  expect(state()).toBe("- -");
});

it("leaves Escape to an open menu or dialog", () => {
  const close = vi.fn();
  show(<Harness close={close} />);
  const menu = document.createElement("div");
  menu.setAttribute("data-ui-menu", "");
  document.body.append(menu);
  press("Escape", document.body);
  expect(close).not.toHaveBeenCalled();
});

it("closes when the Workspace opens or another chat is chosen", () => {
  const close = vi.fn();
  show(<Harness close={close} />);
  act(() => openWorkspace());
  expect(close).toHaveBeenCalledOnce();
  closeWorkspace();
  const other = vi.fn();
  const view = show(<Harness close={other} chat={{ kind: "bot", id: "a" }} />);
  view.rerender(<Harness close={other} chat={{ kind: "bot", id: "a" }} />);
  expect(other).not.toHaveBeenCalled();
  view.rerender(<Harness close={other} chat={{ kind: "bot", id: "b" }} />);
  expect(other).toHaveBeenCalledOnce();
});

it("keeps one page open: a page opened later closes the earlier one", () => {
  const first = vi.fn(), second = vi.fn();
  show(<Harness close={first} />);
  show(<Harness close={second} />);
  expect(first).toHaveBeenCalledOnce();
  expect(second).not.toHaveBeenCalled();
});

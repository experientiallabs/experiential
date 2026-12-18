// @vitest-environment happy-dom
import { afterEach, describe, expect, it, vi } from "vitest";
import { splitTabs, Tabs } from "./Tabs.js";
import { mount, press } from "./test-helpers.js";

afterEach(() => { document.body.innerHTML = ""; });

describe("splitTabs", () => {
  const widths = [60, 70, 80, 90, 100];
  it("shows every tab when they fit", () => {
    expect(splitTabs(widths, 500, 60, 0)).toEqual({ visible: [0, 1, 2, 3, 4], overflow: [] });
  });
  it("moves the tail into More, leaving room for the More button", () => {
    expect(splitTabs(widths, 300, 60, 0)).toEqual({ visible: [0, 1, 2], overflow: [3, 4] });
  });
  it("keeps the selected tab visible by giving it the last slot", () => {
    expect(splitTabs(widths, 300, 60, 4)).toEqual({ visible: [0, 1, 4], overflow: [2, 3] });
  });
  it("counts the gaps between tabs", () => {
    expect(splitTabs([50, 50, 50], 158, 40, 0, 4)).toEqual({ visible: [0, 1, 2], overflow: [] });
    expect(splitTabs([50, 50, 50], 150, 40, 0, 4)).toEqual({ visible: [0, 1], overflow: [2] });
    expect(splitTabs([50, 50, 50], 140, 40, 0, 4)).toEqual({ visible: [0], overflow: [1, 2] });
  });
});

describe("Tabs", () => {
  it("renders a tablist with one selected tab and roving focus; arrows select", () => {
    const select = vi.fn();
    mount(<Tabs label="Bot" selected="about" onSelect={select} tabs={[{ id: "about", label: "About" }, { id: "threads", label: "Threads", count: 3 }]} />);
    const tabs = [...document.querySelectorAll("[role=tab]")];
    expect(tabs).toHaveLength(2);
    expect(tabs[0]?.getAttribute("aria-selected")).toBe("true");
    expect(tabs[1]?.getAttribute("tabindex")).toBe("-1");
    expect(tabs[1]?.textContent).toBe("Threads3");
    press("ArrowRight", tabs[0]!);
    expect(select).toHaveBeenCalledWith("threads");
  });
});

// @vitest-environment happy-dom
import { beforeEach, describe, expect, it, vi } from "vitest";

beforeEach(() => { localStorage.clear(); vi.resetModules(); });

describe("saved panel layout", () => {
  it("keeps widths and the icon column on this device, and reads damaged values as defaults", async () => {
    const { saveLayout, savedLayout, toggleSidebarIcons, LAYOUT_DEFAULTS } = await import("./sidebar-layout.js");
    expect(savedLayout()).toEqual(LAYOUT_DEFAULTS);
    saveLayout({ left: 320 });
    toggleSidebarIcons();
    expect(JSON.parse(localStorage.getItem("desktop-layout")!)).toEqual({ left: 320, right: 280, icons: true });
    vi.resetModules();
    localStorage.setItem("desktop-layout", JSON.stringify({ left: "wide", right: 1e9, icons: "yes" }));
    expect((await import("./sidebar-layout.js")).savedLayout()).toEqual(LAYOUT_DEFAULTS);
  });
});

import type { MenuItemConstructorOptions } from "electron";
import { expect, it } from "vitest";
import { appMenuTemplate } from "./app-menu.js";

const base = { platform: "darwin" as const, locale: "en" as const, appTitle: "Exp Desktop Crew", development: false, settings() {}, importSetup() {}, exportSetup() {},
  crew: { crew: { label: "Crew", submenu: [{ label: "New Bot" }] as MenuItemConstructorOptions[] }, view: [] } };
const crewMenu = (menu: MenuItemConstructorOptions[]) => (menu.find((item) => item.label === "Crew")!.submenu as MenuItemConstructorOptions[]);

it("Point at Something is in the Crew menu only while the helper's pointing is on, in the window's language", () => {
  expect(crewMenu(appMenuTemplate(base)).map((item) => item.id)).not.toContain("point-at-something");
  let pointed = 0;
  const menu = appMenuTemplate({ ...base, pointAtSomething: () => { pointed += 1; } });
  const item = crewMenu(menu).find((entry) => entry.id === "point-at-something")!;
  expect(item.label).toBe("Point at Something");
  (item.click as () => void)();
  expect(pointed).toBe(1);
  const german = crewMenu(appMenuTemplate({ ...base, locale: "de", pointAtSomething: () => {} }));
  expect(german.find((entry) => entry.id === "point-at-something")!.label).toBe("Auf etwas zeigen");
});

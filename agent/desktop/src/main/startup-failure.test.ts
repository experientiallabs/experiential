import { mkdtemp, readFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, it } from "vitest";
import { recordStartupFailure, startupFailureDialog } from "./startup-failure.js";

it("a failed start is one line in logs/startup.log and a dialog with Try again, Open logs and Quit", async () => {
  const data = await mkdtemp(join(tmpdir(), "startup-"));
  const file = await recordStartupFailure(data, "The roster file is damaged.\nMove it aside.", new Date("2026-01-02T03:04:05Z"));
  expect(file).toBe(join(data, "logs", "startup.log"));
  expect(await readFile(file, "utf8")).toBe("2026-01-02T03:04:05.000Z could not start: The roster file is damaged. Move it aside.\n");
  const dialog = startupFailureDialog("en", "Exp Desktop Crew", "The roster file is damaged.");
  expect(dialog.options).toMatchObject({ message: "Exp Desktop Crew could not open", detail: "The roster file is damaged.", buttons: ["Try again", "Open logs", "Quit"], defaultId: 0, cancelId: 2 });
  expect([0, 1, 2, 9].map(dialog.choice)).toEqual(["retry", "logs", "quit", "quit"]);
  expect(startupFailureDialog("de", "Crew", "x").options.buttons).toEqual(["Erneut versuchen", "Protokolle öffnen", "Beenden"]);
});

import { expect, it } from "vitest";
import { runnerDied, runnerDiedWith } from "./service.js";

it("a runner that died on its own says how; a clean exit, a stop or the app closing says nothing", () => {
  expect(runnerDied({ code: null, signal: "SIGKILL" }, false)).toBe("The runner process ended on SIGKILL.");
  expect(runnerDied({ code: 3, signal: null }, false)).toBe("The runner process exited with code 3.");
  expect(runnerDied({ code: 0, signal: null }, false)).toBeNull();
  expect(runnerDied({ code: null, signal: "SIGTERM" }, true)).toBeNull();
  expect(runnerDied(undefined, false)).toBeNull();
});

it("a runner that died says the last lines of its error output, with keys scrubbed", () => {
  const died = runnerDiedWith("The runner process exited with code 1.", "noise\n".repeat(50) + "TypeError: fetch failed\n  token ghp_abcdefghijklmnopqrstuvwxyz0123456789\n");
  expect(died).toContain("The runner process exited with code 1.\n");
  expect(died).toContain("TypeError: fetch failed");
  expect(died).not.toContain("ghp_abcdefghijklmnopqrstuvwxyz0123456789");
  expect(died!.split("\n").length).toBeLessThanOrEqual(13);
  expect(runnerDiedWith(null, "anything")).toBeNull();
  expect(runnerDiedWith("The runner process ended on SIGKILL.", "")).toBe("The runner process ended on SIGKILL.");
});

import { expect, it } from "vitest";
import { runnerDied } from "./service.js";

it("a runner that died on its own says how; a clean exit, a stop or the app closing says nothing", () => {
  expect(runnerDied({ code: null, signal: "SIGKILL" }, false)).toBe("The runner process ended on SIGKILL.");
  expect(runnerDied({ code: 3, signal: null }, false)).toBe("The runner process exited with code 3.");
  expect(runnerDied({ code: 0, signal: null }, false)).toBeNull();
  expect(runnerDied({ code: null, signal: "SIGTERM" }, true)).toBeNull();
  expect(runnerDied(undefined, false)).toBeNull();
});

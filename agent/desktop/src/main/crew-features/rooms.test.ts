import { expect, it } from "vitest";
import { rooms } from "./rooms.js";

it("registers the channels feature with its handlers and a dispatcher", () => {
  expect(rooms.id).toBe("rooms");
  expect(Object.keys(rooms.handlers ?? {}).sort()).toEqual(["configure", "continueFresh", "deleteThreads", "forkThread", "hold", "markRead", "newThread", "reactions", "routing",
    "setRouting", "state", "stop", "threads", "unqueue", "updateThread", "waiting"]);
  expect(typeof rooms.dispatch).toBe("function");
});

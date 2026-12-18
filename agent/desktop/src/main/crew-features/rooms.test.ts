import { expect, it } from "vitest";
import { rooms } from "./rooms.js";

it("registers the channels feature with its handlers and a dispatcher", () => {
  expect(rooms.id).toBe("rooms");
  expect(Object.keys(rooms.handlers ?? {}).sort()).toEqual(["configure", "hold", "routing", "setRouting", "state", "stop", "unqueue"]);
  expect(typeof rooms.dispatch).toBe("function");
});

import { expect, it } from "vitest";
import { memoryBrowserPlatform } from "./platform.js";

it("the test platform answers with fixed files and records opened folders", async () => {
  const platform = memoryBrowserPlatform(["/a.txt"], "/out.tar");
  expect(platform.locale()).toBe("en-US");
  expect(await platform.openFiles(true)).toEqual(["/a.txt"]);
  expect(await platform.saveFile("x.tar")).toBe("/out.tar");
  await platform.openPath("/files");
  expect(platform.opened).toEqual(["/files"]);
});

import { expect, it } from "vitest";
import { memoryBrowserPlatform } from "./platform.js";

it("the test platform answers with fixed files and records opened folders and copied images", async () => {
  const platform = memoryBrowserPlatform(["/a.txt"], "/out.tar", "/profile");
  expect(platform.locale()).toBe("en-US");
  expect(await platform.openFiles(true)).toEqual(["/a.txt"]);
  expect(await platform.saveFile("x.tar")).toBe("/out.tar");
  expect(await platform.openFolder("Pick")).toBe("/profile");
  await platform.openPath("/files");
  expect(platform.opened).toEqual(["/files"]);
  expect(await platform.copyImage(Buffer.from([1]))).toBe(true);
  expect(platform.copied).toEqual([Buffer.from([1])]);
  expect(platform.pip).toBeNull();
  expect(platform.pane).toBeNull();
});

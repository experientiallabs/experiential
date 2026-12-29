import { expect, it } from "vitest";
import { argsFromText, argsText } from "./server-args.js";

it("shows plain arguments one per line and reads lines back", () => {
  expect(argsText(["-y", "imap-mcp"])).toBe("-y\nimap-mcp");
  expect(argsFromText(" -y \n\nimap-mcp\n")).toEqual(["-y", "imap-mcp"]);
});

it("round-trips every argument list exactly, including ones lines cannot hold", () => {
  for (const args of [
    [], ["-y", "imap-mcp"], ["-e", "const a = 1;\nconsole.log(a)"], ["--name", ""], ["  padded  "], ["a\r\nb"], ["[\"x\"]"], ["[", "]"], ["--flag", "[1, 2]"],
  ]) expect(argsFromText(argsText(args)), JSON.stringify(args)).toEqual(args);
});

it("reads an edited JSON list as is", () => {
  expect(argsFromText('["-e", "line one\\nline two", ""]')).toEqual(["-e", "line one\nline two", ""]);
});

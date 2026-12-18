import { describe, expect, it } from "vitest";
import { hostToolContent } from "./host-tools.js";

describe("hostToolContent", () => {
  it("keeps a plain result as text", () => {
    expect(hostToolContent("done")).toEqual([{ type: "text", text: "done" }]);
    expect(hostToolContent(42)).toEqual([{ type: "text", text: "42" }]);
  });
  it("passes a host tool's pictures after its text, dropping invalid ones", () => {
    const content = hostToolContent({ text: "Screenshot", images: [
      { data: "aGk=", mimeType: "image/png" },
      { data: "aGk=", mimeType: "image/gif" },
      { data: "", mimeType: "image/jpeg" },
    ] });
    expect(content).toEqual([{ type: "text", text: "Screenshot" }, { type: "image", data: "aGk=", mimeType: "image/png" }]);
  });
  it("keeps at most four pictures", () => {
    const images = Array.from({ length: 6 }, () => ({ data: "aGk=", mimeType: "image/jpeg" as const }));
    expect(hostToolContent({ text: "x", images })).toHaveLength(5);
  });
});

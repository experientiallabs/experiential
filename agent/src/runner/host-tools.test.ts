import { describe, expect, it } from "vitest";
import { hostToolContent, hostToolDetails } from "./host-tools.js";

describe("hostToolContent", () => {
  it("keeps a plain result as text", () => {
    expect(hostToolContent("done")).toEqual([{ type: "text", text: "done" }]);
    expect(hostToolContent(42)).toEqual([{ type: "text", text: "42" }]);
  });
  it("passes a host tool's pictures after its text, dropping invalid ones", () => {
    const content = hostToolContent({ text: "Screenshot", images: [
      { data: "aGk=", mimeType: "image/png" },
      { data: "aGk=", mimeType: "image/svg+xml" },
      { data: "", mimeType: "image/jpeg" },
    ] });
    expect(content).toEqual([{ type: "text", text: "Screenshot" }, { type: "image", data: "aGk=", mimeType: "image/png" }]);
  });
  it("passes the picture types models read (a connector's GIF or WebP too)", () => {
    const content = hostToolContent({ text: "Chart", images: [{ data: "aGk=", mimeType: "image/gif" }, { data: "aGk=", mimeType: "image/webp" }] });
    expect(content.map((part) => part.type)).toEqual(["text", "image", "image"]);
  });
  it("keeps at most four pictures", () => {
    const images = Array.from({ length: 6 }, () => ({ data: "aGk=", mimeType: "image/jpeg" as const }));
    expect(hostToolContent({ text: "x", images })).toHaveLength(5);
  });
});

describe("hostToolDetails", () => {
  it("passes the pictures the host saved to the chat, and nothing for text", () => {
    const media = [{ kind: "image" as const, path: "generated/chart.png", mimeType: "image/png", bytes: 68, model: "fixture" }];
    expect(hostToolDetails({ text: "Chart", media })).toEqual({ media });
    expect(hostToolDetails("done")).toEqual({});
    expect(hostToolDetails({ text: "x", media: [] })).toEqual({});
  });
});

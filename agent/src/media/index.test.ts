import { describe, expect, it } from "vitest";
import { createMediaTools, MEDIA_TOOL_NAMES } from "./index.js";

describe("media tools", () => {
  it("are created for a hosted gateway only", () => {
    expect(createMediaTools({ kind: "hosted", baseUrl: "https://api.example/v1", apiKey: "xpl_k" }).map((tool) => tool.name)).toEqual([...MEDIA_TOOL_NAMES]);
    expect(createMediaTools({ kind: "local", baseUrl: "http://127.0.0.1:8000/v1", apiKey: "k" })).toEqual([]);
  });

  it("leave out speak when the host turned the bot's voice notes off", () => {
    const names = createMediaTools({ kind: "hosted", baseUrl: "https://api.example/v1", apiKey: "xpl_k" }, { defaults: { speak: false } }).map((tool) => tool.name);
    expect(names).not.toContain("speak");
    expect(names).toContain("generate_image");
  });

  it("describe themselves in words the agent reaches for", () => {
    const descriptions = Object.fromEntries(createMediaTools({ kind: "hosted", baseUrl: "https://api.example/v1", apiKey: "xpl_k" }).map((tool) => [tool.name, tool.description]));
    expect(descriptions.generate_image).toMatch(/draw/);
    expect(descriptions.speak).toMatch(/read something aloud/);
    expect(descriptions.generate_video).toMatch(/video/);
    expect(JSON.stringify(descriptions)).not.toMatch(/\bPi\b/);
  });
});

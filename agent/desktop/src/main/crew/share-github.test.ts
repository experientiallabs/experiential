import { describe, expect, it } from "vitest";
import { renderCrewFile } from "./share-format.js";
import { checkedPublish, publishToGitHub, readPrivateGitHubCrewFiles, uploadPageUrl } from "./share-github.js";
import { builtinTemplates } from "./templates.js";

const crew = renderCrewFile(builtinTemplates[0]!.file);

describe("GitHub publishing through the user's connector", () => {
  it("checks the form", () => {
    expect(checkedPublish({ repo: "https://github.com/acme/crews.git", base: "", path: "/crews/a.crew.md" })).toEqual({ repo: "acme/crews", base: "main", path: "crews/a.crew.md", pullRequest: true });
    expect(() => checkedPublish({ repo: "acme", path: "a.md" })).toThrow("owner/name");
    expect(() => checkedPublish({ repo: "acme/crews", path: "../x.md" })).toThrow("inside the repository");
    expect(() => checkedPublish({ repo: "acme/crews", path: "a.txt" })).toThrow(".md");
    expect(uploadPageUrl({ repo: "acme/crews", base: "main", path: "crews/a.crew.md" })).toBe("https://github.com/acme/crews/upload/main/crews");
  });

  it("commits on a new branch and opens a pull request, updating an existing file by its sha", async () => {
    const calls: [string, Record<string, unknown>][] = [];
    const result = await publishToGitHub(crew, { repo: "acme/crews", base: "main", path: "crews/launch.crew.md", pullRequest: true }, "launch-team", async (tool, args) => {
      calls.push([tool, args]);
      if (tool === "github_get_file_contents") return JSON.stringify({ sha: "abc123", type: "file" });
      if (tool === "github_create_or_update_file") return JSON.stringify({ content: { html_url: "https://github.com/acme/crews/blob/x/crews/launch.crew.md" } });
      if (tool === "github_create_pull_request") return JSON.stringify({ html_url: "https://github.com/acme/crews/pull/7" });
      return "{}";
    }, new Date("2026-12-17T10:20:00Z"));
    expect(calls.map(([tool]) => tool)).toEqual(["github_create_branch", "github_get_file_contents", "github_create_or_update_file", "github_create_pull_request"]);
    expect(calls[0]![1]).toEqual({ owner: "acme", repo: "crews", branch: "crew/launch-team-202612171020", from_branch: "main" });
    expect(calls[2]![1]).toMatchObject({ sha: "abc123", content: crew, message: "Update launch.crew.md", branch: "crew/launch-team-202612171020" });
    expect(result).toEqual({ fileUrl: "https://github.com/acme/crews/blob/x/crews/launch.crew.md", pullRequestUrl: "https://github.com/acme/crews/pull/7", branch: "crew/launch-team-202612171020" });
  });

  it("commits straight to the branch when asked, adding a new file", async () => {
    const tools: string[] = [];
    const result = await publishToGitHub(crew, { repo: "acme/crews", base: "dev", path: "a.crew.md", pullRequest: false }, "a", async (tool) => {
      tools.push(tool);
      if (tool === "github_get_file_contents") throw new Error("Not Found");
      return "{}";
    });
    expect(tools).toEqual(["github_get_file_contents", "github_create_or_update_file"]);
    expect(result).toEqual({ fileUrl: "https://github.com/acme/crews/blob/dev/a.crew.md", branch: "dev" });
  });

  it("reads Crew files from a private repository: a file (decoded or base64) and a folder", async () => {
    const file = await readPrivateGitHubCrewFiles("https://github.com/acme/secret/blob/main/team.crew.md", async (tool, args) => {
      expect([tool, args]).toEqual(["github_get_file_contents", { owner: "acme", repo: "secret", path: "team.crew.md", ref: "main" }]);
      return JSON.stringify({ type: "file", encoding: "base64", content: Buffer.from(crew).toString("base64") });
    });
    expect(file.map((entry) => entry.label)).toEqual(["team.crew.md"]);
    const folder = await readPrivateGitHubCrewFiles("https://github.com/acme/secret", async (_tool, args) => {
      if (args.path === "") return JSON.stringify([{ type: "file", path: "a.crew.md" }, { type: "file", path: "README.md" }, { type: "dir", path: "x" }]);
      return args.path === "a.crew.md" ? crew : "# readme";
    });
    expect(folder.map((entry) => entry.label)).toEqual(["a.crew.md"]);
  });
});

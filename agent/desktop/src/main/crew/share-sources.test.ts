import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { renderCrewFile } from "./share-format.js";
import { gitHubSource, readCrewFileAtUrl, readCrewFolder, readGitHubCrewFiles } from "./share-sources.js";
import { builtinTemplates } from "./templates.js";

const crew = renderCrewFile(builtinTemplates[0]!.file);

describe("Import sources", () => {
  it("maps GitHub links to what to fetch and refuses other hosts", () => {
    expect(gitHubSource("https://github.com/acme/teams/blob/main/crews/launch.crew.md")).toEqual({ kind: "file", url: "https://raw.githubusercontent.com/acme/teams/main/crews/launch.crew.md", label: "launch.crew.md", owner: "acme", repo: "teams", ref: "main", path: "crews/launch.crew.md" });
    expect(gitHubSource("https://raw.githubusercontent.com/acme/teams/main/a.md")).toMatchObject({ kind: "file", url: "https://raw.githubusercontent.com/acme/teams/main/a.md" });
    expect(gitHubSource("https://github.com/acme/teams/tree/v2/crews")).toEqual({ kind: "folder", url: "https://api.github.com/repos/acme/teams/contents/crews?ref=v2", label: "acme/teams/crews", owner: "acme", repo: "teams", ref: "v2", path: "crews" });
    expect(gitHubSource("https://github.com/acme/teams")).toMatchObject({ kind: "folder", url: "https://api.github.com/repos/acme/teams/contents/" });
    expect(() => gitHubSource("http://github.com/acme/teams")).toThrow("https://");
    expect(() => gitHubSource("https://example.com/a/b")).toThrow("Only public github.com links");
    expect(() => gitHubSource("https://github.com/acme/../x/blob/main/a.md")).toThrow();
  });

  it("reads one file or the Crew files of a folder, within the size limit", async () => {
    const pages: Record<string, string> = {
      "https://raw.githubusercontent.com/acme/teams/main/launch.crew.md": crew,
      "https://api.github.com/repos/acme/teams/contents/": JSON.stringify([
        { type: "file", name: "launch.crew.md", download_url: "https://raw.githubusercontent.com/acme/teams/main/launch.crew.md" },
        { type: "file", name: "README.md", download_url: "https://raw.githubusercontent.com/acme/teams/main/README.md" },
        { type: "file", name: "evil.md", download_url: "https://evil.example/evil.md" },
      ]),
      "https://raw.githubusercontent.com/acme/teams/main/README.md": "# Hello",
      "https://raw.githubusercontent.com/acme/teams/main/huge.md": "x".repeat(1024 * 1024 + 1),
    };
    const requested: string[] = [];
    const fetcher = async (url: string) => { requested.push(url); return url in pages ? new Response(pages[url]) : new Response("", { status: 404 }); };
    expect((await readGitHubCrewFiles("https://github.com/acme/teams/blob/main/launch.crew.md", fetcher)).map((file) => file.label)).toEqual(["launch.crew.md"]);
    expect((await readGitHubCrewFiles("https://github.com/acme/teams", fetcher)).map((file) => file.label)).toEqual(["launch.crew.md"]);
    expect(requested).not.toContain("https://evil.example/evil.md");
    await expect(readGitHubCrewFiles("https://github.com/acme/teams/blob/main/huge.md", fetcher)).rejects.toThrow("at most 1 MB");
    await expect(readGitHubCrewFiles("https://github.com/acme/teams/blob/main/missing.md", fetcher)).rejects.toThrow("no public file");
  });

  it("reads the Crew file an install link names: one fetch, no redirects, at most 1 MB", async () => {
    const seen: Array<{ url: string; redirect: string }> = [];
    const pages: Record<string, string> = { "https://teams.example.com/launch.crew.md": crew, "https://teams.example.com/notes.md": "# Not a crew",
      "https://teams.example.com/huge.crew.md": "x".repeat(1024 * 1024 + 1), "https://raw.githubusercontent.com/acme/teams/main/launch.crew.md": crew };
    const fetcher = async (url: string, init: { redirect: string }) => { seen.push({ url, redirect: init.redirect }); return url in pages ? new Response(pages[url]) : new Response("", { status: 404 }); };
    expect(await readCrewFileAtUrl("https://teams.example.com/launch.crew.md", fetcher)).toEqual([{ label: "launch.crew.md", text: crew }]);
    expect(seen).toEqual([{ url: "https://teams.example.com/launch.crew.md", redirect: "error" }]);
    await expect(readCrewFileAtUrl("https://teams.example.com/notes.md", fetcher)).rejects.toThrow();
    await expect(readCrewFileAtUrl("https://teams.example.com/huge.crew.md", fetcher)).rejects.toThrow("at most 1 MB");
    await expect(readCrewFileAtUrl("https://teams.example.com/missing.md", fetcher)).rejects.toThrow("answered 404");
    await expect(readCrewFileAtUrl("http://teams.example.com/launch.crew.md", fetcher)).rejects.toThrow("Only https");
    // A GitHub link reads like the import dialog's.
    expect((await readCrewFileAtUrl("https://github.com/acme/teams/blob/main/launch.crew.md", fetcher)).map((file) => file.label)).toEqual(["launch.crew.md"]);
  });

  it("finds the Crew files in a folder and skips other Markdown", async () => {
    const folder = await mkdtemp(join(tmpdir(), "crew-src-"));
    try {
      await writeFile(join(folder, "team.crew.md"), crew);
      await writeFile(join(folder, "notes.md"), "# Not a crew");
      expect((await readCrewFolder(folder)).map((file) => file.label)).toEqual(["team.crew.md"]);
      await rm(join(folder, "team.crew.md"));
      await expect(readCrewFolder(folder)).rejects.toThrow("has no Crew files");
    } finally { await rm(folder, { recursive: true, force: true }); }
  });
});

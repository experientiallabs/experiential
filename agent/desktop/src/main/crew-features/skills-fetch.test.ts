import { expect, it } from "vitest";
import { fetchSkillLink, skillLink } from "./skills-fetch.js";

const json = (value: unknown) => new Response(JSON.stringify(value), { status: 200 });

it("reads links: https files, GitHub pages and owner/repo; refuses plain http elsewhere and sign-ins", () => {
  expect(skillLink("Just some text")).toBeNull();
  expect(skillLink("https://example.com/skills/report/SKILL.md")).toEqual({ kind: "file", url: "https://example.com/skills/report/SKILL.md", name: "SKILL.md" });
  expect(skillLink("https://github.com/acme/skills/blob/main/report/SKILL.md")).toEqual({ kind: "file", url: "https://raw.githubusercontent.com/acme/skills/main/report/SKILL.md", name: "SKILL.md" });
  expect(skillLink("https://github.com/acme/skills/tree/main/report")).toEqual({ kind: "github", owner: "acme", repo: "skills", ref: "main", path: "report" });
  expect(skillLink("acme/skills")).toEqual({ kind: "github", owner: "acme", repo: "skills", path: "" });
  expect(skillLink("http://127.0.0.1:8080/SKILL.md")).toMatchObject({ kind: "file" });
  expect(() => skillLink("http://example.com/SKILL.md")).toThrow("Only https links");
  expect(() => skillLink("https://me:pw@example.com/SKILL.md")).toThrow("sign-in");
});

it("fetches a GitHub folder's skill files with the import's limits, leaving out what is not a skill file", async () => {
  const seen: string[] = [];
  const fetcher = (async (url: string) => {
    seen.push(url);
    if (url === "https://api.github.com/repos/acme/skills/contents/report?ref=main") return json([
      { type: "file", name: "SKILL.md", path: "report/SKILL.md", size: 40, download_url: "https://raw/acme/SKILL.md" },
      { type: "file", name: "run.sh", path: "report/run.sh", size: 10, download_url: "https://raw/acme/run.sh" },
      { type: "dir", name: "references", path: "report/references", size: 0, download_url: null },
    ]);
    if (url === "https://api.github.com/repos/acme/skills/contents/report/references?ref=main") return json([{ type: "file", name: "steps.md", path: "report/references/steps.md", size: 5, download_url: "https://raw/acme/steps.md" }]);
    if (url === "https://raw/acme/SKILL.md") return new Response("---\nname: report\ndescription: R.\n---\n\nGo.");
    if (url === "https://raw/acme/steps.md") return new Response("1. Go");
    return new Response("", { status: 404 });
  }) as unknown as typeof fetch;
  const result = await fetchSkillLink({ kind: "github", owner: "acme", repo: "skills", ref: "main", path: "report" }, fetcher);
  expect(result.files.map((file) => file.path)).toEqual(["SKILL.md", "references/steps.md"]);
  expect(result.leftOut).toEqual([{ path: "run.sh", reason: "not a skill file" }]);
  expect(result.source).toBe("github.com/acme/skills/report");
  expect(seen).not.toContain("https://raw/acme/run.sh");
  await expect(fetchSkillLink({ kind: "file", url: "https://example.com/page.html", name: "page.html" }, fetcher)).rejects.toThrow("Link a SKILL.md");
});

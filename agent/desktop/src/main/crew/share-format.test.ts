import { describe, expect, it } from "vitest";
import { checkCrewFile, crewFileName, parseCrewFile, renderCrewFile, scrubSecrets, SECRET_PLACEHOLDER, type CrewFile } from "./share-format.js";
import { builtinTemplates } from "./templates.js";
import { joinSkillFiles, skillFiles } from "../crew-features/skills-text.js";

const team: CrewFile = {
  kind: "team", name: "Launch team", description: "Ships things.", notes: "# Launch team\n\nNotes for people.",
  bots: [
    { name: "Nova", role: "Engineer", color: "green", model: "experiential-large", personality: "You write code.\nYou test it.", connectors: ["github"],
      skills: [{ name: "release-notes", description: "Write release notes.", instructions: "Read the log.\n\n```sh\ngit log\n```", manualOnly: true }] },
    { name: "Orin", role: "Researcher", color: "blue", personality: "You check facts.", connectors: [], skills: [] },
  ],
  channels: [{ name: "Launch", lead: "Nova", members: ["Orin"], responder: "auto", instructions: "Be brief." }],
};

describe("Crew files", () => {
  it("round-trips through Markdown with YAML frontmatter", () => {
    const text = renderCrewFile(team);
    expect(text.startsWith("---\nformat: exp-crew\nversion: 1\nkind: team\n")).toBe(true);
    expect(text).toContain("personality: |-\n      You write code.\n      You test it.");
    expect(parseCrewFile(text)).toEqual(team);
  });

  it("keeps a skill's reference files through export and import, and refuses a 31st file by name (GP-43)", () => {
    const skill = joinSkillFiles({ name: "pdf-tools", description: "Fill PDF forms.", instructions: "Use the forms guide." },
      [{ path: "reference.md", text: "# Reference\nField names." }, { path: "scripts/fill.py", text: "print('fill')" }]);
    const file: CrewFile = { ...team, bots: [{ ...team.bots[0]!, skills: [skill] }, team.bots[1]!] };
    const back = parseCrewFile(renderCrewFile(file));
    expect(skillFiles(back.bots[0]!.skills[0]!).map((entry) => [entry.path, entry.text])).toEqual([
      ["SKILL.md", expect.stringContaining("Use the forms guide.")], ["reference.md", "# Reference\nField names."], ["scripts/fill.py", "print('fill')"]]);
    const many = joinSkillFiles({ name: "many", description: "Many files.", instructions: "Read them." }, Array.from({ length: 31 }, (_, index) => ({ path: `f${index + 1}.md`, text: "x" })));
    const tooMany = { ...team, bots: [{ ...team.bots[0]!, skills: [many] }, team.bots[1]!] };
    expect(() => parseCrewFile(renderCrewFile(tooMany))).toThrow("carries more than 30 files: f31.md is one too many.");
  });

  it("refuses unknown fields, newer versions, broken references and the wrong kind", () => {
    const render = (patch: string) => `---\nformat: exp-crew\nversion: 1\nkind: team\nname: T\n${patch}\n---\n`;
    expect(() => parseCrewFile(render("bots:\n  - name: A\n    secret: x"))).toThrow('Bot 1 has an unknown field "secret".');
    expect(() => parseCrewFile(render("bots: []"))).toThrow("This Crew file has no bots.");
    expect(() => parseCrewFile(render("bots:\n  - name: A\nchannels:\n  - name: C\n    lead: B\n    members: [A]"))).toThrow('C\'s lead "B" is not a bot in this file.');
    expect(() => parseCrewFile(render("bots:\n  - name: A\n  - name: a"))).toThrow('Two bots in this file are named "a".');
    expect(() => parseCrewFile("---\nformat: exp-crew\nversion: 2\nkind: bot\n---\n")).toThrow("newer version");
    expect(() => parseCrewFile("---\nformat: other\n---\n")).toThrow("This is not a Crew file");
    expect(() => parseCrewFile("no frontmatter")).toThrow("no YAML frontmatter");
    expect(() => checkCrewFile({ format: "exp-crew", version: 1, kind: "bot", bots: [{ name: "A" }, { name: "B" }] })).toThrow("exactly one bot");
    expect(() => parseCrewFile(render("bots:\n  - &a {name: A}\n  - *a"))).toThrow();
  });

  it("removes credentials from text and counts them", () => {
    const { text, count } = scrubSecrets("key xpl_abcdefghijklmnop and sk-proj-abcdefghijklmnopqrstuvwx and ghp_abcdefghijklmnopqrstuvwxyz0123456789 ok");
    expect(count).toBe(3);
    expect(text).toBe(`key ${SECRET_PLACEHOLDER} and ${SECRET_PLACEHOLDER} and ${SECRET_PLACEHOLDER} ok`);
    expect(scrubSecrets("-----BEGIN RSA PRIVATE KEY-----\nabc\n-----END RSA PRIVATE KEY-----").count).toBe(1);
    expect(scrubSecrets("a plain personality").count).toBe(0);
  });

  it("names files after their contents", () => {
    expect(crewFileName("Launch team!")).toBe("launch-team.crew.md");
  });

  it("ships templates that are valid Crew files", () => {
    expect(new Set(builtinTemplates.map((template) => template.id)).size).toBe(builtinTemplates.length);
    for (const template of builtinTemplates) expect(parseCrewFile(renderCrewFile(template.file))).toEqual(template.file);
    expect(builtinTemplates.filter((template) => template.file.kind === "team").length).toBeGreaterThanOrEqual(5);
  });
});

import { describe, expect, it } from "vitest";
import { firstNameFromAbout, firstNameFromEmail, homeCopy as copyIn, type HomeFacts, type ProjectFacts } from "./home.js";
import { translate, type LocaleCode } from "./renderer/crew/locales/index.js";

const words = (locale: LocaleCode) => (key: string, vars?: Record<string, string | number>) => translate(locale, key, vars);
const homeCopy = (value: HomeFacts, now: Date, options?: { temporary?: boolean }) => copyIn(value, now, words("en"), options);

const at = (hour: number) => new Date(2026, 11, 18, hour, 15);
const project = (facts: Partial<ProjectFacts> = {}): ProjectFacts => ({ name: "acme-api", branch: "feat/login", changes: 4, tests: "npm test", code: true, readme: true, ...facts });
const facts = (value: Partial<HomeFacts> = {}): HomeFacts => ({ firstName: null, project: null, recent: [], ...value });
const labels = (copy: ReturnType<typeof homeCopy>) => copy.starters.map((starter) => starter.label);

describe("firstNameFromEmail", () => {
  it("takes a first name only when the address clearly carries one", () => {
    expect(firstNameFromEmail("silen@experientiallabs.ai")).toBe("Silen");
    expect(firstNameFromEmail("ada.lovelace@example.com")).toBe("Ada");
    expect(firstNameFromEmail("chloe_martin+work@example.com")).toBe("Chloe");
    expect(firstNameFromEmail("Bryce@example.com")).toBe("Bryce");
  });
  it("uses no name for role mailboxes, initials, digits and odd shapes", () => {
    for (const email of ["hello@acme.com", "support@acme.com", "jsmith@acme.com", "ada1987@example.com", "a.b@example.com", "xq@example.com", "not-an-email", null, "mkhan@example.com", "x.y.z.w@example.com"]) {
      expect(firstNameFromEmail(email)).toBeNull();
    }
  });
});

describe("firstNameFromAbout", () => {
  it("reads the name the user told the bots", () => {
    expect(firstNameFromAbout("- 2026-12-01 · My name is Ada Lovelace · by Nova")).toBe("Ada");
    expect(firstNameFromAbout("- 2026-12-01 · Goes by Sil")).toBe("Sil");
    expect(firstNameFromAbout("- 2026-12-01 · Prefers tabs over spaces")).toBeNull();
    expect(firstNameFromAbout(null)).toBeNull();
  });
});

describe("homeCopy", () => {
  it("greets by name and the time of day, and turns project facts into specific starters", () => {
    const copy = homeCopy(facts({ firstName: "Silen", project: project({ readme: false }), recent: [{ id: "c1", title: "Refactor the billing client" }] }), at(9));
    expect(copy.headline).toBe("Morning, Silen. What's next for acme-api?");
    expect(copy.subline).toBe("feat/login \u00b7 4 uncommitted changes");
    expect(labels(copy)).toEqual(["Review your 4 uncommitted changes on feat/login", "Run the test suite and fix what fails", "Pick up \u201cRefactor the billing client\u201d", "Write a README for acme-api"]);
    expect(copy.starters[1]).toMatchObject({ prompt: "Run the test suite (`npm test`) and fix what fails." });
    expect(copy.starters[2]).toEqual({ label: "Pick up \u201cRefactor the billing client\u201d", conversationId: "c1" });
  });
  it("speaks the window's language", () => {
    expect(copyIn(facts({ firstName: "Ada", project: project() }), at(9), words("de")).headline).not.toMatch(/What's next/);
    expect(copyIn(facts({ project: project() }), at(9), words("de")).headline).toContain("acme-api");
  });
  it("changes with the time of day and works without a name", () => {
    expect(homeCopy(facts({ project: project() }), at(14)).headline).toBe("Good afternoon. What's next for acme-api?");
    expect(homeCopy(facts({ firstName: "Ada" }), at(20)).headline).toBe("Evening, Ada. What are we working on?");
    expect(homeCopy(facts(), at(2)).headline).toBe("Working late. What are we working on?");
  });
  it("names a feature branch with no changes, offers to set up tests, and fills with general starters", () => {
    const copy = homeCopy(facts({ project: project({ changes: 0, tests: null, branch: "feat/search" }) }), at(10));
    expect(labels(copy)).toEqual(["Summarize what feat/search changes", "Set up tests for acme-api", "Explain how acme-api is organized", "Find and fix a bug"]);
    expect(copy.subline).toBe("feat/search \u00b7 clean");
    expect(labels(homeCopy(facts({ project: project({ changes: 1, branch: null }) }), at(10)))[0]).toBe("Review your 1 uncommitted change");
  });
  it("falls back to general starters when facts are missing", () => {
    const copy = homeCopy(facts({ project: project({ branch: null, changes: null, tests: null, code: false }) }), at(10));
    expect(labels(copy)).toEqual(["Explain how acme-api is organized", "Find and fix a bug", "Review recent changes for bugs", "Help me build something new"]);
    expect(copy.subline).toBe("Exp Desktop works directly in this folder.");
  });
  it("offers recent chats to pick up in a chat without a project", () => {
    const copy = homeCopy(facts({ recent: [{ id: "a", title: "Budget sheet" }, { id: "b", title: "Trip plan" }, { id: "c", title: "Older" }] }), at(10), { temporary: true });
    expect(labels(copy)).toEqual(["Pick up \u201cBudget sheet\u201d", "Pick up \u201cTrip plan\u201d", "Write a script that renames files in a folder", "Analyze a CSV and chart what stands out"]);
    expect(copy.subline).toMatch(/temporary folder/);
    expect(homeCopy(facts({ recent: [{ id: "a", title: "x".repeat(80) }] }), at(10)).starters[0]!.label.length).toBeLessThan(62);
  });
});

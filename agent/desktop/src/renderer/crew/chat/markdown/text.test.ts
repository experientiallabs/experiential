import { expect, it } from "vitest";
import { bareFileName, CELL_BREAK, compareCells, escapeCurrency, localPath, repairTables, splitBlocks, githubRefOf, resolveSettingsSection, settingsLinkSection, summarizeLink, textDirection, tokenizeInline, toCsv } from "./text.js";

it("adds a missing separator row and fits ragged rows to the header", () => {
  const fixed = repairTables("Intro\n| a | b | c |\n| 1 | 2 |\n| 3 | 4 | 5 | 6 |");
  expect(fixed).toBe("Intro\n\n| a | b | c |\n| --- | --- | --- |\n| 1 | 2 |  |\n| 3 | 4 | 5 6 |");
});

it("keeps good tables, code fences and <br> in cells", () => {
  expect(repairTables("| a | b |\n|:--|--:|\n| x<br>y | z |")).toBe(`| a | b |\n| :-- | --: |\n| x${CELL_BREAK}y | z |`);
  const fenced = "```\n| a | b |\n| 1 | 2 |\n```";
  expect(repairTables(fenced)).toBe(fenced);
  expect(repairTables("a | b in prose")).toBe("a | b in prose");
});

it("splits finished blocks and returns an open code fence while streaming", () => {
  expect(splitBlocks("One\n\nTwo\nlines\n\n- a\n\n- b").blocks).toEqual(["One", "Two\nlines", "- a\n\n- b"]);
  const streaming = splitBlocks("Intro\n\n```ts\nconst a = 1;\n\nconst b");
  expect(streaming.blocks).toEqual(["Intro"]);
  expect(streaming.open).toEqual({ language: "ts", code: "const a = 1;\n\nconst b" });
  expect(splitBlocks("```\ncode\n\nmore\n```\n\nafter")).toEqual({ blocks: ["```\ncode\n\nmore\n```", "after"], open: null });
  expect(splitBlocks("$$\na\n\nb\n$$").blocks).toHaveLength(1);
});

it("picks the direction by script majority", () => {
  expect(textDirection("שלום עולם hi")).toBe("rtl");
  expect(textDirection("Hello مرحبا")).toBe("ltr");
  expect(textDirection("123 ...")).toBeUndefined();
});

it("summarizes GitHub and other links without fetching", () => {
  expect(summarizeLink("https://github.com/acme/app/pull/42")).toEqual({ title: "Pull request 42", place: "acme/app", detail: "GitHub" });
  expect(summarizeLink("https://github.com/acme/app/issues/7")?.title).toBe("#7");
  expect(summarizeLink("https://github.com/acme/app/commit/0123456789abcdef0123456789abcdef01234567")?.title).toBe("Commit 0123456");
  expect(summarizeLink("https://github.com/acme/app")?.title).toBe("Repository");
  expect(summarizeLink("https://www.example.com/docs/a?x=1")).toEqual({ title: "example.com", place: "www.example.com", detail: "/docs/a?x=1" });
  expect(summarizeLink("not a link")).toBeNull();
});

it("finds spoilers, mentions, GitHub refs, SHAs and paths in text", () => {
  const sha = "0123456789abcdef0123456789abcdef01234567";
  const tokens = tokenizeInline(`Ask @Nova about ||the end||, see acme/app#12 and ${sha} in src/app.ts:14.`, { botNames: ["Nova"], paths: true });
  expect(tokens).toEqual([
    { kind: "text", value: "Ask " }, { kind: "mention", value: "Nova" }, { kind: "text", value: " about " },
    { kind: "spoiler", value: "the end" }, { kind: "text", value: ", see " },
    { kind: "link", value: "acme/app#12", href: "https://github.com/acme/app/issues/12" }, { kind: "text", value: " and " },
    { kind: "sha", value: sha }, { kind: "text", value: " in " }, { kind: "path", value: "src/app.ts:14", path: "src/app.ts" }, { kind: "text", value: "." },
  ]);
  expect(tokenizeInline("mail @Novak or a@Nova", { botNames: ["Nova"] })).toEqual([{ kind: "text", value: "mail @Novak or a@Nova" }]);
  expect(tokenizeInline("acme/app@abc1234 shipped")[0]).toEqual({ kind: "link", value: "acme/app@abc1234", href: "https://github.com/acme/app/commit/abc1234" });
  expect(tokenizeInline(`a${CELL_BREAK}b`)).toEqual([{ kind: "text", value: "a" }, { kind: "break" }, { kind: "text", value: "b" }]);
  expect(tokenizeInline("and/or 1/2 v1.2/3.4", { paths: true })).toEqual([{ kind: "text", value: "and/or 1/2 v1.2/3.4" }]);
});

it("recognizes local file paths and rejects lookalikes", () => {
  expect(localPath("docs/x.md")).toBe("docs/x.md");
  expect(localPath("./run.sh")).toBe("./run.sh");
  expect(localPath("/Users/me/project/a.ts:3:2")).toBe("/Users/me/project/a.ts");
  expect(localPath("~/notes/todo.txt")).toBe("~/notes/todo.txt");
  expect(localPath("C:\\work\\a.py")).toBe("C:\\work\\a.py");
  for (const bad of ["https://x.com/a.ts", "example.com/a.html", "/api/v1", "Makefile", "and/or", "1.2/3.4"]) expect(localPath(bad)).toBeNull();
});

it("writes CSV and sorts numbers by value", () => {
  expect(toCsv([["a", "b,c"], ['say "hi"', "x\ny"]])).toBe('a,"b,c"\n"say ""hi""","x\ny"');
  expect(["10", "9", "1,200", "abc"].sort(compareCells)).toEqual(["9", "10", "1,200", "abc"]);
});

it("escapes money signs but keeps math and code", () => {
  expect(escapeCurrency("It costs $5 or $10, and $x^2$ holds")).toBe("It costs \\$5 or \\$10, and $x^2$ holds");
  expect(escapeCurrency("`$5` stays\n```\n$5\n```")).toBe("`$5` stays\n```\n$5\n```");
});

it("reads GitHub issue and pull request links", () => {
  expect(githubRefOf("https://github.com/acme/app/issues/7")).toEqual({ owner: "acme", repo: "app", kind: "issues", number: 7 });
  expect(githubRefOf("https://github.com/acme/app.js/pull/42/")).toEqual({ owner: "acme", repo: "app.js", kind: "pull", number: 42 });
  for (const bad of ["https://github.com/acme/app/pull/42/files", "http://github.com/a/b/issues/1", "https://gitlab.com/a/b/issues/1", "https://github.com/acme/app", "x"]) {
    expect(githubRefOf(bad)).toBeNull();
  }
});

it("reads app-settings links and resolves their section", () => {
  expect(settingsLinkSection("exp-code://settings/Connectors")).toBe("connectors");
  expect(settingsLinkSection("exp-code://settings/crew-schedules/")).toBe("crew-schedules");
  for (const bad of ["exp-code://settings/", "exp-code://settings/a/b", "exp-code://app/index.html", "https://settings/connectors", "exp-code://settings/<x>"]) {
    expect(settingsLinkSection(bad)).toBeNull();
  }
  const builtIn = ["general", "connectors"];
  expect(resolveSettingsSection("connectors", builtIn, [])).toBe("connectors");
  expect(resolveSettingsSection("schedules", builtIn, ["crew-schedules"])).toBe("crew-schedules");
  expect(resolveSettingsSection("crew-schedules", builtIn, ["crew-schedules"])).toBe("crew-schedules");
  expect(resolveSettingsSection("nope", builtIn, ["crew-schedules"])).toBeNull();
});

it("links a bare file name in inline code, but not versions, domains or plain words", () => {
  expect(bareFileName("notes.md")).toBe("notes.md");
  expect(bareFileName("run.sh")).toBe("run.sh");
  expect(bareFileName(".env")).toBeNull();
  for (const text of ["example.com", "v1.2.3", "1.5", "hello", "a b.md"]) expect(bareFileName(text)).toBeNull();
});

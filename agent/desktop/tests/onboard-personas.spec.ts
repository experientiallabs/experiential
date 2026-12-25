import { expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { startFakeCloudAgents } from "../../src/testing/fake-cloud-agents.js";
import { MODELS } from "./crew-helpers.js";
import { approveSignIn, launchFirstRun, Walk } from "./onboard-walk.js";
import { allText, answerDialogs, put, TEST_BOT_APP } from "./setup-helpers.js";

/**
 * One first-time person per test, each on a fresh profile, walked through clicks only. Each walk is held
 * to a budget of clicks and screens to its first useful result (a bot that answered, an automation set
 * up, a setup moved), so a change that adds a step or a screen fails here. ONBOARD_SHOTS=<folder> keeps
 * a picture of every screen.
 */

async function withRun(name: string, body: (root: string, gateway: FakeGateway) => Promise<void>) {
  const root = await mkdtemp(join(tmpdir(), `exp-desktop-onboard-${name}-`));
  const gateway = await startFakeGateway([], MODELS);
  try { await body(root, gateway); } finally { await gateway.close(); await rm(root, { recursive: true, force: true }); }
}
async function sendAndWait(walk: Walk, text: string, reply: string): Promise<void> {
  const box = walk.page.getByRole("textbox", { name: /^Message/ }).first();
  await walk.fill(box, text, "typed");
  await walk.press(box, "Enter", "sent");
  await expect(walk.page.getByText(reply).first()).toBeVisible({ timeout: 30_000 });
  await walk.look("answered");
}
const budget = (walk: Walk, clicks: number, screens: number) => {
  expect(walk.clicks, `${walk.name}: clicks along ${walk.screens.join(" > ")}`).toBeLessThanOrEqual(clicks);
  expect(walk.screens.length, `${walk.name}: screens ${walk.screens.join(" > ")}`).toBeLessThanOrEqual(screens);
};

test("Onboarding, a founder with nothing installed (Crew): sign in, Start fresh, a named bot ready, a reply and a morning automation", async () => withRun("founder-crew", async (root, gateway) => {
  const { app, page } = await launchFirstRun(root, gateway, "crew", { signedIn: false });
  try {
    const walk = new Walk(page, app, "founder-crew");
    await walk.look("signed out");
    // Crew's sign-in says what it is for in plain words, and that a new account starts there too.
    await expect(page.getByText("Sign in, or create an account, in your browser.")).toBeVisible();
    await expect(page.getByText(/writes code/)).toHaveCount(0);
    await walk.click(page.getByRole("button", { name: "Sign in with Experiential" }));
    await approveSignIn(app);
    const start = page.getByRole("dialog", { name: "How do you want to start?" });
    await expect(start).toBeVisible({ timeout: 15_000 });
    await walk.look("start");
    await walk.click(start.getByRole("button", { name: "Start fresh" }));
    // One welcome screen: the name and the permissions together, two steps in all.
    const welcome = page.getByRole("dialog", { name: "Welcome to Crew" });
    await expect(welcome.getByText("1 of 2", { exact: true })).toBeVisible();
    await expect(welcome.getByRole("switch", { name: "Notifications" })).toBeChecked();
    await walk.click(welcome.getByRole("button", { name: "Continue" }));
    // The first bot comes named: Create works without typing anything.
    const first = page.getByRole("dialog", { name: "Your first bot" });
    await expect(first.getByRole("textbox", { name: "Name" })).toHaveValue("Nova");
    await walk.click(first.getByRole("button", { name: "Create bot" }));
    await expect(page.getByRole("dialog")).toHaveCount(0);
    gateway.script([{ text: "Good morning! Three meetings today and two emails need replies." }]);
    await sendAndWait(walk, "Send me a morning briefing every day at 7 and help me draft emails", "Three meetings today");
    budget(walk, 5, 5);
    // The repeating request becomes an automation in two clicks; the action does not come back under its own request.
    await walk.click(page.getByRole("button", { name: "Make it an automation" }));
    gateway.script([{ text: "Done. Your briefing runs every day at 7:00." }]);
    await walk.click(page.getByRole("dialog", { name: "What should happen?" }).getByRole("button", { name: "Set it up", exact: true }));
    await expect(page.getByText("Your briefing runs every day")).toBeVisible({ timeout: 30_000 });
    await expect(page.getByRole("button", { name: "Make it an automation" })).toHaveCount(0);
    budget(walk, 7, 7);
    await walk.summary();
  } finally { await app.close(); }
}));

test("Onboarding, a founder with nothing installed (classic): sign in, Start fresh and a reply in three clicks", async () => withRun("founder-classic", async (root, gateway) => {
  const { app, page } = await launchFirstRun(root, gateway, "classic", { signedIn: false });
  try {
    const walk = new Walk(page, app, "founder-classic");
    await walk.look("signed out");
    await walk.click(page.getByRole("button", { name: "Sign in with Experiential" }));
    await approveSignIn(app);
    const start = page.getByRole("dialog", { name: "How do you want to start?" });
    await expect(start).toBeVisible({ timeout: 15_000 });
    await walk.click(start.getByRole("button", { name: "Start fresh" }));
    gateway.script([{ text: "Here is a draft email to your landlord." }]);
    await sendAndWait(walk, "Draft an email to my landlord about the heating", "Here is a draft email");
    budget(walk, 3, 4);
    await walk.summary();
  } finally { await app.close(); }
}));

for (const variant of ["crew", "classic"] as const) {
  test(`Onboarding, a founder with cloud agents (${variant}): the start screen says why to pick a cloud agent, and a weekday morning briefing is four clicks away`, async () => withRun(`founder-cloud-${variant}`, async (root, gateway) => {
    const cloud = await startFakeCloudAgents();
    const { app, page } = await launchFirstRun(root, gateway, variant, { signedIn: false, env: { EXP_CODE_DESKTOP_CLOUD_ORIGIN: cloud.origin } });
    try {
      const walk = new Walk(page, app, `founder-cloud-${variant}`);
      await walk.look("signed out");
      await walk.click(page.getByRole("button", { name: "Sign in with Experiential" }));
      await approveSignIn(app);
      const row = page.getByRole("dialog", { name: "How do you want to start?" }).getByRole("button", { name: /Make a cloud agent/ });
      await expect(row).toContainText("Works while this computer sleeps", { timeout: 15_000 });
      await walk.click(row);
      const dialog = page.getByRole("dialog", { name: variant === "crew" ? "New cloud bot" : "New cloud session" });
      await walk.fill(dialog.getByLabel("Name"), "Morning briefing");
      await walk.fill(dialog.getByLabel("What it should do"), "My meetings today and the emails that need a reply.");
      await walk.click(dialog.getByRole("radio", { name: "On a schedule" }), "schedule");
      await walk.click(dialog.getByRole("button", { name: "Create" }), "created");
      // The agent exists in the cloud with its weekday schedule, and its chat is open.
      await expect.poll(() => cloud.agents().map((agent) => agent.name)).toEqual(["Morning briefing"]);
      expect(cloud.agents()[0]!.schedule).toMatchObject({ cron: expect.any(String) });
      await expect(page.getByRole("heading", { name: "Morning briefing" }).or(page.getByRole("button", { name: /Morning briefing/ })).first()).toBeVisible();
      budget(walk, 4, 4);
      await walk.summary();
    } finally { await app.close(); await cloud.close(); }
  }));
}

/** A developer's home: Claude Code with instructions, three subagents, skills and servers (one with a token), and Codex with its own. */
async function developerHome(root: string): Promise<void> {
  await put(join(root, ".claude", "CLAUDE.md"), "# How I work\n\nI build a Next.js app with Postgres. Prefer small diffs and tests first.\n");
  for (const [name, description, model] of [["reviewer", "Reviews pull requests for bugs", "opus"], ["test-writer", "Writes missing tests", "sonnet"], ["docs", "Keeps the README current", "haiku"]]) {
    await put(join(root, ".claude", "agents", `${name}.md`), `---\nname: ${name}\ndescription: ${description}\nmodel: ${model}\ntools: Read, Grep\n---\n\nDo the job well.\n`);
  }
  await put(join(root, ".claude", "skills", "release-notes", "SKILL.md"), "---\nname: release-notes\ndescription: Draft release notes.\n---\n\nGroup changes by kind.\n");
  await put(join(root, ".claude", "commands", "ship.md"), "---\ndescription: Ship the branch\n---\n\nRun the checklist.\n");
  await put(join(root, ".claude.json"), JSON.stringify({ mcpServers: {
    github: { type: "http", url: "https://api.githubcopilot.com/mcp/", headers: { Authorization: "Bearer ghp_onboardonboardonboardonboard01" } },
    linear: { type: "http", url: "https://mcp.linear.app/mcp" },
  } }));
  await put(join(root, ".codex", "AGENTS.md"), "Always run the type checker before saying a change is done.\n");
  await put(join(root, ".codex", "config.toml"), '[mcp_servers.sentry]\nurl = "https://mcp.sentry.dev/mcp"\nbearer_token_env_var = "SENTRY_TOKEN"\n');
  await put(join(root, ".codex", "agents", "planner.toml"), 'name = "planner"\ndescription = "Plans a change before coding"\ndeveloper_instructions = "Write a short plan."\n');
}

for (const variant of ["crew", "classic"] as const) {
  test(`Onboarding, a developer with Claude Code and Codex (${variant}): both setups come in from the first run, then a reply`, async () => withRun(`developer-${variant}`, async (root, gateway) => {
    await developerHome(root);
    const { app, page } = await launchFirstRun(root, gateway, variant);
    try {
      const walk = new Walk(page, app, `developer-${variant}`);
      const start = page.getByRole("dialog", { name: "How do you want to start?" });
      await expect(start.getByRole("button", { name: /from Codex/ })).toBeVisible();
      await walk.look("start");
      await walk.click(start.getByRole("button", { name: /from Claude Code/ }));
      await walk.click(page.getByRole("dialog", { name: "Review what comes in" }).getByRole("button", { name: "Import" }));
      // The other tool found here is one click from the Done screen, not a trip to Settings.
      const done = page.getByRole("dialog", { name: "Brought in" });
      await expect(done.getByRole("button", { name: /from Claude Code/ })).toHaveCount(0);
      await walk.click(done.getByRole("button", { name: /Bring your setup from Codex/ }));
      await walk.click(page.getByRole("dialog", { name: "Review what comes in" }).getByRole("button", { name: "Import" }));
      await expect(page.getByRole("dialog", { name: "Brought in" }).getByRole("button", { name: /Bring your setup from/ })).toHaveCount(0);
      await walk.click(page.getByRole("dialog", { name: "Brought in" }).getByRole("button", { name: "Continue" }));
      if (variant === "crew") await walk.click(page.getByRole("dialog", { name: "Welcome to Crew" }).getByRole("button", { name: "Start chatting" }));
      await expect(page.getByRole("dialog")).toHaveCount(0);
      const instructions = variant === "classic" ? await page.evaluate(() => window.desktop.setup.instructions())
        : (await page.evaluate(async () => (await window.desktop.crew.invoke("memory", "read", { kind: "person" }, "ABOUT.md") as { text: string }).text));
      expect(instructions).toContain("small diffs");
      expect(instructions).toContain("type checker");
      gateway.script([{ text: "Two bugs: a null check and a missing await." }]);
      await sendAndWait(walk, "Review my last change", "Two bugs");
      budget(walk, variant === "crew" ? 7 : 6, variant === "crew" ? 7 : 6);
      expect(await allText(join(root, "app"))).not.toContain("ghp_onboardonboardonboardonboard01");
      await walk.summary();
    } finally { await app.close(); }
  }));
}

test("Onboarding, someone coming from another bot app (Crew): its bots, memory and automations in, and the Done screen says what came", async () => withRun("bot-app", async (root, gateway) => {
  const folder = join(root, TEST_BOT_APP);
  await put(join(folder, "bots.json"), JSON.stringify([{ id: "b1", name: "Ada", title: "Researcher", soul: "Careful.", color: "blue" }, { id: "b2", name: "Bo", title: "Writer", soul: "Drafts." }]));
  await put(join(folder, "config.json"), JSON.stringify({ apiKey: "sk-live-onboard-0003" }));
  await put(join(folder, "workspaces", "b1", "MEMORY.md"), "- Team ships on Fridays.\n");
  await put(join(folder, "routines.json"), JSON.stringify({ routines: [{ id: "r1", name: "Morning digest", prompt: "Summarize.", botId: "b1", schedule: { type: "daily", time: "08:00", weekdays: [] } }] }));
  const { app, page } = await launchFirstRun(root, gateway, "crew");
  try {
    const walk = new Walk(page, app, "bot-app");
    const start = page.getByRole("dialog", { name: "How do you want to start?" });
    await walk.look("start");
    await walk.click(start.getByRole("button", { name: /Bots found on this computer/ }));
    await walk.click(page.getByRole("dialog", { name: "Review what comes in" }).getByRole("button", { name: "Import" }));
    const done = page.getByRole("dialog", { name: "Brought in" });
    await expect(done.locator('[data-result="groups"]')).toHaveText("Bots 2, Memory 1, Automations 1");
    await walk.click(done.getByRole("button", { name: "Continue" }));
    await walk.click(page.getByRole("dialog", { name: "Welcome to Crew" }).getByRole("button", { name: "Start chatting" }));
    gateway.script([{ text: "Ada here. The team ships on Fridays." }]);
    await sendAndWait(walk, "When do we ship?", "Ada here");
    budget(walk, 5, 5);
    expect(await allText(join(root, "app"))).not.toContain("sk-live-onboard-0003");
    await walk.summary();
  } finally { await app.close(); }
}));

for (const variant of ["crew", "classic"] as const) for (const kind of ["clean", "sloppy"] as const) {
  test(`Onboarding, a ChatGPT power user (${variant}, ${kind} answer): Ask your AI keeps the setup and leaves out only the app it cannot connect`, async () => withRun(`ask-${variant}-${kind}`, async (root, gateway) => {
    // A real model's answer to the copied prompt (it names HubSpot, which the directory does not have).
    const real = await readFile(resolve("tests", "fixtures", "ask-ai-answer.txt"), "utf8");
    const answer = kind === "clean" ? real
      : `Sure! Here's your setup based on what I remember:\n\n${real.replace(/```json|```/g, "").trim().replace(/\n\s*}\s*$/, ",\n}")}\n\nWant me to add more bots?`;
    const { app, page } = await launchFirstRun(root, gateway, variant);
    try {
      const walk = new Walk(page, app, `ask-${variant}-${kind}`);
      await walk.look("start");
      await walk.click(page.getByRole("dialog", { name: "How do you want to start?" }).getByRole("button", { name: /Ask your AI/ }));
      const ask = page.getByRole("dialog", { name: "Ask your AI" });
      await walk.click(ask.getByRole("button", { name: "Copy prompt" }));
      // The prompt names the apps the app can connect, so an assistant can pick from them.
      await expect(ask.getByRole("button", { name: "Copied" })).toBeVisible();
      // (Read from the app, not the system clipboard, which other programs on this computer share.)
      expect(await page.evaluate(() => window.desktop.setup.prompt())).toMatch(/notion, .*slack/);
      await walk.fill(ask.getByRole("textbox", { name: "Its answer" }), answer, "pasted");
      await walk.click(ask.getByRole("button", { name: "Review" }));
      const review = page.getByRole("dialog", { name: "Review what comes in" });
      await expect(review).toContainText("Left out, not in the connector list: hubspot.");
      await expect(review.getByRole("region", { name: "Instructions" })).toContainText("From your AI");
      // A directory app nobody signed in to yet is new here, not "Already here", and comes in checked.
      const notion = review.getByRole("region", { name: "Connectors" }).locator(".setup-item", { hasText: "notion" });
      await expect(notion.getByRole("checkbox")).toBeChecked();
      await expect(notion).not.toContainText("Already here");
      await expect(notion).not.toContainText("notion notion");
      await walk.click(review.getByRole("button", { name: "Import" }));
      await walk.click(page.getByRole("dialog", { name: "Brought in" }).getByRole("button", { name: "Continue" }));
      if (variant === "crew") await walk.click(page.getByRole("dialog", { name: "Welcome to Crew" }).getByRole("button", { name: "Start chatting" }));
      await expect(page.getByRole("dialog")).toHaveCount(0);
      gateway.script([{ text: "Here is your Monday digest, in bullets." }]);
      await sendAndWait(walk, "Draft my Monday metrics digest", "Here is your Monday digest");
      budget(walk, variant === "crew" ? 7 : 6, variant === "crew" ? 6 : 5);
      if (variant === "crew") expect((await page.evaluate(() => window.desktop.crew.roster())).bots.map((bot) => bot.name)).toContain("Digest Writer");
      await walk.summary();
    } finally { await app.close(); }
  }));
}

for (const variant of ["crew", "classic"] as const) {
  test(`Onboarding, moving computers (${variant}): export everything on one profile, bring it in on a fresh one, no secret and no unused app travels`, async () => withRun(`moving-${variant}`, async (root, gateway) => {
    const fresh = await mkdtemp(join(tmpdir(), "exp-desktop-onboard-moving-b-"));
    let app: ElectronApplication | undefined;
    try {
      let page: Page;
      ({ app, page } = await launchFirstRun(root, gateway, variant, { env: { EXP_CODE_DESKTOP_ONBOARDING: "off" } }));
      if (variant === "crew") {
        const nova = await page.evaluate(() => window.desktop.crew.saveBot(null, { name: "Nova", role: "Research", personality: "Cites sources.", model: "experiential-small", color: "teal" }));
        await page.evaluate(async (id) => { await window.desktop.crew.invoke("memory", "add", { kind: "bot", id }, "The client is Acme."); }, nova.id);
        await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "crew-roster" }));
      } else {
        await page.evaluate(() => window.desktop.saveSkill(null, "app", { name: "cite", description: "Cite sources.", instructions: "Always cite." }, true));
      }
      await page.evaluate(() => window.desktop.addCustomServer({ name: "docs", transport: "http", url: "https://docs.example.com/mcp", headers: { Authorization: "Bearer sk-live-onboard-0005" } }, { enabled: true }));
      const file = join(root, "Documents", "everything.crew.md");
      await put(file, "");
      await answerDialogs(app, { save: file });
      const walk = new Walk(page, app, `moving-${variant}-a`);
      await walk.look("profile A");
      await walk.click(page.getByRole("button", { name: /Account|walk@/ }).last(), "account menu");
      await walk.click(page.getByRole("menuitem", { name: /^Settings/ }).first(), "settings");
      await walk.click(page.getByRole("tab", { name: "Import and export" }).or(page.getByRole("button", { name: "Import and export" })).first());
      await walk.click(page.locator('[data-action="setup-export"]').first(), "exported");
      await expect.poll(async () => (await readFile(file, "utf8")).length).toBeGreaterThan(10);
      budget(walk, 4, 3);
      const text = await readFile(file, "utf8");
      expect(text).not.toContain("sk-live-onboard-0005");
      // Only apps in use travel: the directory's other entries stay behind.
      expect(text).toContain("docs");
      expect(text).not.toMatch(/catalog: (airtable|canva|context7)/);
      await app.close(); app = undefined;

      ({ app, page } = await launchFirstRun(fresh, gateway, variant));
      const walkB = new Walk(page, app, `moving-${variant}-b`);
      await answerDialogs(app, { open: file });
      await walkB.look("start");
      await walkB.click(page.getByRole("dialog", { name: "How do you want to start?" }).getByRole("button", { name: "Import a file" }));
      await walkB.click(page.getByRole("dialog", { name: "Review what comes in" }).getByRole("button", { name: "Import" }));
      await walkB.click(page.getByRole("dialog", { name: "Brought in" }).getByRole("button", { name: "Continue" }));
      if (variant === "crew") await walkB.click(page.getByRole("dialog", { name: "Welcome to Crew" }).getByRole("button", { name: "Start chatting" }));
      await expect(page.getByRole("dialog")).toHaveCount(0);
      budget(walkB, variant === "crew" ? 4 : 3, variant === "crew" ? 5 : 4);
      if (variant === "crew") expect((await page.evaluate(() => window.desktop.crew.roster())).bots.map((bot) => bot.name)).toEqual(["Nova"]);
      else expect((await page.evaluate(() => window.desktop.readSkill(null, { scope: "app", name: "cite" }))).instructions).toContain("Always cite.");
      expect(await allText(join(fresh, "app"))).not.toContain("sk-live-onboard-0005");
      await walk.summary(); await walkB.summary();
    } finally { await app?.close(); await rm(fresh, { recursive: true, force: true }); }
  }));
}

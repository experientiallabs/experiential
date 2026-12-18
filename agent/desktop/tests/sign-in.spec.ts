import { _electron as electron, expect, test, type ElectronApplication } from "@playwright/test";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway } from "../../src/testing/fake-gateway.js";
import { decryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";

test("remote sign-in, cancellation, account switching, branding, and saved login", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-sign-in-"));
  const gateway = await startFakeGateway();
  gateway.setRead("/api/models", { total: 1, models: [{ model: { slug: "fake-model" },
    providers: [{ id: "lane", provider: "test", plan_discounts: { pro: 20 } }] }] });
  gateway.setRead("/api/v1/credits", { data: { total_credits: 25, total_usage: 12.6, plan: {
    tier: "pro", free_core: null, org_wide: [{ window: "day", used_tokens: 84_000, limit_tokens: 200_000 }],
    included_models: [{ slug: "sample-model", name: "Sample", windows: [{ window: "day", used_tokens: 1, limit_tokens: 10 }] }],
    allowance: { today: { used_credits: 1, limit_credits: 100 } },
  } } });
  let application: ElectronApplication | undefined;
  const launch = async () => {
    const saved = await holdTestCredentials(root);
    application = await electron.launch({
      chromiumSandbox: true,
      ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: ["--use-mock-keychain"] } : { args: [resolve("."), "--use-mock-keychain"] }),
      env: { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(), ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}), EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
        EXP_CODE_GATEWAY: "local", EXP_CODE_BASE_URL: "http://127.0.0.1:1/v1", EXP_PLATFORM_URL: "http://127.0.0.1:1", EXP_GATEWAY_KEY: "local-key", EXP_API_KEY: "xpl_old_environment_key" },
    });
    await installTestEncryption(application, root, saved);
    await application.evaluate(({ shell }) => {
      const state = globalThis as unknown as { approvalUrls: string[]; externalUrls: string[] };
      state.approvalUrls = [];
      state.externalUrls = [];
      shell.openExternal = async (url) => {
        (new URL(url).pathname === "/cli/auth" ? state.approvalUrls : state.externalUrls).push(url);
      };
    });
    const page = await application.firstWindow();
    if (saved) await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
    return page;
  };
  const approval = async (count: number) => {
    await expect.poll(() => application!.evaluate(() => (globalThis as unknown as { approvalUrls: string[] }).approvalUrls.length)).toBe(count);
    const url = new URL(await application!.evaluate(() => (globalThis as unknown as { approvalUrls: string[] }).approvalUrls.at(-1)!));
    expect(url.origin).toBe("https://platform.experientiallabs.ai");
    expect(url.pathname).toBe("/cli/auth");
    expect(url.searchParams.get("desktop_account")).toBe("1");
    return url;
  };
  const approve = async (url: URL, key: string, state = url.searchParams.get("state")!, email = "jordan@example.test") => {
    const callback = new URL(`http://127.0.0.1:${url.searchParams.get("port")}/callback`);
    callback.searchParams.set("state", state); callback.searchParams.set("token", key);
    callback.searchParams.set("account_email", email);
    return fetch(callback);
  };
  try {
    let page = await launch();
    await expect(page).toHaveTitle("exp-code");
    await expect(page.getByRole("heading", { name: "Sign in to exp-code" })).toBeVisible();
    await expect(page.getByRole("region", { name: "Account usage" })).toHaveCount(0);
    await page.evaluate(() => document.fonts.ready);
    expect(await page.evaluate(() => [...document.fonts].some((font) => font.family === "Geist" && font.status === "loaded"))).toBe(true);
    await expect(page.getByRole("img", { name: "Experiential", exact: true })).toHaveCount(2);
    expect(await page.getByRole("img", { name: "Experiential", exact: true }).evaluateAll((images) => images.every((image) => (image as HTMLImageElement).naturalWidth > 0))).toBe(true);
    await expect(page.getByText("E", { exact: true })).toHaveCount(0);
    await page.screenshot({ path: testInfo.outputPath("remote-sign-in.png") });
    const { appPath, packaged, profileName } = await application!.evaluate(({ app }) => ({ appPath: app.getAppPath(), packaged: app.isPackaged, profileName: app.getName() }));
    expect(profileName).toBe("EXP Code");
    expect((await readFile(join(appPath, "dist/branding/experiential.png"))).subarray(1, 4).toString()).toBe("PNG");
    if (packaged && process.platform === "darwin") {
      const plist = await readFile(resolve(appPath, "../../Info.plist"), "utf8");
      expect(plist).toMatch(/<key>CFBundleDisplayName<\/key>\s*<string>exp-code<\/string>/);
      expect(plist).toMatch(/<key>CFBundleIdentifier<\/key>\s*<string>ai\.experientiallabs\.exp-code<\/string>/);
      const icon = plist.match(/<key>CFBundleIconFile<\/key>\s*<string>([^<]+)<\/string>/)?.[1];
      expect(icon).toBeTruthy();
      expect(await readFile(resolve(appPath, "..", icon!))).toEqual(await readFile(join(appPath, "dist/branding/experiential.icns")));
    }
    await page.getByRole("button", { name: "Sign in with Experiential", exact: true }).click();
    const first = await approval(1);
    await page.getByRole("button", { name: "Cancel", exact: true }).click();
    await expect(page.getByRole("button", { name: "Sign in with Experiential", exact: true })).toBeVisible();
    await page.getByRole("button", { name: "Sign in with Experiential", exact: true }).click();
    const second = await approval(2);
    expect(second.searchParams.get("state")).not.toBe(first.searchParams.get("state"));
    expect((await approve(second, "xpl_desktop_signed_in", "wrong-state")).status).toBe(400);
    expect((await approve(second, "xpl_desktop_signed_in")).status).toBe(200);
    await expect(page.getByText("Remote gateway connected", { exact: true })).toBeVisible();
    const usage = page.getByRole("region", { name: "Account usage" });
    await expect(usage.getByRole("link").getByText("1,240")).toBeVisible();
    await expect.poll(() => page.evaluate(async () => (await window.desktop.state()).models[0]?.promotion)).toBe("20% off");
    expect(gateway.requests.filter((request) => request.path === "/api/v1/credits")).toHaveLength(1);
    await expect(usage.getByRole("progressbar", { name: "Daily plan usage" })).toHaveAttribute("aria-valuetext", "42% used. 84,000 of 200,000 tokens used today");
    await expect(usage).not.toContainText(/tokens|84K|200K/i);
    const creditLink = usage.getByRole("link");
    const creditsUrl = "https://platform.experientiallabs.ai/credits";
    await expect(creditLink).toHaveCount(1);
    await expect(creditLink).toHaveAttribute("href", creditsUrl);
    await creditLink.getByText("Credits", { exact: true }).click();
    await creditLink.getByRole("progressbar", { name: "Daily plan usage" }).click();
    await creditLink.focus();
    await page.keyboard.press("Enter");
    await expect.poll(() => application!.evaluate(() => (globalThis as unknown as { externalUrls: string[] }).externalUrls))
      .toEqual([creditsUrl, creditsUrl, creditsUrl]);
    await page.keyboard.press("Tab");
    await expect(page.getByRole("button", { name: "jordan@example.test", exact: true })).toBeFocused();
    await expect(page).toHaveURL("exp-code://app/index.html");
    await expect(page.getByRole("textbox", { name: "Message", exact: true })).toBeVisible();
    expect(await page.evaluate(async () => JSON.stringify(await window.desktop.state()))).not.toContain("xpl_");
    await application!.evaluate(({ dialog }, folder) => { dialog.showOpenDialog = async () => ({ canceled: false, filePaths: [folder] }); }, root);
    await page.getByRole("button", { name: "Add project", exact: true }).click();
    await page.getByPlaceholder("Ask exp-code to work in this folder...", { exact: true }).fill("Wait until the account switch finishes");
    await expect(page.getByRole("button", { name: "Send", exact: true })).toBeEnabled();
    await page.getByRole("button", { name: "jordan@example.test", exact: true }).click();
    await page.getByRole("menuitem", { name: "Switch account", exact: true }).click();
    await approval(3);
    await expect(usage).toHaveCount(0);
    await expect(page.getByRole("button", { name: "Send", exact: true })).toBeDisabled();
    await page.getByRole("textbox", { name: "Message", exact: true }).press("Enter");
    const blocked = await page.evaluate(async () => {
      const state = await window.desktop.state();
      try { await window.desktop.send({ project: state.projects[0]! }, "blocked", state.models[0]!.id); return "started"; }
      catch (error) { return (error as Error).message; }
    });
    expect(blocked).toContain("Finish or cancel sign-in");
    expect((await page.evaluate(() => window.desktop.state())).conversations).toHaveLength(0);
    await page.getByRole("button", { name: "Cancel sign-in", exact: true }).click();
    await expect(page.getByRole("button", { name: "Send", exact: true })).toBeEnabled();
    await page.getByRole("button", { name: "jordan@example.test", exact: true }).click();
    await page.getByRole("menuitem", { name: "Switch account", exact: true }).click();
    gateway.setRead("/api/v1/credits", { data: { total_credits: 1, total_usage: 1, plan: null } });
    expect((await approve(await approval(4), "xpl_desktop_second_account", undefined, "sam@example.test")).status).toBe(200);
    await expect(page.getByRole("button", { name: "sam@example.test" })).toBeVisible();
    await expect(page.getByRole("button", { name: "jordan@example.test" })).toHaveCount(0);
    // The summary link, not the credits hover card beside it, which shows a second "0".
    await expect(usage.getByRole("link").getByText("0", { exact: true })).toBeVisible();
    await expect(usage.getByRole("link").getByText("View on Credits", { exact: true })).toBeVisible();
    await expect(usage.getByRole("progressbar")).toHaveCount(0);
    const encrypted = await readFile(join(root, "app/login.enc"));
    expect(encrypted.toString()).not.toContain("xpl_");
    const saved = decryptTestCredentials(encrypted);
    expect(saved.accountEmail).toBe("sam@example.test");
    expect(saved.hostedKey).toBe("xpl_desktop_second_account");
    expect(saved.baseUrl).toBe(gateway.baseUrl);
    await expect(readFile(join(root, "config/agent/credentials.json"))).rejects.toMatchObject({ code: "ENOENT" });

    const evals = "/api/orgs/second/evaluations/results";
    gateway.setRead("/api/whoami", { org_id: "second" });
    gateway.setRead(evals, { error: "Provisioning key required" }, 403);
    gateway.script([{ calls: [{ name: "experiential_evals", arguments: { kind: "results" } }] }, { text: "This key cannot read evaluations." }]);
    await page.getByRole("textbox", { name: "Message", exact: true }).fill("List my evaluations");
    await page.getByRole("button", { name: "Send", exact: true }).click();
    const review = page.getByRole("region", { name: "Tool approval" });
    await expect(review).toBeVisible();
    expect(gateway.requests.some((request) => request.path === evals)).toBe(false);
    await review.getByRole("button", { name: "Approval options" }).click();
    await review.getByRole("menuitem", { name: "Allow once" }).click();
    await expect(page.getByText("This key cannot read evaluations.", { exact: true })).toBeVisible({ timeout: 30_000 });
    expect(gateway.requests.find((request) => request.path === evals)).toMatchObject({ method: "GET", headers: { authorization: `Bearer ${saved.hostedKey}` } });
    expect(JSON.stringify(gateway.completions().at(-1)?.messages)).toContain("Provisioning key required");

    await application!.close(); application = undefined;
    gateway.setRead("/api/v1/credits", { data: { plan: {
      org_wide: [], allowance: { today: { used_credits: 7, limit_credits: 10 } }, free_core: null,
      included_models: [{ slug: "sample-model", name: "Sample", windows: [{ window: "day", used_tokens: 4, limit_tokens: 20 }] }],
    } } });
    page = await launch();
    await expect(page.getByRole("button", { name: "sam@example.test" })).toBeVisible();
    const reopenedUsage = page.getByRole("region", { name: "Account usage" });
    await expect(reopenedUsage.getByText("No shared daily limit")).toBeVisible();
    await expect(reopenedUsage.getByText("View model limit")).toBeVisible();
    await expect(reopenedUsage.getByRole("progressbar")).toHaveCount(0);
    await expect(page.getByText("Remote gateway connected", { exact: true })).toBeVisible();
    expect(await application!.evaluate(() => (globalThis as unknown as { approvalUrls: string[] }).approvalUrls)).toHaveLength(0);
  } finally { await application?.close(); await gateway.close(); await rm(root, { recursive: true, force: true }); }
});

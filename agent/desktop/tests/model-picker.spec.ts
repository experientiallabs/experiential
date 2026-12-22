import { _electron as electron, expect, test, type ElectronApplication } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, installTestEncryption } from "./credentials.js";

test("shows the account's promotions and token prices first and sends the selected callable ID", async () => {
  const root = await mkdtemp(join(tmpdir(), "desktop-picker-"));
  const gateway = await startFakeGateway();
  const initialModels = [
    { id: "sample-coder", supports_reasoning: true },
    { id: "sample-coder:free", supports_reasoning: true, context_window_tokens: 128000 },
    { id: "sample-plan", context_window_tokens: 1000000 }
  ];
  gateway.setModels(initialModels);
  gateway.setRead("/api/v1/credits", { data: { plan: null } });
  gateway.setRead("/api/models", { viewer_plan: "pro", total: 2, models: ["sample-plan", "sample-coder"].map((slug) => ({
    model: { slug }, default_provider_ids: ["primary"], providers: [{ id: "primary", provider: "test",
      input_nano_usd_per_million: 500000000, output_nano_usd_per_million: 3000000000, cached_input_nano_usd_per_million: 50000000,
      plan_discounts: { pro: slug === "sample-plan" ? 50 : 0 } }]
  })), promotions: [{ slugs: ["sample-coder"], listed_slugs: ["sample-coder"], free: true, free_only_via_suffix: true, display_order: 0 }] });
  let app: ElectronApplication | undefined;
  try {
    app = await electron.launch({ chromiumSandbox: true,
      ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: ["--use-mock-keychain"] } : { args: [resolve("."), "--use-mock-keychain"] }),
      env: { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", EXP_CODE_DESKTOP_ONBOARDING: "off", HOME: root, TMPDIR: tmpdir(),
        ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
        EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl }
    });
    await installTestEncryption(app, root, encryptTestCredentials({ hostedKey: "xpl_test_model_picker", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
    await app.evaluate(({ dialog }, path) => { dialog.showOpenDialog = async () => ({ canceled: false, filePaths: [path] }); }, root);
    const page = await app.firstWindow();
    await page.getByRole("button", { name: "Refresh connection" }).click();
    await expect(page.getByTitle("Connected to Experiential", { exact: true })).toBeVisible();
    await expect.poll(() => gateway.requests.some((request) => request.path === "/api/models")).toBe(true);
    await page.getByRole("button", { name: "Add project" }).click();
    const trigger = page.getByRole("button", { name: /^Choose model/ });
    const search = page.getByRole("combobox", { name: "Search models" });
    const draft = page.getByRole("textbox", { name: "Message" });
    await expect(draft).toHaveAttribute("placeholder", "Ask Exp Desktop to work in this folder...");
    await draft.fill("Keep this draft while choosing a model");
    await trigger.click();
    await expect(search).toBeFocused();
    const list = page.getByRole("listbox", { name: "Available models" });
    const promo = list.getByRole("group", { name: "Promotional", exact: true });
    // The model in use is the first row, in its own group, highlighted, and not repeated below.
    const current = list.getByRole("group", { name: "Current", exact: true });
    await expect(list.getByRole("group").first()).toHaveAccessibleName("Current");
    await expect(list.getByRole("option").first()).toHaveAccessibleName("sample-coder:free");
    await expect(current.getByRole("option")).toHaveAttribute("aria-selected", "true");
    await expect(list.getByRole("option", { name: "sample-coder:free", exact: true })).toHaveCount(1);
    expect(await page.evaluate((id) => document.getElementById(id!)?.getAttribute("aria-label"), await search.getAttribute("aria-activedescendant"))).toBe("sample-coder:free");
    await expect(list.getByRole("group").nth(1)).toHaveAccessibleName("Promotional");
    await expect(promo.getByRole("option")).toHaveCount(1);
    const discounted = promo.getByRole("option", { name: "sample-plan" });
    await expect(discounted.locator(".model-rates")).toHaveText("25 / 150 credits per 1M tokens");
    await expect(discounted).toHaveAccessibleDescription(/1M context.*25 \/ 150 credits per 1M tokens/);
    await expect(list.locator("s, del")).toHaveCount(0);
    const regular = list.getByRole("group", { name: "Models", exact: true }).getByRole("option");
    await expect(regular).toHaveAccessibleName("sample-coder");
    await expect(regular.locator(".model-rates")).toHaveText("50 / 300 credits per 1M tokens");
    const filter = page.getByRole("button", { name: "Promotional", exact: true });
    await expect(page.getByRole("dialog").getByRole("button")).toHaveCount(1);
    await filter.click();
    await expect(filter).toHaveAttribute("aria-pressed", "true");
    await expect(list.getByRole("option")).toHaveCount(2);
    await search.fill("sample coder");
    await expect(list.getByRole("option")).toHaveAccessibleName("sample-coder:free");
    await filter.click();
    await expect(list.getByRole("option")).toHaveCount(2);
    await filter.click();
    await search.fill("unlisted");
    await expect(page.getByText("No matching promotional models")).toBeVisible();
    await filter.click();
    await expect(page.getByText("No matching models")).toBeVisible();
    await search.press("Enter");
    await expect(search).toBeFocused();
    await expect(draft).toHaveValue("Keep this draft while choosing a model");
    expect(gateway.completions()).toHaveLength(0);
    await search.press("Escape");
    await expect(trigger).toBeFocused();
    await trigger.press("Enter");
    await search.fill("sample coder");
    await expect(page.getByRole("option")).toHaveCount(2);
    await expect(current.getByRole("option")).toHaveAccessibleDescription(/128K context/);
    await search.press("ArrowDown");
    gateway.setModels([{ id: "sample-coder-published" }, ...initialModels]);
    await page.evaluate(() => window.desktop.state(true));
    await expect(list.getByRole("option", { name: "sample-coder-published" })).toBeVisible();
    await expect(search).toHaveValue("sample coder");
    await expect(search).toBeFocused();
    const highlighted = await search.getAttribute("aria-activedescendant");
    expect(await page.evaluate((id) => document.getElementById(id!)?.getAttribute("aria-label"), highlighted)).toBe("sample-coder");
    await search.fill("sample-coder:free");
    await search.press("Enter");
    await expect(trigger).toHaveAccessibleName("Choose model, sample-coder:free");
    gateway.script([{ text: "Selected the requested model." }]);
    await draft.fill("Hello");
    await page.getByRole("button", { name: "Send", exact: true }).click();
    await expect(page.getByText("Selected the requested model.", { exact: true })).toBeVisible({ timeout: 30000 });
    expect(gateway.completions().at(-1)).toMatchObject({ model: "sample-coder:free" });
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

import { defineConfig } from "@playwright/test";

// Every run is headless (EXP_CODE_DESKTOP_HEADLESS, src/main/desktop-headless.ts): no window shows or takes focus.
// Specs pass the variable in their launch env; this also covers specs that inherit the process env.
process.env.EXP_CODE_DESKTOP_HEADLESS = "1";

export default defineConfig({ testDir: "tests", timeout: 90_000, workers: 1, use: { trace: "retain-on-failure" }, reporter: "list" });

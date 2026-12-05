import { defineConfig } from "@playwright/test";

export default defineConfig({ testDir: "tests", timeout: 90_000, workers: 1, use: { trace: "retain-on-failure" }, reporter: "list" });

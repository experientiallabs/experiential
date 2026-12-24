import { describe, expect, it } from "vitest";
import { checkedServerSpec } from "../connector-spec.js";
import { liftSecretArgs, secretValue, startArgs } from "./connector-args.js";
import { withoutValues } from "./crew/ai-apps.js";

const server = (args: string[], env?: Record<string, string>) => ({ name: "tracker", transport: "stdio" as const, command: "tracker-mcp", args, ...(env ? { env } : {}) });

describe("secrets among a command server's arguments", () => {
  it("move into the masked environment and come back only when the server starts", () => {
    const { spec, lifted } = liftSecretArgs(server(["--token", "ghp_abcdefghijklmnopqrstuvwxyz0123456789", "--api-key=sk-live-1234567890abcdefghij", "--port", "8080"]));
    expect(lifted).toEqual(["TOKEN", "API_KEY"]);
    expect(spec.args).toEqual(["--token", "${TOKEN}", "--api-key=${API_KEY}", "--port", "8080"]);
    expect(spec.env).toEqual({ TOKEN: "ghp_abcdefghijklmnopqrstuvwxyz0123456789", API_KEY: "sk-live-1234567890abcdefghij" });
    // The checked spec accepts the app's own references and the server starts with the real values.
    expect(startArgs(checkedServerSpec(spec))).toEqual(["--token", "ghp_abcdefghijklmnopqrstuvwxyz0123456789", "--api-key=sk-live-1234567890abcdefghij", "--port", "8080"]);
  });

  it("leave ordinary arguments alone and still refuse a shell variable the app does not hold", () => {
    expect(liftSecretArgs(server(["-y", "@modelcontextprotocol/server-filesystem", "/code"])).lifted).toEqual([]);
    expect(() => checkedServerSpec(server(["--token", "${GITHUB_TOKEN}"]))).toThrow(/placeholder/);
  });

  it("an import keeps a port or a folder, blanks keys and credentials, and asks for an argument's key by name", () => {
    const { spec, missing } = withoutValues(server(["--token", "ghp_abcdefghijklmnopqrstuvwxyz0123456789", "--verbose"],
      { PORT: "8080", ROOT: "/code", API_KEY: "plain-looking", DATABASE_URL: "postgres://me:hunter2@localhost/app" }));
    expect(spec.env).toEqual({ PORT: "8080", ROOT: "/code", API_KEY: "", DATABASE_URL: "", TOKEN: "" });
    expect(spec.args).toEqual(["--token", "${TOKEN}", "--verbose"]);
    expect(missing).toEqual(expect.arrayContaining(["TOKEN", "API_KEY", "DATABASE_URL"]));
    expect(missing).not.toContain("PORT");
  });

  it("names what is a secret by its name, its shape or credentials in a URL", () => {
    expect(secretValue("PORT", "8080")).toBe(false);
    expect(secretValue("SLACK_BOT_TOKEN", "anything")).toBe(true);
    expect(secretValue("UPSTREAM", "https://user:pw@example.com")).toBe(true);
    expect(secretValue("NOTE", "ghp_abcdefghijklmnopqrstuvwxyz0123456789")).toBe(true);
  });
});

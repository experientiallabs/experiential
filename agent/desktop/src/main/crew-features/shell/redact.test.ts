import { expect, it } from "vitest";
import { runWithSecrets } from "./run-command.js";
import { redact } from "./vault.js";

const secret = { name: "API_TOKEN", value: "tok-3f9a1c7e5b" };
const encodings = [secret.value, Buffer.from(secret.value).toString("base64"), Buffer.from(secret.value).toString("base64url"),
  Buffer.from(secret.value).toString("hex"), Buffer.from(secret.value).toString("hex").toUpperCase(), encodeURIComponent("a b" + secret.value)];

it("hides a vault value in its common encodings, not just as written", () => {
  for (const form of encodings) {
    const shown = redact(`before ${form} after`, [secret]);
    expect(shown, form).not.toContain(secret.value);
    expect(shown, form).not.toContain(Buffer.from(secret.value).toString("hex"));
  }
  expect(redact(`x ${Buffer.from(secret.value).toString("base64")} y`, [secret])).toBe("x [API_TOKEN] y");
});

it("keeps vault values and other credential-shaped text out of a command's output", async () => {
  const github = `ghp_${"a".repeat(36)}`;
  const output = await runWithSecrets(`printf '%s\\n' "$API_TOKEN"; printf '%s' "$API_TOKEN" | base64; printf '%s\\n' "${github}"`, process.cwd(), [secret], new AbortController().signal);
  expect(output).toContain("[API_TOKEN]");
  expect(output).not.toContain(secret.value);
  expect(output).not.toContain(Buffer.from(secret.value).toString("base64"));
  expect(output).not.toContain(github);
  expect(output).toContain("[secret removed]");
});

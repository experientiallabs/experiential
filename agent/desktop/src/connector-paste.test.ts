import { expect, it } from "vitest";
import { parsePaste, pasteSummary, shellWords } from "./connector-paste.js";
import { checkedServerSpec, placeholderReason } from "./connector-spec.js";

const ok = (text: string) => {
  const result = parsePaste(text);
  if ("error" in result) throw new Error(result.error);
  return result.servers;
};

it("reads a bare URL, an SSE URL and a claude mcp add line with headers", () => {
  expect(ok("https://mcp.linear.app/mcp")[0]!.spec).toEqual({ name: "linear", transport: "http", url: "https://mcp.linear.app/mcp" });
  expect(ok("https://example.com/sse")[0]!.spec.transport).toBe("sse");
  const [server] = ok(`claude mcp add --transport http tracker https://t.example.com/mcp --header "Authorization: Bearer abc123"`);
  expect(server!.spec).toEqual({ name: "tracker", transport: "http", url: "https://t.example.com/mcp", headers: { Authorization: "Bearer abc123" } });
});

it("reads command lines: npx with env assignments, claude mcp add with -e and --, docker run", () => {
  expect(ok("npx -y imap-mcp")[0]!.spec).toEqual({ name: "imap-mcp", transport: "stdio", command: "npx", args: ["-y", "imap-mcp"] });
  expect(ok("IMAP_HOST=mail.example.com npx -y @scope/thing-mcp@2")[0]!.spec).toMatchObject({ name: "thing-mcp", env: { IMAP_HOST: "mail.example.com" } });
  expect(ok("claude mcp add cal -e CALDAV_USERNAME=me -- npx -y caldav-mcp")[0]!.spec)
    .toEqual({ name: "cal", transport: "stdio", command: "npx", args: ["-y", "caldav-mcp"], env: { CALDAV_USERNAME: "me" } });
  const docker = ok("docker run -i --rm -e GITHUB_TOKEN=abc ghcr.io/github/github-mcp-server")[0]!.spec;
  expect(docker).toMatchObject({ name: "github-mcp-server", command: "docker", args: ["run", "-i", "--rm", "-e", "GITHUB_TOKEN", "ghcr.io/github/github-mcp-server"], env: { GITHUB_TOKEN: "abc" } });
});

it("reads mcpServers, VS Code servers, a bare map, a single entry and add-json; duplicate names get -2", () => {
  const block = ok(JSON.stringify({ mcpServers: { mail: { command: "npx", args: ["-y", "imap-mcp"], env: { IMAP_PASSWORD: "<app password>" } }, docs: { url: "https://d.example.com/mcp", headers: { "X-Key": "k1" } } } }));
  expect(block.map(server => server.spec.name)).toEqual(["mail", "docs"]);
  expect(block[0]!.spec.env).toEqual({ IMAP_PASSWORD: "" });
  expect(block[0]!.missing).toEqual(["IMAP_PASSWORD"]);
  expect(ok(JSON.stringify({ servers: { s: { type: "sse", url: "https://s.example.com/sse" } } }))[0]!.spec.transport).toBe("sse");
  expect(ok(`"a": { "command": "uvx", "args": ["a-mcp"] }`)[0]!.spec.command).toBe("uvx");
  expect(ok(JSON.stringify({ command: "npx", args: ["-y", "caldav-mcp"] }))[0]!.spec.name).toBe("caldav-mcp");
  expect(ok(`claude mcp add-json weather '{"command":"node","args":["w.js"]}'`)[0]!.spec).toMatchObject({ name: "weather", command: "node" });
  expect(ok("npx -y imap-mcp\nnpx -y imap-mcp").map(server => server.spec.name)).toEqual(["imap-mcp", "imap-mcp-2"]);
  expect(pasteSummary(ok("npx -y imap-mcp"))).toBe("Ready to add imap-mcp (npx -y imap-mcp)");
  expect(pasteSummary(ok("npx -y a\nnpx -y b"))).toBe("Ready to add 2 servers: a, b");
});

it("explains what it cannot read", () => {
  const error = (text: string) => (parsePaste(text) as { error: string }).error;
  expect(error("hello there")).toMatch(/doesn't look like/);
  expect(error("{ not json")).toMatch(/isn't valid/);
  expect(error(JSON.stringify({ mcpServers: { x: { env: {} } } }))).toMatch(/no command or URL/);
  expect(error(JSON.stringify({ mcpServers: { x: { type: "http" } } }))).toMatch(/has no URL/);
  expect(error("claude mcp add x -e NOVALUE -- npx y")).toMatch(/NAME=value/);
  expect(error("claude mcp add x")).toMatch(/needs a server name/);
  expect(error("")).toMatch(/Paste/);
  expect(() => shellWords(`npx "open`)).toThrow("quote");
});

it("never saves a variable or a placeholder as a secret, and refuses the app's own variables", () => {
  for (const value of ["$TOKEN", "${API_KEY}", "${input:pw}", "<token>", "YOUR_API_KEY", "your-token-here"]) expect(placeholderReason(value), value).not.toBeNull();
  for (const value of ["sk-live-123", "true", "993", "imap.example.com"]) expect(placeholderReason(value), value).toBeNull();
  const base = { name: "x", transport: "stdio", command: "npx" };
  expect(() => checkedServerSpec({ ...base, env: { TOKEN: "$TOKEN" } })).toThrow("Paste the real value of TOKEN");
  expect(() => checkedServerSpec({ ...base, env: { EXP_CODE_HOME: "/tmp" } })).toThrow("reserved");
  expect(() => checkedServerSpec({ ...base, env: { AGENT_GATEWAY_KEY: "k" } })).toThrow("reserved");
  expect(checkedServerSpec({ ...base, env: { ELECTRON_RUN_AS_NODE: "1" } }).env).toEqual({ ELECTRON_RUN_AS_NODE: "1" });
  expect(() => checkedServerSpec({ name: "u", transport: "http", url: "https://a.example.com", headers: { "Content-Type": "x" } })).toThrow("sets Content-Type itself");
  expect(() => checkedServerSpec({ name: "u", transport: "http", url: "https://a.example.com", headers: { A: "1", a: "2" } })).toThrow("twice");
  expect(() => checkedServerSpec({ ...base, timeoutMs: 30_000 })).toThrow("time limit");
  expect(checkedServerSpec({ ...base, timeoutMs: 600_000, resultLimit: 0 })).toMatchObject({ timeoutMs: 600_000, resultLimit: 0 });
});

it("keeps pasted arguments exactly: empty ones, spaces, a multiline script and a placeholder to fill in", () => {
  const args = ["-e", "const a = 1;\nconsole.log(a)", "", "  padded  ", "<api key>"];
  const [server] = ok(JSON.stringify({ mcpServers: { script: { command: "node", args } } }));
  expect(server!.spec.args).toEqual(args);
  expect(server!.missing).toEqual(["<api key>"]);
  expect(ok("node -e 'const a = 1;\nconsole.log(a)' --name \"\"\nnpx -y other-mcp").map(entry => entry.spec.args))
    .toEqual([["-e", "const a = 1;\nconsole.log(a)", "--name", ""], ["-y", "other-mcp"]]);
  expect(ok("# don't run twice\nnpx -y \\\n  imap-mcp")[0]!.spec.args).toEqual(["-y", "imap-mcp"]);
});

it("removes a backslash-newline continuation inside double quotes, as the shell does", () => {
  expect(shellWords(`node -e "console.log(1); \\\nconsole.log(2)"`)).toEqual(["node", "-e", "console.log(1); console.log(2)"]);
  const [server] = ok(`node -e "console.log(1); \\\nconsole.log(2)"`);
  expect(server!.spec.args).toEqual(["-e", "console.log(1); console.log(2)"]);
});

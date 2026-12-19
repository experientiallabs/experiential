import { expect, test } from "vitest";
import { approvalKind } from "./approval-kind.js";

test("a local tool's kind follows its name", () => {
  expect(approvalKind({ provider: "local", tool: "bash" })).toBe("shell");
  expect(approvalKind({ provider: "local", tool: "write" })).toBe("file-write");
  expect(approvalKind({ provider: "local", tool: "edit" })).toBe("file-write");
  expect(approvalKind({ provider: "local", tool: "read" })).toBe("file-read");
  expect(approvalKind({ provider: "local", tool: "web_fetch" })).toBe("web");
  expect(approvalKind({ provider: "local", tool: "web_search" })).toBe("web");
  expect(approvalKind({ provider: "local", tool: "host_browser" })).toBe("browser");
  expect(approvalKind({ provider: "local", tool: "subagent" })).toBe("team");
  expect(approvalKind({ provider: "local", tool: "generate_image" })).toBe("unknown");
});

test("crew features: the computer, the browser, a secrets command, a teammate, anything else", () => {
  expect(approvalKind({ provider: "crew-computer", tool: "computer_run_steps" })).toBe("computer");
  expect(approvalKind({ provider: "crew-bot-browser", tool: "browser_fill_login" })).toBe("browser");
  expect(approvalKind({ provider: "crew-shell", tool: "secrets_run", sensitive: "outbound" })).toBe("shell");
  expect(approvalKind({ provider: "crew-departments", tool: "ask_teammate" })).toBe("team");
  expect(approvalKind({ provider: "crew-asking", tool: "ask_twice" })).toBe("unknown");
  expect(approvalKind({ provider: "crew-sending", tool: "send_out", sensitive: "outbound" })).toBe("send");
});

test("connectors: an outbound call is a send, the rest a connector call", () => {
  expect(approvalKind({ provider: "slack", tool: "slack_send_message" })).toBe("send");
  expect(approvalKind({ provider: "github", tool: "create_pull_request", sensitive: "outbound" })).toBe("send");
  expect(approvalKind({ provider: "linear", tool: "save_issue" })).toBe("connector");
  expect(approvalKind({ provider: "custom-0000000000000000", tool: "echo" })).toBe("connector");
});

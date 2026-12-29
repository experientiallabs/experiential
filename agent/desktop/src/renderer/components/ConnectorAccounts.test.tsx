// @vitest-environment happy-dom
import { afterEach, expect, it, vi } from "vitest";
import type { ConnectorStatus } from "../../shared.js";
import { click, mount } from "../ui/test-helpers.js";
import { ConnectorAccounts } from "./ConnectorAccounts.js";

afterEach(() => { document.body.innerHTML = ""; });

it("reconnects the signed-out account whose Reconnect was pressed, not the first account", async () => {
  const reconnectAccount = vi.fn(async () => {});
  const connect = vi.fn(async () => {});
  (window as unknown as { desktop: object }).desktop = { reconnectAccount, connect, copyText: async () => {}, disconnectAccount: async () => {} };
  const row = { id: "custom-0000000000000001", kind: "remote", name: "Tracker", description: "", configured: true,
    accounts: [{ connectionId: "first-id", label: "Personal", slot: "" }, { connectionId: "work-id", label: "Work", slot: "work", signedOut: true }] } as ConnectorStatus;
  const { container } = mount(<ConnectorAccounts row={row} signedIn canAdd={false} />);
  const work = [...container.querySelectorAll("li")].find(item => item.textContent?.includes("Work"))!;
  click([...work.querySelectorAll("button")].find(button => button.textContent === "Reconnect"));
  await vi.waitFor(() => expect(reconnectAccount).toHaveBeenCalledWith(row.id, "work-id"));
  expect(connect).not.toHaveBeenCalled();
});

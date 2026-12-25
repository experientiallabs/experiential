/** A cloud session's menu (Keep on, Turn off, Schedule, Usage, Rename, Delete) and the dialogs it opens. */
import { useState, type ReactNode } from "react";
import type { CloudAgent } from "../../../cloud-types.js";
import { ConfirmDialog, type MenuEntry } from "../../ui/index.js";
import { useT } from "../locales/use-locale.js";
import { RenameDialog, ScheduleDialog, UsageDialog } from "./dialogs.js";
import { openCloudFiles } from "./files.js";
import { cloudCall, CloudError, cloudSnapshot, forgetAgent, rememberAgent } from "./store.js";
import { priceLine } from "./parts.js";

type Open = "schedule" | "usage" | "rename" | "delete" | null;

export interface CloudMenuOptions {
  /** After the agent is gone (Crew removes its bot too). */
  deleted?(agentId: string): void | Promise<void>;
  renamed?(name: string): void;
  /** Rename is the roster's own in Crew: leave it out. */
  noRename?: boolean;
  /** Deletes some other way (Crew removes the bot, with its undo; the agent goes when the removal is final). */
  remove?(): Promise<void>;
  /** Shows a refusal (the chat's problem line). */
  failed(error: CloudError): void;
}

/** The menu's entries and the dialog element to render beside it. */
export function useCloudMenu(agent: CloudAgent | undefined, options: CloudMenuOptions): { entries: MenuEntry[]; dialogs: ReactNode; open(which: Exclude<Open, null>): void } {
  const t = useT();
  const [open, setOpen] = useState<Open>(null);
  if (!agent) return { entries: [], dialogs: null, open: () => {} };
  const change = (patch: Parameters<typeof window.desktop.cloud.update>[1]) =>
    void cloudCall(window.desktop.cloud.update(agent.agentId, patch)).then(rememberAgent, (error: CloudError) => options.failed(error));
  const entries: MenuEntry[] = [
    { id: "keep-on", label: t("cloud.menu.keepOn"), checked: agent.keepOn, hint: priceLine(cloudSnapshot().capabilities?.pricePerMinuteCredits) ?? t("cloud.menu.keepOnHint"), run: () => change({ keepOn: !agent.keepOn }) },
    { id: "schedule", label: t(agent.schedule ? "cloud.menu.editSchedule" : "cloud.menu.schedule"), run: () => setOpen("schedule") },
    { id: "usage", label: t("cloud.menu.usage"), run: () => setOpen("usage") },
    // Files wakes a sleeping machine: it loads only once opened.
    { id: "files", label: t("cloud.menu.files"), run: () => openCloudFiles(agent.agentId) },
    agent.desired === "stopped"
      ? { id: "turn-on", label: t("cloud.menu.turnOn"), run: () => change({ desired: "running" }) }
      : { id: "turn-off", label: t("cloud.menu.turnOff"), run: () => change({ desired: "stopped" }) },
    ...options.noRename ? [] : [{ id: "rename", label: t("cloud.menu.rename"), run: () => setOpen("rename") }],
    { kind: "separator", id: "sep" },
    { id: "delete", label: t("cloud.menu.delete"), danger: true, run: () => setOpen("delete") },
  ];
  const close = () => setOpen(null);
  const dialogs = open === "schedule" ? <ScheduleDialog agent={agent} close={close} />
    : open === "usage" ? <UsageDialog agent={agent} close={close} />
    : open === "rename" ? <RenameDialog agent={agent} close={close} renamed={options.renamed} />
    : open === "delete" ? <ConfirmDialog request={{ title: t("cloud.delete.title", { name: agent.name }), body: t("cloud.delete.body"), action: t("cloud.delete.action"), danger: true }}
      answer={(yes) => {
        close();
        if (!yes) return;
        if (options.remove) { void options.remove().catch((error: Error) => options.failed(new CloudError({ code: "failed", status: 0, message: error.message }))); return; }
        void cloudCall(window.desktop.cloud.remove(agent.agentId)).then(async () => { forgetAgent(agent.agentId); await options.deleted?.(agent.agentId); },
          (error: CloudError) => options.failed(error));
      }} />
    : null;
  return { entries, dialogs, open: setOpen };
}

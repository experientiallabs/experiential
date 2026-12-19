import { Fragment, useEffect, useRef, useState } from "react";
import type { CrewChannel, SkillRef } from "../../../shared.js";
import { Skills } from "../CrewProfile.js";
import { useCrewShell } from "../shell.js";
import { profilePages } from "../slots/profile-tabs.js";
import { useCrewView } from "../view.js";
import { useT } from "../locales/use-locale.js";
import { hostMessage } from "./controls.js";
import { mergeSections, SectionedSettings, type SettingsSpec } from "./Sectioned.js";

/** The channel's standing instructions, edited in place; saved on blur or Cmd/Ctrl+Return. */
function InstructionsSection({ channel }: { channel: CrewChannel }) {
  const t = useT();
  const view = useCrewView();
  const [draft, setDraft] = useState(channel.instructions);
  const [problem, setProblem] = useState("");
  const editing = useRef(false);
  useEffect(() => { if (!editing.current) setDraft(channel.instructions); }, [channel.instructions]);
  async function save() {
    editing.current = false;
    if (draft.trim() === channel.instructions) return;
    try {
      await window.desktop.crew.saveChannel(channel.id, { name: channel.name, leadId: channel.leadId, memberIds: channel.memberIds, instructions: draft, folder: channel.folder, responder: channel.responder });
      setProblem("");
      await view.refresh();
    } catch (error) { setProblem(hostMessage(error)); }
  }
  return <div className="crew-settings-row" data-stack="">
    <textarea rows={6} value={draft} aria-label={t("teams.room.instructionsLabel")} placeholder={t("teams.room.instructionsPlaceholder")}
      onChange={(event) => { editing.current = true; setDraft(event.target.value); }} onBlur={() => void save()}
      onKeyDown={(event) => {
        if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) { event.preventDefault(); void save(); }
        if (event.key === "Escape" && draft !== channel.instructions) { event.preventDefault(); event.stopPropagation(); editing.current = false; setDraft(channel.instructions); }
      }} />
    <p className="crew-settings-note">{t("teams.room.instructionsHint")}</p>
    {problem && <p role="alert" className="crew-settings-error">{problem}</p>}
  </div>;
}

function ManageSection({ channel, close }: { channel: CrewChannel; close(): void }) {
  const t = useT();
  const shell = useCrewShell();
  return <div className="crew-settings-actions">
    <button type="button" className="crew-settings-action" onClick={() => shell.edit({ kind: "channel", id: channel.id })}>{t("shellui.channel.editMembers")}</button>
    <button type="button" className="crew-settings-action" data-danger="" onClick={() => { close(); shell.removeChannel(channel); }}>{t("crew.profile.removeNamed", { name: channel.name })}</button>
  </div>;
}

/**
 * A channel's settings in the right-hand panel, like a bot's: who answers and for how long, the
 * instructions and folder, skills and every feature page that configures the channel (Memory, Usage, Sharing, ...).
 */
export function ChannelSettingsPanel({ channel, section, close, canRun, launch }: {
  channel: CrewChannel; section?: string; close(): void; canRun: boolean; launch(skill: SkillRef): void;
}) {
  const t = useT();
  const view = useCrewView();
  const chat = { kind: "channel" as const, id: channel.id };
  const folder = channel.folder.kind === "project" ? channel.folder.path.replace(/^\/Users\/[^/]+/, "~") : t("crew.privateFolder");
  const sections = mergeSections([
    { id: "instructions", label: t("crew.profile.instructions"), rows: [t("teams.room.instructionsLabel")], keywords: ["prompt", "rules", "goal"], order: 5,
      summary: channel.instructions.trim() ? t("shellui.settings.summary.set") : t("shellui.settings.summary.none"), render: () => <InstructionsSection channel={channel} /> },
    { id: "skills", label: t("crew.profile.skills"), rows: [], keywords: ["abilities"], order: 18,
      render: () => <Skills conversationId={channel.conversationId} canRun={canRun} launch={launch} /> },
    { id: "folder", label: t("crew.profile.folder"), rows: [], keywords: ["project", "directory", "files"], order: 30, summary: channel.folder.kind === "project" ? folder.split("/").pop() : t("shellui.settings.summary.private"),
      render: () => <p className="crew-settings-path" title={channel.folder.kind === "project" ? channel.folder.path : undefined}>{folder}</p> },
    ...profilePages("channel", "settings").map((entry): SettingsSpec => ({ id: entry.id, label: entry.label, rows: [], keywords: entry.keywords?.() ?? [], order: entry.order ?? 100,
      summary: entry.summary?.({ chat, channel, view }), render: () => <Fragment key={entry.id}>{entry.render({ chat, channel, view })}</Fragment> })),
    { id: "manage", label: t("shellui.settings.section.manage"), rows: [t("shellui.channel.editMembers")], keywords: ["name", "rename", "members", "delete", "remove"], order: 999,
      render: () => <ManageSection channel={channel} close={close} /> },
  ]);
  // Three pages: the room (who answers, how long, the instructions and folder), what it can use, and its usage and sharing.
  const pages = [
    { id: "page-room", label: t("teams.room.tab"), sections: ["rooms", "instructions", "folder", "manage"] },
    { id: "page-abilities", label: t("shellui.settings.page.abilities"), sections: ["skills", "team-memory", "meetings-plan"] },
    { id: "page-usage", label: t("shellui.settings.page.usageSharing"), sections: ["shell-alerts", "share"] },
  ];
  return <SectionedSettings key={channel.id} title={t("shellui.settings.title", { name: channel.name })} sections={sections} pages={pages} section={section} close={close} />;
}

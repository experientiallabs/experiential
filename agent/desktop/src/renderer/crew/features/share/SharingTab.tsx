import { useCallback, useEffect, useState } from "react";
import type { ShareApi } from "../../../../main/crew-features/share.js";
import type { CrewBot, CrewChannel, SkillDraft } from "../../../../shared.js";
import type { CrewView } from "../../slots/types.js";
import { crewFeature, useCrewFeatureEvent } from "../../view.js";
import { messageOf } from "./ShareDialog.js";
import { openShare } from "./store.js";

const api = crewFeature<ShareApi>("share");

/** Skills an import brought that wait for the user to read and turn on. */
function WaitingSkills({ bot, view }: { bot: CrewBot; view: CrewView }) {
  const [skills, setSkills] = useState<SkillDraft[]>([]);
  const [busy, setBusy] = useState(false);
  const report = view.report;
  const load = useCallback(() => void api.pendingSkills(bot.id).then(setSkills, (error) => report(messageOf(error))), [bot.id, report]);
  useEffect(load, [load]);
  useCrewFeatureEvent("share", "skills-changed", (payload) => { if ((payload as { botId?: string })?.botId === bot.id) load(); });
  async function act(action: () => Promise<unknown>) {
    setBusy(true);
    try { await action(); } catch (error) { view.report(messageOf(error)); } finally { setBusy(false); load(); }
  }
  if (!skills.length) return null;
  return <section aria-label="Skills to turn on">
    <div className="flex items-center"><h3>Skills to turn on</h3>
      {skills.length > 1 && <button className="skill-manage ml-auto" disabled={busy} onClick={() => void act(() => api.enableSkills(bot.id, null))}>Turn all on</button>}</div>
    <div className="share-list">
      {skills.map((skill) => <details key={skill.name} className="py-2">
        <summary className="flex cursor-pointer items-center gap-2 text-[13px]"><span className="min-w-0 flex-1 truncate font-medium">{skill.name}</span></summary>
        <p className="mt-1 text-xs leading-5 text-muted">{skill.description}</p>
        <pre className="share-preview mt-2">{skill.instructions}</pre>
        <div className="mt-2 flex gap-2">
          <button className="button primary" disabled={busy} onClick={() => void act(() => api.enableSkills(bot.id, [skill.name]))}>Turn on</button>
          <button className="button" disabled={busy} onClick={() => void act(() => api.discardSkills(bot.id, [skill.name]))}>Discard</button>
        </div>
      </details>)}
    </div>
  </section>;
}

/** A bot's own skills, each one click from the app's library, where every bot and chat can use it. */
function OwnSkills({ bot, view }: { bot: CrewBot; view: CrewView }) {
  const [names, setNames] = useState<string[]>([]);
  const [shared, setShared] = useState<Set<string>>(new Set());
  const report = view.report;
  const load = useCallback(() => void window.desktop.skills(bot.conversationId).then((list) => {
    setNames(list.filter((skill) => skill.scope === "chat").map((skill) => skill.name));
    setShared(new Set(list.filter((skill) => skill.scope === "app").map((skill) => skill.name)));
  }, (error) => report(messageOf(error))), [bot.conversationId, report]);
  useEffect(load, [load]);
  useCrewFeatureEvent("share", "skills-changed", (payload) => { if ((payload as { botId?: string })?.botId === bot.id) load(); });
  async function addToLibrary(name: string) {
    try {
      const draft = await window.desktop.readSkill(bot.conversationId, { scope: "chat", name });
      await window.desktop.saveSkill(null, "app", draft, true);
      load();
    } catch (error) { report(messageOf(error)); }
  }
  if (!names.length) return null;
  return <section aria-label="Skills to share" className="flex flex-col gap-1">
    <h3>Its skills</h3>
    <div className="share-list">
      {names.map((name) => <div key={name} className="share-row items-center">
        <span className="share-row-copy"><strong>{name}</strong></span>
        {shared.has(name) ? <span className="share-row-aside">In the app library</span>
          : <button className="button" onClick={() => void addToLibrary(name)} aria-label={`Add ${name} to the app library`}>Add to library</button>}
      </div>)}
    </div>
  </section>;
}

/** The Sharing tab of a bot's or channel's profile: export, save as template, and skills waiting from an import. */
export function SharingTab({ bot, channel, view }: { bot?: CrewBot; channel?: CrewChannel; view: CrewView }) {
  const target = bot ? { kind: "bot" as const, id: bot.id } : { kind: "channel" as const, id: channel!.id };
  const name = bot?.name ?? channel?.name ?? "";
  const [saved, setSaved] = useState("");
  return <>
    <section aria-label="Share" className="flex flex-col gap-2">
      <h3>Share</h3>
      <p className="text-xs leading-5 text-muted">{bot ? `${name}'s profile, model and skills as one Crew file.` : `${name}, its bots and their skills as one Crew file.`}</p>
      <div className="flex flex-wrap gap-2">
        <button className="button" onClick={() => openShare({ kind: "export", target })}>Export…</button>
        <button className="button" onClick={() => void api.saveTemplate(target).then((card) => setSaved(`Saved “${card.name}” to templates.`), (error) => view.report(messageOf(error)))}>Save as template</button>
      </div>
      {saved && <p role="status" className="text-xs text-muted">{saved}</p>}
    </section>
    <section aria-label="Conversation" className="flex flex-col gap-2">
      <h3>Conversation</h3>
      <div><button className="button" onClick={() => void api.exportConversation(bot ? { kind: "bot", id: bot.id } : { kind: "channel", id: channel!.id }).catch((error) => view.report(messageOf(error)))}>Export as Markdown…</button></div>
    </section>
    {bot && <WaitingSkills bot={bot} view={view} />}
    {bot && <OwnSkills bot={bot} view={view} />}
  </>;
}

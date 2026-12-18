import { useEffect, useState } from "react";
import type { ImportPlan, InstallOutcome, ShareApi } from "../../../../main/crew-features/share.js";
import { useModelName } from "../../../components/ModelPicker.js";
import { BotAvatar } from "../../Avatar.js";
import type { CrewView } from "../../slots/types.js";
import { crewFeature } from "../../view.js";
import { messageOf, Problem, ShareDialog } from "./ShareDialog.js";
import { openConnectorSettings, openShare } from "./store.js";

const api = crewFeature<ShareApi>("share");
const plural = (count: number, word: string) => `${count} ${word}${count === 1 ? "" : "s"}`;
const responderText = { lead: "The lead answers", everyone: "Every member answers in turn", mentioned: "Only the @mentioned bots answer", auto: "The best-fit member answers" } as const;

/** What an import or template adds, before anything changes; then what it added. */
export function ReviewDialog({ token, from, view, close }: { token: string; from: "gallery" | "import" | "chat"; view: CrewView; close: () => void }) {
  const modelName = useModelName();
  const [plan, setPlan] = useState<ImportPlan | null>(null);
  const [problem, setProblem] = useState("");
  const [enableSkills, setEnableSkills] = useState(false);
  const [busy, setBusy] = useState(false);
  const [done, setDone] = useState<InstallOutcome | null>(null);
  useEffect(() => {
    let current = true;
    void api.review(token).then((value) => { if (current) setPlan(value); }, (error) => { if (current) setProblem(messageOf(error)); });
    return () => { current = false; };
  }, [token]);
  const back = from === "chat" ? undefined : () => openShare({ kind: from });

  async function install() {
    setBusy(true); setProblem("");
    try { setDone(await api.install(token, { enableSkills })); await view.refresh(); }
    catch (error) { setProblem(messageOf(error)); }
    finally { setBusy(false); }
  }

  if (done) {
    const { result, open } = done;
    const what = [result.bots.length ? plural(result.bots.length, "bot") : "", result.channels.length ? plural(result.channels.length, "channel") : ""].filter(Boolean).join(" and ");
    const openName = open?.kind === "channel" ? result.channels[0] : result.bots[0];
    return <ShareDialog title="Added to your crew" close={close} footer={<>
      <button type="button" className="button" onClick={close}>Done</button>
      {open && <button type="button" className="button primary" autoFocus onClick={() => { view.select(open); close(); }}>Open {openName}</button>}
    </>}>
      <div className="share-done" role="status">
        <strong>Added {what || "nothing new"}.</strong>
        {result.pendingSkills > 0 && <span className="text-xs leading-5 text-muted">{plural(result.pendingSkills, "skill")} stay off until you turn them on in each bot's Sharing tab.</span>}
        {result.enabledSkills > 0 && <span className="text-xs leading-5 text-muted">{plural(result.enabledSkills, "skill")} turned on.</span>}
      </div>
    </ShareDialog>;
  }

  const skills = plan?.bots.reduce((total, bot) => total + bot.skills.length, 0) ?? 0;
  const missing = plan ? [...new Map(plan.bots.flatMap((bot) => bot.connectors).filter((connector) => !connector.connected).map((connector) => [connector.id, connector.name])).values()] : [];
  return <ShareDialog title={plan ? `Review ${plan.name}` : "Review"} back={back} close={close} footer={<>
    <button type="button" className="button" onClick={close}>Cancel</button>
    <button type="button" className="button primary" disabled={!plan || busy} onClick={() => void install()}>{busy ? "Adding…" : plan?.kind === "bot" ? "Add bot" : "Add to crew"}</button>
  </>}>
    {plan?.description && <p className="share-lede">{plan.description}</p>}
    {plan && <section aria-label="Bots" className="flex flex-col gap-1">
      <h3>{plural(plan.bots.length, "bot")}</h3>
      <div className="share-list">
        {plan.bots.map((bot) => <div className="share-row" key={bot.source}>
          <BotAvatar bot={bot} size={30} />
          <span className="share-row-copy">
            <strong>{bot.name}</strong>
            <span>{[bot.role, modelName(bot.model)].filter(Boolean).join(" · ")}</span>
            {bot.action === "rename" && <span>Named {bot.name} because you already have a {bot.source}</span>}
            {bot.modelNote && <span className="share-attention">{bot.modelNote}; uses {modelName(bot.model)}</span>}
            {bot.skills.length > 0 && <span>Skills: {bot.skills.map((skill) => skill.name).join(", ")}</span>}
            {bot.connectors.length > 0 && <span>Uses {bot.connectors.map((connector) => connector.connected ? connector.name : `${connector.name} (not connected)`).join(", ")}</span>}
          </span>
        </div>)}
      </div>
    </section>}
    {plan && plan.channels.length > 0 && <section aria-label="Channels" className="flex flex-col gap-1">
      <h3>{plural(plan.channels.length, "channel")}</h3>
      <div className="share-list">
        {plan.channels.map((channel) => <div className="share-row" key={channel.source}>
          <span className="share-row-copy">
            <strong>#{channel.name}</strong>
            <span>{channel.lead} leads {channel.members.join(", ")} · {responderText[channel.responder]}</span>
            {channel.instructions && <span>{channel.instructions}</span>}
          </span>
        </div>)}
      </div>
    </section>}
    {plan && skills > 0 && <label className="share-check">
      <input type="checkbox" checked={enableSkills} onChange={(event) => setEnableSkills(event.target.checked)} />
      <span>Turn on its {plural(skills, "skill")} now<span>Skills are instructions the bots follow. Off by default; read them in each bot's Sharing tab.</span></span>
    </label>}
    {plan && <p className="text-xs leading-5 text-muted">
      New bots get no app access; choose it on each profile.
      {missing.length > 0 && <> Connect {missing.join(", ")} in <button type="button" className="underline" onClick={() => openConnectorSettings()}>Settings</button>.</>}
      {plan.removedSecrets > 0 && ` ${plural(plan.removedSecrets, "credential-like value")} removed from the file.`}
    </p>}
    {!plan && !problem && <p className="text-xs text-muted">Reading…</p>}
    <Problem text={problem} />
  </ShareDialog>;
}

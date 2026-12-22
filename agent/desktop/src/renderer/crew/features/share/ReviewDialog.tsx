import { useEffect, useState } from "react";
import type { ImportPlan, InstallOutcome, ShareApi } from "../../../../main/crew-features/share.js";
import { useModelName } from "../../../components/ModelPicker.js";
import { BotAvatar } from "../../Avatar.js";
import type { CrewView } from "../../slots/types.js";
import { crewFeature } from "../../view.js";
import { Checkbox } from "../../../ui/index.js";
import { messageOf, Problem, ShareDialog } from "./ShareDialog.js";
import { openConnectorSettings, openShare } from "./store.js";
import { useT } from "../../locales/use-locale.js";

const api = crewFeature<ShareApi>("share");

/** What an import or template adds, before anything changes; then what it added. */
export function ReviewDialog({ token, from, view, close }: { token: string; from: "gallery" | "import" | "chat"; view: CrewView; close: () => void }) {
  const t = useT();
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
    const bots = result.bots.length ? t("sharing.count.bot", { count: result.bots.length }) : "";
    const channels = result.channels.length ? t("sharing.count.channel", { count: result.channels.length }) : "";
    const what = bots && channels ? t("sharing.and", { first: bots, second: channels }) : bots || channels;
    const openName = open?.kind === "channel" ? result.channels[0] : result.bots[0];
    return <ShareDialog title={t("sharing.review.addedTitle")} close={close} footer={<>
      <button type="button" className="button" onClick={close}>{t("sharing.done")}</button>
      {open && <button type="button" className="button primary" autoFocus onClick={() => { view.select(open); close(); }}>{t("sharing.review.open", { name: openName ?? "" })}</button>}
    </>}>
      <div className="share-done" role="status">
        <strong>{what ? t("sharing.review.added", { what }) : t("sharing.review.addedNothing")}</strong>
        {result.pendingSkills > 0 && <span className="text-xs leading-5 text-muted">{t("sharing.review.pending", { count: result.pendingSkills })}</span>}
        {result.enabledSkills > 0 && <span className="text-xs leading-5 text-muted">{t("sharing.review.enabled", { count: result.enabledSkills })}</span>}
      </div>
    </ShareDialog>;
  }

  const skills = plan?.bots.reduce((total, bot) => total + bot.skills.length, 0) ?? 0;
  const missing = plan ? [...new Map(plan.bots.flatMap((bot) => bot.connectors).filter((connector) => !connector.connected).map((connector) => [connector.id, connector.name])).values()] : [];
  // The Settings link sits inside the sentence wherever the language puts it.
  const [connectBefore, connectAfter = ""] = t("sharing.review.connectIn", { names: missing.join(", ") }).split("{settings}");
  return <ShareDialog title={plan ? t("sharing.review.titleNamed", { name: plan.name }) : t("sharing.review.title")} back={back} close={close} footer={<>
    <button type="button" className="button" onClick={close}>{t("common.cancel")}</button>
    <button type="button" className="button primary" disabled={!plan || busy} onClick={() => void install()}>{busy ? t("sharing.adding") : plan?.kind === "bot" ? t("sharing.review.addBot") : t("sharing.review.addCrew")}</button>
  </>}>
    {plan?.description && <p className="share-lede">{plan.description}</p>}
    {plan && <section aria-label={t("sharing.bots")} className="flex flex-col gap-1">
      <h3>{t("sharing.count.bot", { count: plan.bots.length })}</h3>
      <div className="share-list">
        {plan.bots.map((bot) => <div className="share-row" key={bot.source}>
          <BotAvatar bot={bot} size={32} />
          <span className="share-row-copy">
            <strong>{bot.name}</strong>
            <span>{[bot.role, modelName(bot.model)].filter(Boolean).join(" · ")}</span>
            {bot.action === "rename" && <span>{t("sharing.review.renamed", { name: bot.name, source: bot.source })}</span>}
            {bot.modelNote && <span className="share-attention">{t("sharing.review.modelNote", { note: bot.modelNote, model: modelName(bot.model) })}</span>}
            {bot.skills.length > 0 && <span>{t("sharing.review.skillList", { names: bot.skills.map((skill) => skill.files.length ? t("sharing.review.skillWithFiles", { name: skill.name, files: skill.files.join(", ") }) : skill.name).join(", ") })}</span>}
            {bot.connectors.length > 0 && <span>{t("sharing.review.uses", { names: bot.connectors.map((connector) => connector.connected ? connector.name : t("sharing.review.notConnected", { name: connector.name })).join(", ") })}</span>}
          </span>
        </div>)}
      </div>
    </section>}
    {plan && plan.channels.length > 0 && <section aria-label={t("sharing.channels")} className="flex flex-col gap-1">
      <h3>{t("sharing.count.channel", { count: plan.channels.length })}</h3>
      <div className="share-list">
        {plan.channels.map((channel) => <div className="share-row" key={channel.source}>
          <span className="share-row-copy">
            <strong>#{channel.name}</strong>
            <span>{t("sharing.leads", { lead: channel.lead, members: channel.members.join(", ") })} · {t(`sharing.review.responder.${channel.responder}`)}</span>
            {channel.instructions && <span>{channel.instructions}</span>}
          </span>
        </div>)}
      </div>
    </section>}
    {plan && skills > 0 && <Checkbox checked={enableSkills} onChange={(event) => setEnableSkills(event.target.checked)}
      label={t("sharing.review.enableSkills", { count: skills })} description={t("sharing.review.enableLine")} />}
    {plan && <p className="text-xs leading-5 text-muted">
      {t("sharing.review.noAccess")}
      {missing.length > 0 && <> {connectBefore}<button type="button" className="ui-link" onClick={() => openConnectorSettings()}>{t("sharing.review.settings")}</button>{connectAfter}</>}
      {plan.removedSecrets > 0 && ` ${t("sharing.review.removed", { count: plan.removedSecrets })}`}
    </p>}
    {!plan && !problem && <p className="text-xs text-muted">{t("sharing.reading")}</p>}
    <Problem text={problem} />
  </ShareDialog>;
}

import { useState } from "react";
import type { ToolView } from "../../../events.js";
import { problemText, proposalWords, skillsApi, useSkillsData } from "./api.js";
import { useSkillDialogs } from "./useSkillDialogs.js";
import { useT } from "../../locales/use-locale.js";
import { Card, CardActions } from "../../../ui/index.js";
import { skillWords } from "../../../../skill-title.js";

const STATUS = {
  waiting: "knowledge.skills.proposal.status.waiting", enabled: "knowledge.skills.proposal.status.enabled",
  discarded: "knowledge.skills.proposal.status.discarded", undone: "knowledge.skills.proposal.status.undone",
} as const;

/** A bot's `skill_propose` or `skill_manage` call in the transcript: what it asks for, Review while it waits, Undo once applied. */
export function ProposalCard({ tool }: { tool: ToolView }) {
  const batch = /\(batch ([0-9a-f-]{36})\)/.exec(tool.output)?.[1];
  return batch ? <BatchCard tool={tool} batch={batch} /> : <OneProposalCard tool={tool} />;
}

function OneProposalCard({ tool }: { tool: ToolView }) {
  const t = useT();
  const id = /proposal ([0-9a-f-]{36})/.exec(tool.output)?.[1];
  const { data } = useSkillsData(() => id ? skillsApi.proposal(id) : Promise.resolve(null), [id]);
  const [notice, setNotice] = useState<string | null>(null);
  const dialogs = useSkillDialogs(setNotice);
  const skillId = data?.name ?? (typeof tool.args.name === "string" ? tool.args.name : typeof tool.args.skill_name === "string" ? tool.args.skill_name : null);
  // One name per skill (N7): the proposal reads the skill's words, never its command id.
  const name = skillId ? skillWords(skillId) : t("knowledge.skills.proposal.fallbackName");
  const description = data?.description ?? (typeof tool.args.description === "string" ? tool.args.description : "");
  const words = data ? proposalWords(data) : { kind: t(tool.name === "skill_manage" ? "knowledge.skills.words.change" : "knowledge.skills.words.new") };
  return <Card className="skills-card" aria-label={t("knowledge.skills.proposal.label", { name })}>
    <div className="skills-card-head">
      <span className="skills-card-kind">{data?.personRules ? t("skills2.proposal.rules") : words.kind}</span>
      <strong>{data?.action === "rename" ? t("knowledge.skills.proposal.renameTo", { name, newName: data.newName ? skillWords(data.newName) : "" }) : name}</strong>
      {data && <span className="skills-card-sha" title={t("skills2.review.versionHint")}>{data.sha}</span>}
      <span className="ms-auto text-xs text-muted">{!tool.done ? t("knowledge.skills.proposal.proposing") : tool.error ? t("knowledge.skills.proposal.notSaved") : data ? t(STATUS[data.status]) : ""}</span>
    </div>
    {description && data?.action !== "delete" && <p className="skills-card-description">{description}</p>}
    {tool.done && tool.error && <p className="text-xs text-danger">{tool.output}</p>}
    {data?.status === "waiting" && <CardActions>
      <button type="button" className="button ghost sm" onClick={() => void dialogs.proposal(data.id)}>{t("knowledge.skills.review")}</button>
    </CardActions>}
    {data?.status === "enabled" && data.restore && <CardActions>
      <button type="button" className="button ghost sm" onClick={() => void skillsApi.undoProposal(data.id).then((result) => setNotice(result.notice), (error) => setNotice(problemText(error)))}>{t("knowledge.undo")}</button>
    </CardActions>}
    {notice && <p className="text-xs text-muted" role="status">{notice}</p>}
    {dialogs.dialog}
  </Card>;
}

/** Several skills a bot proposed in one `skill_manage` batch: one card, reviewed and enabled together, undone together. */
function BatchCard({ tool, batch }: { tool: ToolView; batch: string }) {
  const t = useT();
  const { data } = useSkillsData(() => skillsApi.batch(batch), [batch]);
  const [notice, setNotice] = useState<string | null>(null);
  const dialogs = useSkillDialogs(setNotice);
  const items = data ?? [];
  const waiting = items.filter((item) => item.status === "waiting").length;
  const undoable = items.some((item) => item.status === "enabled" && item.restore);
  return <Card className="skills-card" aria-label={t("skills2.batch.label", { count: items.length })}>
    <div className="skills-card-head">
      <span className="skills-card-kind">{t("knowledge.skills.words.new")}</span>
      <strong>{t("skills2.batch.title", { count: items.length })}</strong>
      <span className="ms-auto text-xs text-muted">{!tool.done ? t("knowledge.skills.proposal.proposing") : waiting ? t(STATUS.waiting) : ""}</span>
    </div>
    <ul className="skills-batch-list">
      {items.map((item) => <li key={item.id}><span className="min-w-0 flex-1 truncate">{skillWords(item.name)}</span><span className="text-xs text-muted">{t(STATUS[item.status])}</span></li>)}
    </ul>
    {(waiting > 0 || undoable) && <CardActions>
      {waiting > 0 && <button type="button" className="button ghost sm" onClick={() => void dialogs.batch(batch)}>{t("skills2.batch.review")}</button>}
      {undoable && <button type="button" className="button ghost sm" onClick={() => void skillsApi.undoBatch(batch).then((result) => setNotice(result.notice), (error) => setNotice(problemText(error)))}>{t("skills2.batch.undo")}</button>}
    </CardActions>}
    {notice && <p className="text-xs text-muted" role="status">{notice}</p>}
    {dialogs.dialog}
  </Card>;
}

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
      <span className="skills-card-kind">{words.kind}</span>
      <strong>{data?.action === "rename" ? t("knowledge.skills.proposal.renameTo", { name, newName: data.newName ? skillWords(data.newName) : "" }) : name}</strong>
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

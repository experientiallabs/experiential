import { useState } from "react";
import type { ToolView } from "../../../events.js";
import { problemText, proposalWords, skillsApi, useSkillsData } from "./api.js";
import { useSkillDialogs } from "./useSkillDialogs.js";

const STATUS = { waiting: "Waiting for your review", enabled: "Applied", discarded: "Discarded", undone: "Undone" } as const;

/** A bot's `skill_propose` or `skill_manage` call in the transcript: what it asks for, Review while it waits, Undo once applied. */
export function ProposalCard({ tool }: { tool: ToolView }) {
  const id = /proposal ([0-9a-f-]{36})/.exec(tool.output)?.[1];
  const { data } = useSkillsData(() => id ? skillsApi.proposal(id) : Promise.resolve(null), [id]);
  const [notice, setNotice] = useState<string | null>(null);
  const dialogs = useSkillDialogs(setNotice);
  const name = data?.name ?? (typeof tool.args.name === "string" ? tool.args.name : typeof tool.args.skill_name === "string" ? tool.args.skill_name : "skill");
  const description = data?.description ?? (typeof tool.args.description === "string" ? tool.args.description : "");
  const words = data ? proposalWords(data) : { kind: tool.name === "skill_manage" ? "Skill change" : "New skill" };
  return <section className="skills-card" aria-label={`Skill proposal ${name}`}>
    <div className="skills-card-head">
      <span className="skills-card-kind">{words.kind}</span>
      <strong>{data?.action === "rename" ? `${name} to ${data.newName}` : name}</strong>
      <span className="ml-auto text-xs text-muted">{!tool.done ? "Proposing..." : tool.error ? "Not saved" : data ? STATUS[data.status] : ""}</span>
    </div>
    {description && data?.action !== "delete" && <p className="skills-card-description">{description}</p>}
    {tool.done && tool.error && <p className="text-xs text-danger">{tool.output}</p>}
    {data?.status === "waiting" && <div className="skills-card-actions">
      <button type="button" className="button" onClick={() => void dialogs.proposal(data.id)}>Review</button>
    </div>}
    {data?.status === "enabled" && data.restore && <div className="skills-card-actions">
      <button type="button" className="button" onClick={() => void skillsApi.undoProposal(data.id).then((result) => setNotice(result.notice), (error) => setNotice(problemText(error)))}>Undo</button>
    </div>}
    {notice && <p className="mt-2 text-xs text-muted" role="status">{notice}</p>}
    {dialogs.dialog}
  </section>;
}

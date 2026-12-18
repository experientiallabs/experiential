import { useState } from "react";
import type { ToolView } from "../../../events.js";
import { skillsApi, useSkillsData } from "./api.js";
import { useSkillDialogs } from "./useSkillDialogs.js";

const STATUS = { waiting: "Off until you review it", enabled: "Enabled", discarded: "Discarded" } as const;

/** A bot's `skill_propose` call in the transcript: what it proposed and a Review button while it waits. */
export function ProposalCard({ tool }: { tool: ToolView }) {
  const id = /proposal ([0-9a-f-]{36})/.exec(tool.output)?.[1];
  const { data } = useSkillsData(() => id ? skillsApi.proposal(id) : Promise.resolve(null), [id]);
  const [notice, setNotice] = useState<string | null>(null);
  const dialogs = useSkillDialogs(setNotice);
  const name = typeof tool.args.name === "string" ? tool.args.name : "skill";
  const description = typeof tool.args.description === "string" ? tool.args.description : "";
  return <section className="skills-card" aria-label={`Skill proposal ${data?.name ?? name}`}>
    <div className="skills-card-head">
      <span className="skills-card-kind">{data?.replaces ? "Skill change" : "New skill"}</span>
      <strong>{data?.name ?? name}</strong>
      <span className="ml-auto text-xs text-muted">{!tool.done ? "Proposing..." : tool.error ? "Not saved" : data ? STATUS[data.status] : ""}</span>
    </div>
    {description && <p className="skills-card-description">{description}</p>}
    {tool.done && tool.error && <p className="text-xs text-danger">{tool.output}</p>}
    {data?.status === "waiting" && <div className="skills-card-actions">
      <button type="button" className="button" onClick={() => void dialogs.proposal(data.id)}>Review</button>
    </div>}
    {notice && <p className="mt-2 text-xs text-muted" role="status">{notice}</p>}
    {dialogs.dialog}
  </section>;
}

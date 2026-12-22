import { useState } from "react";
import { Copy } from "lucide-react";
import type { SkillProposal } from "../../../../main/crew-features/skills.js";
import { problemText, proposalWords, skillsApi, usageLine, type SkillItem } from "./api.js";
import { builtinCommands, type CommandContext } from "../../composer/commands.js";
import { Dialog } from "../../../ui/index.js";
import { useT } from "../../locales/use-locale.js";
import { t as translate } from "../../locales/use-locale.js";
import { skillWords } from "../../../../skill-title.js";
import type { useSkillDialogs } from "./useSkillDialogs.js";

/** A skill's id from what the person types: "Sum Up" is /sum-up. The same rule the libraries use. */
export const commandName = (value: string) => value.trim().toLowerCase().replace(/[\s_]+/g, "-").replace(/[^a-z0-9-]/g, "").replace(/-+/g, "-").replace(/^-|-$/g, "").slice(0, 64);

const idle = async () => {};
/** The message box's own commands: a skill can never take one of their names. */
export function reservedCommands(): Set<string> {
  const none: CommandContext = { startFresh: idle, compact: idle, fork: idle, sideQuestion: idle, openContext: () => {}, goal: idle, prompt: idle, busy: false, hasReply: true, thread: { archive: idle, remove: idle } };
  return new Set([...builtinCommands(none, "").map((command) => command.name), "schedule", "skill", "skills"]);
}

/** The second line of a skill's row: where it came from, how often this bot used it, its plugin, and its scan warnings. */
export function RowFacts({ item, botName, usage }: { item: SkillItem; botName: (id: string | undefined) => string | undefined; usage: boolean }) {
  const t = useT();
  const used = !usage ? null : item.usage?.count ? (botName(item.usage.lastBotId) ? t("skills2.usage.by", { line: usageLine(item.usage), bot: botName(item.usage.lastBotId)! }) : usageLine(item.usage)) : t("knowledge.skills.usage.never");
  const parts = [item.source && (item.origin === "imported" || item.origin === "learned") ? t("knowledge.skills.dialog.source", { source: item.source }) : null,
    item.plugin ? t("knowledge.skills.tab.plugin", { name: item.plugin }) : null, used].filter(Boolean);
  return <>
    {parts.length > 0 && <span className="skills-row-meta">{parts.join(" · ")}</span>}
    {item.warnings.length > 0 && <span className="skills-row-warn">{item.warnings.join(". ")}.</span>}
  </>;
}

/** The waiting skill proposals of one bot, one region: each can be reviewed (to enable it) or discarded here. */
export function ProposalsRegion({ proposals, dialogs, say }: { proposals: readonly SkillProposal[]; dialogs: ReturnType<typeof useSkillDialogs>; say: (text: string) => void }) {
  const t = useT();
  if (!proposals.length) return null;
  const label = t("skills2.proposals", { count: proposals.length });
  return <section className="skills-proposals" aria-label={label}>
    <h3>{label}</h3>
    {proposals.map((proposal) => <div key={proposal.id} className="skills-proposal-row">
      <span className="min-w-0 flex-1 truncate"><span className="text-muted">{proposalWords(proposal).kind}</span> {skillWords(proposal.name)}</span>
      <button type="button" className="skills-link" onClick={() => void dialogs.proposal(proposal.id)}>{t("knowledge.skills.tab.reviewName", { name: skillWords(proposal.name) })}</button>
      <button type="button" className="skills-link" aria-label={t("skills2.proposals.discardName", { name: skillWords(proposal.name) })}
        onClick={() => void skillsApi.decide(proposal.id, false).then((result) => say(result.notice), (error) => say(problemText(error)))}>{t("knowledge.skills.dialog.discard")}</button>
    </div>)}
  </section>;
}

/** Skills the bot's project folder carries: read only here; a copy into the bot's own skills is reviewed like an import. */
export function ProjectSkills({ items, location, bot, dialogs, say }: { items: readonly SkillItem[]; location: string; bot: string; dialogs: ReturnType<typeof useSkillDialogs>; say: (text: string) => void }) {
  const t = useT();
  if (!items.length) return null;
  return <section aria-label={t("skills2.project")}>
    <h3>{t("skills2.project")}</h3>
    <p className="skills-hint">{t("skills2.projectHint", { bot })}</p>
    {items.map((item) => <div key={item.key} className="skills-row">
      <button type="button" className="skills-row-main" onClick={() => void dialogs.view(item)} aria-label={t("knowledge.skills.tab.viewSkill", { name: skillWords(item.name) })}>
        <span className="skills-row-title"><strong>{skillWords(item.name)}</strong></span>
        <span className="skills-row-description">{item.description}</span>
        {item.warnings.length > 0 && <span className="skills-row-warn">{item.warnings.join(". ")}.</span>}
      </button>
      <button type="button" className="icon-button" aria-label={t("skills2.projectCopy", { name: skillWords(item.name), bot })} title={t("skills2.projectCopy", { name: skillWords(item.name), bot })}
        onClick={() => void skillsApi.transfer([item.key], location, "copy").then((result) => say(result.notice), (error) => say(problemText(error)))}><Copy size={13} /></button>
    </div>)}
  </section>;
}

/**
 * "Write a command": a skill the person runs by typing /name, never loaded by the bot on its own.
 * The name follows the libraries' rule and may not be one of the message box's own commands.
 */
export function CommandDialog({ location, close, saved }: { location: string; close: () => void; saved: (text: string) => void }) {
  const t = useT();
  const [name, setName] = useState("");
  const [instructions, setInstructions] = useState("");
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  const id = commandName(name);
  const nameProblem = !name.trim() ? "" : !id ? t("skills2.command.badName") : reservedCommands().has(id) ? t("skills2.command.reserved", { name: id }) : "";
  async function submit() {
    if (!id || nameProblem || !instructions.trim() || busy) return;
    setBusy(true); setProblem("");
    const description = translate("skills2.command.description", { name: id });
    try {
      await skillsApi.create(location, { name: id, description, instructions: instructions.trim(), manualOnly: true });
      saved(t("skills2.command.saved", { name: id }));
      close();
    } catch (error) { setProblem(problemText(error)); setBusy(false); }
  }
  return <Dialog title={t("skills2.command.title")} width="form" onClose={() => { if (!busy) close(); }} dirty={busy || !!name.trim() || !!instructions.trim()} onSubmit={() => void submit()} footer={<>
    <button type="button" className="button" disabled={busy} onClick={close}>{t("common.cancel")}</button>
    <button type="submit" className="button primary" disabled={busy || !id || !!nameProblem || !instructions.trim()}>{t("common.save")}</button>
  </>}>
    <div className="skills-dialog-body">
      <label className="skills-field"><span>{t("skills2.command.name")}</span>
        <input autoFocus maxLength={64} placeholder={t("skills2.command.namePlaceholder")} value={name} onChange={(event) => setName(event.target.value)} aria-describedby="skills-command-id" /></label>
      <p id="skills-command-id" className={nameProblem ? "text-xs text-danger" : "text-xs text-muted"} role={nameProblem ? "alert" : undefined}>{nameProblem || (id ? t("skills2.command.preview", { name: id }) : t("skills2.command.rules"))}</p>
      <label className="skills-field"><span>{t("skills2.command.instructions")}</span>
        <textarea rows={7} maxLength={20_000} placeholder={t("skills2.command.instructionsPlaceholder", { input: "{input}" })} value={instructions} onChange={(event) => setInstructions(event.target.value)} /></label>
      {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
    </div>
  </Dialog>;
}


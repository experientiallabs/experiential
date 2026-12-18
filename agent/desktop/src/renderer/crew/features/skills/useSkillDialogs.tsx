import { useState, type ReactNode } from "react";
import { problemText, skillsApi, type SkillItem } from "./api.js";
import { ConfirmDialog, NewSkillDialog, PromptDialog, ReviewDialog } from "./SkillDialogs.js";

/**
 * The dialogs a skills view opens, as one hook: view or review a skill, review a bot's proposal,
 * paste SKILL.md, write a new skill, confirm a removal. `notice` reports results; errors become notices too.
 */
export function useSkillDialogs(notice: (text: string) => void) {
  const [dialog, setDialog] = useState<ReactNode>(null);
  const close = () => setDialog(null);
  const report = (error: unknown) => notice(problemText(error));

  return {
    dialog,
    /** Shows a skill; an unreviewed one asks to be reviewed and enabled, `forLocation` switches a library skill for one bot. */
    async view(item: Pick<SkillItem, "key" | "name" | "reviewed" | "on" | "readOnly" | "source">, review = false, forLocation?: string) {
      try {
        const { text, warnings } = await skillsApi.read(item.key);
        const enable = review ? async () => { notice((await skillsApi.setOn(item.key, true, { reviewed: true, ...(forLocation ? { forLocation } : {}) })).notice); } : undefined;
        setDialog(<ReviewDialog key={item.key} name={item.name} source={item.source} warnings={warnings} text={text} enable={enable} close={close} />);
      } catch (error) { report(error); }
    },
    async proposal(id: string) {
      try {
        const found = await skillsApi.proposal(id);
        if (!found) return notice("This proposal is gone.");
        if (found.status !== "waiting") return notice(found.status === "enabled" ? `${found.name} is already enabled.` : `${found.name} was discarded.`);
        setDialog(<ReviewDialog key={id} name={found.name} source={`Proposed by ${found.botName}${found.replaces ? ", replacing its current skill" : ""}`} warnings={found.warnings} text={found.text}
          enable={async () => notice((await skillsApi.decide(id, true)).notice)} discard={async () => notice((await skillsApi.decide(id, false)).notice)} close={close} />);
      } catch (error) { report(error); }
    },
    paste(location: string) {
      setDialog(<PromptDialog title="Import from SKILL.md" label="SKILL.md text" multiline action="Import"
        placeholder={"---\nname: weekly-report\ndescription: Write the weekly report.\n---\n\nSteps..."}
        run={async (value) => notice((await skillsApi.importText(location, value)).notice)} close={close} />);
    },
    create(location: string, where: string, created?: (keys: string[]) => void) {
      setDialog(<NewSkillDialog where={where} close={close} create={async (draft) => {
        const result = await skillsApi.create(location, draft);
        notice(result.notice); created?.(result.keys ?? []);
      }} />);
    },
    prompt(props: { title: string; label: string; action: string; placeholder?: string; initial?: string; run: (value: string) => Promise<void> }) {
      setDialog(<PromptDialog {...props} close={close} />);
    },
    confirm(title: string, detail: string, action: string, run: () => Promise<void>) {
      setDialog(<ConfirmDialog title={title} detail={detail} action={action} run={run} close={close} />);
    },
  };
}

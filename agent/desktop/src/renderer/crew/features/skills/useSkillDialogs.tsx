import { useState, type ReactNode } from "react";
import { problemText, proposalWords, skillsApi, type SkillItem } from "./api.js";
import { NewSkillDialog, PluginDialog, PromptDialog, ReviewDialog } from "./SkillDialogs.js";
import { ConfirmDialog } from "../../ConfirmDialog.js";
import type { ImportOutcome } from "../../../../main/crew-features/skills-importer.js";
import type { ChangeResult } from "../../../../main/crew-features/skills-service.js";
import { t } from "../../locales/use-locale.js";

/**
 * The dialogs a skills view opens, as one hook: view or review a skill, review a bot's proposal,
 * paste SKILL.md, write a new skill, confirm a removal. `notice` reports results; errors become notices too.
 */
export function useSkillDialogs(notice: (text: string) => void) {
  const [dialog, setDialog] = useState<ReactNode>(null);
  const close = () => setDialog(null);
  const report = (error: unknown) => notice(problemText(error));
  /** The app's one confirm dialog; a confirmed action runs after it closes and reports its error as a notice. */
  const ask = (key: string, title: string, detail: string, action: string, danger: boolean, run: () => Promise<void>) =>
    <ConfirmDialog key={key} request={{ title, body: detail, action, danger }} answer={(confirmed) => { close(); if (confirmed) void run().catch(report); }} />;
  function imported(outcome: ImportOutcome) {
    if (outcome.staged) {
      const staged = outcome.staged;
      setTimeout(() => setDialog(<PluginDialog key={staged.id} review={staged} close={close} add={async (names) => notice((await skillsApi.commitPlugin(staged.id, names)).notice)} />));
    } else if (outcome.notice) notice(outcome.notice);
  }

  /** A learned skill was enabled: report it, and when the setting asks first, offer to share it with the bot's department. */
  function enabled(result: ChangeResult) {
    notice(result.notice);
    const offer = result.shareOffer;
    if (!offer) return;
    const name = offer.key.slice(offer.key.lastIndexOf("/") + 1);
    setTimeout(() => setDialog(ask(`share-${offer.key}`, t("depts.share.offerTitle", { skill: name, department: offer.departmentName }),
      t("depts.share.offerDetail", { department: offer.departmentName }), t("depts.share.offerAction"), false,
      async () => notice((await skillsApi.shareWithDepartment(offer.key)).notice))));
  }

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
        if (found.status !== "waiting") return notice(found.status === "enabled" ? `${found.name} was already applied.` : found.status === "undone" ? `The change to ${found.name} was undone.` : `${found.name} was discarded.`);
        const by = found.by === "bot" ? `Proposed by ${found.botName}` : `Drafted from a conversation with ${found.botName}`;
        const words = proposalWords(found);
        setDialog(<ReviewDialog key={id} name={found.name} title={words.title} action={words.action} source={`${by}${found.reason ? `: ${found.reason}` : ""}`} warnings={found.warnings} text={found.text}
          enable={async () => enabled(await skillsApi.decide(id, true))} discard={async () => notice((await skillsApi.decide(id, false)).notice)} close={close} />);
      } catch (error) { report(error); }
    },
    paste(location: string) {
      setDialog(<PromptDialog title="Import from SKILL.md" label="SKILL.md text" multiline action="Import"
        placeholder={"---\nname: weekly-report\ndescription: Write the weekly report.\n---\n\nSteps..."}
        run={async (value) => imported(await skillsApi.importText(location, value))} close={close} />);
    },
    imported,
    /** Runs an import; a plugin opens its review dialog, anything else reports what landed. */
    async run(work: Promise<ImportOutcome | null>) {
      try { const outcome = await work; if (outcome) imported(outcome); } catch (error) { report(error); }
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
      setDialog(ask(`confirm-${title}`, title, detail, action, true, run));
    },
  };
}

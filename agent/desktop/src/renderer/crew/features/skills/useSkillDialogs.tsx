import { useState, type ReactNode } from "react";
import { problemText, proposalWords, skillsApi, type SkillItem } from "./api.js";
import { NewSkillDialog, PluginDialog, PromptDialog, ReviewDialog } from "./SkillDialogs.js";
import { ConfirmDialog } from "../../../ui/index.js";
import type { ImportOutcome, StagedPlugin } from "../../../../main/crew-features/skills-importer.js";
import type { ChangeResult } from "../../../../main/crew-features/skills-service.js";
import { t } from "../../locales/use-locale.js";
import { titleOf } from "./SkillName.js";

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
  // Plugin reviews wait in line: a second plugin imported while one is under review opens after it.
  const [reviews, setReviews] = useState<StagedPlugin[]>([]);
  const nextReview = () => setReviews((queue) => queue.slice(1));
  function imported(outcome: ImportOutcome) {
    const staged = [...outcome.staged ? [outcome.staged] : [], ...outcome.more ?? []];
    if (staged.length) setReviews((queue) => [...queue, ...staged.filter((entry) => !queue.some((waiting) => waiting.id === entry.id))]);
    if (outcome.notice) notice(outcome.notice);
  }
  const review = reviews[0];
  const reviewing = review && <PluginDialog key={review.id} review={review} waiting={reviews.length - 1} close={nextReview}
    add={async (names) => notice((await skillsApi.commitPlugin(review.id, names)).notice)} />;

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
    dialog: dialog ?? reviewing ?? null,
    /** Shows a skill; an unreviewed one asks to be reviewed and enabled, `forLocation` switches a library skill for one bot. */
    async view(item: Pick<SkillItem, "key" | "name" | "origin" | "reviewed" | "on" | "readOnly" | "source">, review = false, forLocation?: string) {
      try {
        const { text, warnings, files } = await skillsApi.read(item.key);
        const enable = review ? async () => { notice((await skillsApi.setOn(item.key, true, { reviewed: true, ...(forLocation ? { forLocation } : {}) })).notice); } : undefined;
        setDialog(<ReviewDialog key={item.key} name={titleOf(item)} source={item.source} warnings={warnings} text={text} files={files} enable={enable} close={close} />);
      } catch (error) { report(error); }
    },
    async proposal(id: string) {
      try {
        const found = await skillsApi.proposal(id);
        if (!found) return notice(t("knowledge.skills.proposal.gone"));
        if (found.status !== "waiting") return notice(t(found.status === "enabled" ? "knowledge.skills.proposal.alreadyApplied" : found.status === "undone" ? "knowledge.skills.proposal.wasUndone" : "knowledge.skills.proposal.wasDiscarded", { name: found.name }));
        const source = found.by === "bot"
          ? t(found.reason ? "knowledge.skills.proposal.byBotReason" : "knowledge.skills.proposal.byBot", { bot: found.botName, reason: found.reason ?? "" })
          : t(found.reason ? "knowledge.skills.proposal.draftedReason" : "knowledge.skills.proposal.drafted", { bot: found.botName, reason: found.reason ?? "" });
        const words = proposalWords(found);
        setDialog(<ReviewDialog key={id} name={found.name} title={words.title} action={words.action} source={found.source ? `${source} (${found.source})` : source} warnings={found.warnings} text={found.text} files={found.files} sha={found.sha}
          enable={async () => enabled(await skillsApi.decide(id, true))} discard={async () => notice((await skillsApi.decide(id, false)).notice)} close={close} />);
      } catch (error) { report(error); }
    },
    /** Several skills a bot proposed in one call: reviewed together, enabled or discarded together. */
    async batch(id: string) {
      try {
        const items = await skillsApi.batch(id);
        const waiting = items.filter((item) => item.status === "waiting");
        if (!waiting.length) return notice(t("skills2.batch.decided"));
        setDialog(<ReviewDialog key={id} name={waiting[0]!.name} title={t("skills2.batch.reviewTitle", { count: waiting.length, bot: waiting[0]!.botName })} action={t("skills2.batch.enableAll", { count: waiting.length })}
          source={t("knowledge.skills.proposal.byBot", { bot: waiting[0]!.botName })} warnings={[]} text="" parts={waiting.map((item) => ({ name: item.name, files: item.files, warnings: item.warnings, sha: item.sha }))}
          enable={async () => notice((await skillsApi.decideBatch(id, true)).notice)} discard={async () => notice((await skillsApi.decideBatch(id, false)).notice)} close={close} />);
      } catch (error) { report(error); }
    },
    paste(location: string) {
      setDialog(<PromptDialog title={t("knowledge.skills.paste.title")} label={t("shell2.skills.pasteLabel")} multiline action={t("knowledge.skills.paste.action")}
        busyAction={t("knowledge.skills.paste.busy")} placeholder={t("knowledge.skills.paste.placeholder")}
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

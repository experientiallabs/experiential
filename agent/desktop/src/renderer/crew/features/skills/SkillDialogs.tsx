import { useRef, useState, type ReactNode, type RefObject } from "react";
import { TriangleAlert } from "lucide-react";
import { Checkbox, Dialog } from "../../../ui/index.js";
import { problemText } from "./api.js";
import { useT } from "../../locales/use-locale.js";
import { skillWords } from "../../../../skill-title.js";

/**
 * The skills feature's dialogs on the shared Dialog: closing (Escape, the X, the scrim) is held while
 * busy. The review-before-enabling dialog, a small prompt, the new-skill form and the plugin picker.
 */
function SkillsDialog({ title, close, busy = false, dirty = false, wide = false, children, footer, onSubmit, initialFocus }: {
  title: string; close: () => void; busy?: boolean; dirty?: boolean; wide?: boolean; children: ReactNode; footer: ReactNode; onSubmit?: () => void; initialFocus?: RefObject<HTMLElement | null>;
}) {
  return <Dialog title={title} width={wide ? "wide" : "form"} onClose={() => { if (!busy) close(); }} dirty={busy || dirty} initialFocus={initialFocus}
    onSubmit={onSubmit ? () => { if (!busy) onSubmit(); } : undefined} footer={footer}>
    <div className="skills-dialog-body">{children}</div>
  </Dialog>;
}

export function Warnings({ warnings }: { warnings: readonly string[] }) {
  if (!warnings.length) return null;
  return <p className="skills-warnings" role="note"><TriangleAlert size={14} aria-hidden="true" /><span>{warnings.join(". ")}.</span></p>;
}

/** Shows the full SKILL.md before a skill is switched on. Cancel has focus: enabling is a deliberate click. */
/** A skill's files one after another: SKILL.md, then each reference file as its own block. */
function SkillFileBlocks({ files, label }: { files: readonly { path: string; text: string }[]; label: string }) {
  const t = useT();
  // One file needs no heading of its own.
  if (files.length === 1) return <pre className="skills-pre" tabIndex={0} aria-label={label}>{files[0]!.text}</pre>;
  return <div className="skills-file-blocks" role="group" aria-label={label}>
    {files.map((file) => <section key={file.path} aria-label={file.path}>
      <h4 className="skills-file-path">{file.path}</h4>
      <pre className="skills-pre" tabIndex={0} aria-label={t("skills2.review.file", { path: file.path })}>{file.text}</pre>
    </section>)}
  </div>;
}

export function ReviewDialog({ name, source, warnings, text, files, sha, parts, enable, discard, close, title, action }: {
  name: string; source?: string; warnings: readonly string[]; text: string; title?: string; action?: string;
  /** The skill as files: shown as blocks when it carries reference files. */
  files?: readonly { path: string; text: string }[];
  /** The first 8 hex of the reviewed text's sha256, so the person can tell two versions apart. */
  sha?: string;
  /** Several skills reviewed together (a bot's batch), each with its files and warnings. */
  parts?: readonly { name: string; files: readonly { path: string; text: string }[]; warnings: readonly string[]; sha: string }[];
  /** Without `enable` the dialog only shows the skill. */
  enable?: () => Promise<void>; discard?: () => Promise<void>; close: () => void;
}) {
  const t = useT();
  const cancel = useRef<HTMLButtonElement>(null);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  async function act(action: () => Promise<void>) {
    setBusy(true); setProblem("");
    try { await action(); close(); } catch (error) { setProblem(problemText(error)); setBusy(false); }
  }
  return <SkillsDialog title={title ?? (enable ? t("knowledge.skills.words.reviewNew", { name: skillWords(name) }) : skillWords(name))} close={close} busy={busy} wide initialFocus={cancel} footer={enable ? <>
    {discard && <button type="button" className="button me-auto" data-danger="" disabled={busy} onClick={() => void act(discard)}>{t("knowledge.skills.dialog.discard")}</button>}
    <button ref={cancel} type="button" className="button" disabled={busy} onClick={close}>{t("common.cancel")}</button>
    <button type="button" className="button primary" disabled={busy} onClick={() => void act(enable)}>{action ?? t("knowledge.skills.words.enableReviewed")}</button>
  </> : <button ref={cancel} type="button" className="button" onClick={close}>{t("knowledge.skills.dialog.close")}</button>}>
    {(source || sha) && <p className="text-xs text-muted">{[source && t("knowledge.skills.dialog.source", { source }), sha && t("skills2.review.version", { sha })].filter(Boolean).join(" · ")}</p>}
    {parts ? parts.map((part) => <section key={part.name} className="skills-review-part" aria-label={skillWords(part.name)}>
      <h3>{skillWords(part.name)}<span className="ms-2 text-xs font-normal text-muted">{t("skills2.review.version", { sha: part.sha })}</span></h3>
      <Warnings warnings={part.warnings} />
      <SkillFileBlocks files={part.files} label={t("skills2.review.files", { name: skillWords(part.name) })} />
    </section>) : <>
      <Warnings warnings={warnings} />
      {files && files.length > 1 ? <SkillFileBlocks files={files} label={t("skills2.review.files", { name: skillWords(name) })} />
        : <pre className="skills-pre" tabIndex={0} aria-label={t("knowledge.skills.dialog.skillFile")}>{text}</pre>}
    </>}
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </SkillsDialog>;
}

/** One field and an action: a name, a path, or pasted SKILL.md text. */
export function PromptDialog({ title, label, placeholder, initial = "", action, busyAction, multiline = false, run, close }: {
  title: string; label: string; placeholder?: string; initial?: string; action: string; multiline?: boolean;
  /** The action button while it runs ("Importing..."); "Working..." when not given. */
  busyAction?: string;
  run: (value: string) => Promise<void>; close: () => void;
}) {
  const t = useT();
  const [value, setValue] = useState(initial);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  async function submit() {
    if (!value.trim()) return;
    setBusy(true); setProblem("");
    try { await run(value); close(); } catch (error) { setProblem(problemText(error)); setBusy(false); }
  }
  return <SkillsDialog title={title} close={close} busy={busy} dirty={value !== initial} onSubmit={() => void submit()} wide={multiline} footer={<>
    <button type="button" className="button" disabled={busy} onClick={close}>{t("common.cancel")}</button>
    <button type="submit" className="button primary" disabled={busy || !value.trim()}>{busy ? busyAction ?? t("knowledge.skills.dialog.working") : action}</button>
  </>}>
    <label className="skills-field"><span>{label}</span>
      {multiline ? <textarea rows={12} className="font-mono" value={value} placeholder={placeholder} onChange={(event) => setValue(event.target.value)}
        onKeyDown={(event) => { if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) { event.preventDefault(); void submit(); } }} />
        : <input className="font-mono" value={value} placeholder={placeholder} onChange={(event) => setValue(event.target.value)} />}
    </label>
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </SkillsDialog>;
}

/** A skill written by hand: name, one line on what it does, and its instructions. On at once: the person wrote it. */
export function NewSkillDialog({ where, create, close }: { where: string; create: (draft: { name: string; description: string; instructions: string }) => Promise<void>; close: () => void }) {
  const t = useT();
  const [draft, setDraft] = useState({ name: "", description: "", instructions: "" });
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  const set = (field: keyof typeof draft) => (event: { target: { value: string } }) => setDraft({ ...draft, [field]: event.target.value });
  async function submit() {
    setBusy(true); setProblem("");
    try { await create(draft); close(); } catch (error) { setProblem(problemText(error)); setBusy(false); }
  }
  return <SkillsDialog title={t("knowledge.skills.dialog.newTitle", { where })} close={close} busy={busy} dirty={Object.values(draft).some((value) => value.trim())} wide onSubmit={() => void submit()} footer={<>
    <button type="button" className="button" disabled={busy} onClick={close}>{t("common.cancel")}</button>
    <button type="submit" className="button primary" disabled={busy || !draft.name.trim() || !draft.description.trim() || !draft.instructions.trim()}>{t("knowledge.skills.dialog.create")}</button>
  </>}>
    <label className="skills-field"><span>{t("knowledge.skills.dialog.name")}</span><input maxLength={64} placeholder={t("knowledge.skills.dialog.namePlaceholder")} value={draft.name} onChange={set("name")} /></label>
    <label className="skills-field"><span>{t("knowledge.skills.dialog.description")}</span><input maxLength={1024} value={draft.description} onChange={set("description")} /></label>
    <label className="skills-field"><span>{t("knowledge.skills.dialog.instructions")}</span><textarea rows={9} maxLength={20_000} value={draft.instructions} onChange={set("instructions")} /></label>
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </SkillsDialog>;
}

export interface PluginReview {
  id: string;
  plugin: { name: string; version?: string; description?: string };
  skills: { name: string; description: string; warnings: string[]; files: string[]; command?: true }[];
  leftOut: { path: string; reason: string }[];
  problems: string[];
  /** Plugin parts never added (agents, hooks, MCP servers), by kind. */
  notAdded?: { agents: string[]; hooks: string[]; mcp: string[] };
}

/** A plugin bundles several skills: each is listed with its warnings and can be left out. They all start off. */
export function PluginDialog({ review, add, close, waiting = 0 }: { review: PluginReview; add: (names: string[]) => Promise<void>; close: () => void; waiting?: number }) {
  const t = useT();
  const cancel = useRef<HTMLButtonElement>(null);
  const [chosen, setChosen] = useState(() => new Set(review.skills.map((skill) => skill.name)));
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  const label = [review.plugin.name, review.plugin.version].filter(Boolean).join(" ");
  const notAdded = (["agents", "hooks", "mcp"] as const).map((kind) => [kind, review.notAdded?.[kind] ?? []] as const).filter(([, paths]) => paths.length);
  async function submit() {
    setBusy(true); setProblem("");
    try { await add([...chosen]); close(); } catch (error) { setProblem(problemText(error)); setBusy(false); }
  }
  return <SkillsDialog title={t("knowledge.skills.plugin.title", { name: label })} close={close} busy={busy} wide initialFocus={cancel} onSubmit={() => void submit()} footer={<>
    <button ref={cancel} type="button" className="button" disabled={busy} onClick={close}>{t("common.cancel")}</button>
    <button type="submit" className="button primary" disabled={busy || !chosen.size}>{t("knowledge.skills.plugin.add", { count: chosen.size })}</button>
  </>}>
    {review.plugin.description && <p className="text-[13px] leading-5">{review.plugin.description}</p>}
    <p className="text-xs text-muted">{t("knowledge.skills.plugin.startsOff")}</p>
    {[{ label: t("knowledge.skills.plugin.skills"), items: review.skills.filter((skill) => !skill.command) },
      { label: t("knowledge.skills.plugin.commands"), items: review.skills.filter((skill) => skill.command) }].filter((group) => group.items.length).map((group) =>
      <div key={group.label} className="skills-plugin-list" role="group" aria-label={group.label}>
        <h3 className="text-xs font-semibold text-muted">{group.label}</h3>
        {group.items.map((skill) => <Checkbox key={skill.name} className="skills-plugin-row" checked={chosen.has(skill.name)} label={skill.command ? `/${skill.name}` : skill.name}
          onChange={(event) => { const next = new Set(chosen); if (event.target.checked) next.add(skill.name); else next.delete(skill.name); setChosen(next); }}
          description={<>{skill.description}
            {skill.files.length > 1 && <span className="block">{t("knowledge.skills.plugin.uses", { count: skill.files.length - 1 })}</span>}
            {skill.warnings.length > 0 && <span className="skills-plugin-warning">{skill.warnings.join(". ")}.</span>}</>} />)}
      </div>)}
    {notAdded.length > 0 && <div className="skills-plugin-list" role="group" aria-label={t("knowledge.skills.plugin.notAdded")}>
      <h3 className="text-xs font-semibold text-muted">{t("knowledge.skills.plugin.notAdded")}</h3>
      {notAdded.map(([kind, paths]) => <p key={kind} className="text-xs text-muted">{t(`knowledge.skills.plugin.notAdded.${kind}`, { list: paths.slice(0, 4).join(", ") })}</p>)}
    </div>}
    {waiting > 0 && <p className="text-xs text-muted">{t("knowledge.skills.plugin.waiting", { count: waiting })}</p>}
    {review.leftOut.length > 0 && <p className="text-xs text-muted">{t(review.leftOut.length > 5 ? "knowledge.skills.plugin.leftOutMore" : "knowledge.skills.plugin.leftOut",
      { list: review.leftOut.slice(0, 5).map((item) => `${item.path} (${item.reason})`).join(", "), count: review.leftOut.length - 5 })}</p>}
    {review.problems.length > 0 && <p className="text-xs text-danger">{t("knowledge.skills.plugin.unreadable", { list: review.problems.slice(0, 3).join("; ") })}</p>}
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </SkillsDialog>;
}

import { useEffect, useId, useMemo, useRef, useState, type ReactNode } from "react";
import { ChevronRight } from "lucide-react";
import { skillCategories, type SkillRef, type SkillSummary } from "../../shared.js";
import { SkillEditor } from "./SkillEditor.js";
import { useBackdropClose } from "./dialog-backdrop.js";

const builtins: Record<string, { title: string; description: string }> = {
  charts: { title: "Charts", description: "Turn data into a chart you can save as an image." },
  "ci-runners-migration": { title: "CI runner migration", description: "Estimate GitHub Actions costs and plan a move to self-hosted AWS runners." },
  "data-analysis": { title: "Data analysis", description: "Explore a dataset, answer questions, and summarize the findings." },
  docx: { title: "Word documents", description: "Create or edit a formatted Word document." },
  pdf: { title: "PDF", description: "Create PDF documents or extract text from an existing PDF." },
  pptx: { title: "Presentations", description: "Turn an outline or report into PowerPoint slides." },
  xlsx: { title: "Spreadsheets", description: "Build or edit Excel workbooks with formulas and formatting." },
};
const scopeLabels = { chat: "This chat", app: "All chats", builtin: "Built-in" };
type Item = SkillSummary & { title: string };

/** A skill's display name: a built-in's own title, else its command name in sentence case ("release-notes" is "Release notes"). */
export function skillTitle(name: string, builtin: boolean): string {
  return (builtin ? builtins[name]?.title : undefined) ?? name.replace(/-/g, " ").replace(/^./, (letter) => letter.toUpperCase());
}

export function catalog(skills: SkillSummary[]) {
  const namesByTitle = new Map<string, Set<string>>();
  const copies = new Set<string>();
  const first = new Map<string, Item>();
  const all = skills.map((skill) => {
    const display = skill.scope === "builtin" ? builtins[skill.name] : undefined;
    const title = skillTitle(skill.name, skill.scope === "builtin");
    const names = namesByTitle.get(title) ?? new Set<string>();
    names.add(skill.name);
    namesByTitle.set(title, names);
    const item = { ...skill, title, description: display?.description ?? skill.description };
    // The catalog returns chat, app, then built-in, the same precedence used by /skill:name.
    if (first.has(skill.name)) copies.add(skill.name);
    else first.set(skill.name, item);
    return item;
  });
  // Distinct commands can share a display name, such as docx and word-documents.
  for (const item of all) if (namesByTitle.get(item.title)!.size > 1) item.title = item.name;
  const byTitle = (a: Item, b: Item) => a.title.localeCompare(b.title);
  const tiles = [...first.values()].sort(byTitle);
  const categories = Object.entries({ ...skillCategories, uncategorized: "Uncategorized" }).map(([key, title]) => ({
    key, title, skills: tiles.filter((item) => (item.category ?? "uncategorized") === key),
  })).filter((category) => category.skills.length > 0);
  return { categories, all: all.sort(byTitle), copies };
}

/** Every copy of every skill, under the same categories the Skills tab uses. */
function groups(items: Item[]) {
  return Object.entries({ ...skillCategories, uncategorized: "Uncategorized" }).map(([key, title]) => ({
    key, title, skills: items.filter((item) => (item.category ?? "uncategorized") === key),
  })).filter((group) => group.skills.length > 0);
}

function SkillCategory({ category, title, children }: { category: string; title: string; children: ReactNode }) {
  const id = useId();
  const storageKey = `exp-code.skills.collapsed.${category}`;
  const [expanded, setExpanded] = useState(() => {
    try { return localStorage.getItem(storageKey) !== "true"; } catch { return true; }
  });

  function toggle() {
    setExpanded(!expanded);
    try {
      if (expanded) localStorage.setItem(storageKey, "true");
      else localStorage.removeItem(storageKey);
    } catch { /* The category still toggles when local storage is unavailable. */ }
  }

  return <section aria-labelledby={`${id}-heading`}>
    <h3 id={`${id}-heading`}>
      <button type="button" className="skill-category-toggle" aria-expanded={expanded} aria-controls={`${id}-tiles`} onClick={toggle}>
        <ChevronRight size={13} aria-hidden="true" />{title}
      </button>
    </h3>
    <div id={`${id}-tiles`} className="skill-tiles" hidden={!expanded}>{children}</div>
  </section>;
}

export function SkillManager({ id, items, copies, changed, close }: {
  id: string | null; items: Item[]; copies: Set<string>; changed: () => void; close: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [edit, setEdit] = useState<Item | "new" | null>(null);
  const lastControl = useRef("new");
  const backdrop = useBackdropClose(() => dialog.current?.close());
  useEffect(() => {
    const node = dialog.current;
    if (!node) return;
    node.showModal();
    node.querySelector<HTMLButtonElement>(`[data-skill="${lastControl.current}"]`)?.focus();
  }, [edit]);
  function openEditor(item: Item | "new") {
    lastControl.current = item === "new" ? "new" : `${item.scope}/${item.name}`;
    setEdit(item);
  }
  if (edit) return <SkillEditor id={id} existing={edit === "new" ? undefined : edit} close={() => setEdit(null)} changed={changed} />;
  return (
    <dialog ref={dialog} className="skill-dialog skill-manager" aria-labelledby="skill-manager-heading" onClose={close} {...backdrop}>
      <header className="skill-dialog-header"><h2 id="skill-manager-heading">Manage skills</h2><button data-skill="new" className="button ms-auto" onClick={() => openEditor("new")}>Add skill</button></header>
      <div className="skill-manage-groups">{groups(items).map(({ key, title, skills }) => <section key={key} aria-label={title}>
        <h3>{title}</h3>
        <ul className="skill-manage-list">{skills.map((skill) => {
          const ref = `skill-${skill.scope}-${skill.name}`;
          const copy = copies.has(skill.name);
          // The name stays the title (plus scope when copies share it); the description is read as a description.
          return <li key={`${skill.scope}/${skill.name}`}>
            <button data-skill={`${skill.scope}/${skill.name}`} onClick={() => openEditor(skill)}
              aria-labelledby={copy ? `${ref}-title ${ref}-scope` : `${ref}-title`} aria-describedby={skill.description ? `${ref}-description` : undefined}>
              <span className="skill-manage-copy"><span id={`${ref}-title`}>{skill.title}</span>{skill.description && <span id={`${ref}-description`} className="skill-manage-description">{skill.description}</span>}</span>
              {(skill.scope !== "builtin" || copy) && <small id={`${ref}-scope`}>{scopeLabels[skill.scope]}</small>}
            </button>
          </li>;
        })}</ul>
      </section>)}</div>
      <footer className="skill-dialog-footer"><button className="button" onClick={() => dialog.current?.close()}>Done</button></footer>
    </dialog>
  );
}

export function SkillsPanel({ id, canRun, launch, managing, closeManager }: {
  id: string | null; canRun: boolean; launch: (skill: SkillRef) => void; managing: boolean; closeManager: () => void;
}) {
  const [skills, setSkills] = useState<SkillSummary[]>([]);
  const [error, setError] = useState("");
  const [revision, setRevision] = useState(0);
  const [tip, setTip] = useState<string | null>(null);
  const prefix = useId();
  const { categories, all, copies } = useMemo(() => catalog(skills), [skills]);
  useEffect(() => {
    let current = true;
    window.desktop.skills(id).then((next) => { if (current) { setSkills(next); setError(""); } })
      .catch((failure: Error) => { if (current) setError(failure.message); });
    return () => { current = false; };
  }, [id, revision]);
  useEffect(() => {
    if (tip === null) return;
    const dismiss = (event: globalThis.KeyboardEvent) => { if (event.key === "Escape") setTip(null); };
    document.addEventListener("keydown", dismiss);
    return () => document.removeEventListener("keydown", dismiss);
  }, [tip]);

  return <>
    {error && <div role="alert" className="mb-2 text-xs text-danger">{error} <button className="ui-link" onClick={() => setRevision((value) => value + 1)}>Retry</button></div>}
    <div className="skill-categories" role="group" aria-label="Run a skill">
      {categories.map(({ key, title, skills }) => <SkillCategory key={key} category={key} title={title}>
        {skills.map((skill) => {
          const tipId = `${prefix}-${skill.name}`;
          const open = tip === skill.name && !managing;
          const dismiss = () => setTip((current) => current === skill.name ? null : current);
          return <span className="skill-tile-wrap" key={skill.name} onPointerLeave={dismiss}>
            <button className="skill-tile" data-described={open || undefined} aria-label={`Run ${skill.title}`} aria-describedby={tipId} aria-disabled={!canRun}
              onPointerEnter={(event) => { if (event.pointerType !== "touch") setTip(skill.name); }}
              onFocus={() => setTip(skill.name)} onBlur={dismiss}
              onClick={() => { dismiss(); if (canRun) launch({ scope: skill.scope, name: skill.name }); }}>
              {skill.title}
            </button>
            <span id={tipId} role="tooltip" className="skill-tooltip" hidden={!open}><span>{skill.description}</span></span>
          </span>;
        })}
      </SkillCategory>)}
    </div>
    {managing && <SkillManager id={id} items={all} copies={copies} close={closeManager} changed={() => setRevision((value) => value + 1)} />}
  </>;
}

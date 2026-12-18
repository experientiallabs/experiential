/** The right-click menu: what it offers for the spot clicked. Pure; electron.ts turns it into a Menu. */

export type ContextAction =
  | { kind: "role"; role: "cut" | "copy" | "paste" | "selectAll" }
  | { kind: "replace"; word: string }
  | { kind: "learn"; word: string }
  | { kind: "lookUp" };
export type ContextItem = { type: "separator" } | { type: "item"; label: string; enabled: boolean; action: ContextAction };

/** The parts of Electron's context-menu params the menu reads. */
export interface ContextParams {
  isEditable: boolean;
  selectionText: string;
  misspelledWord: string;
  dictionarySuggestions: string[];
  editFlags: { canCut: boolean; canCopy: boolean; canPaste: boolean; canSelectAll: boolean };
}

/** The menu for a right click, or empty when there is nothing to offer. `text` reads locale keys. */
export function contextMenuItems(params: ContextParams, platform: NodeJS.Platform, text: (key: string, vars?: Record<string, string>) => string): ContextItem[] {
  const items: ContextItem[] = [];
  const separate = () => { if (items.length && items.at(-1)!.type !== "separator") items.push({ type: "separator" }); };
  if (params.isEditable && params.misspelledWord) {
    const suggestions = params.dictionarySuggestions.slice(0, 5);
    for (const word of suggestions) items.push({ type: "item", label: word, enabled: true, action: { kind: "replace", word } });
    if (!suggestions.length) items.push({ type: "item", label: text("appearance.menu.noSuggestions"), enabled: false, action: { kind: "lookUp" } });
    items.push({ type: "item", label: text("appearance.menu.addToDictionary"), enabled: true, action: { kind: "learn", word: params.misspelledWord } });
    separate();
  }
  const selection = params.selectionText.trim();
  if (selection && platform === "darwin") {
    const shown = selection.length > 24 ? `${selection.slice(0, 24)}...` : selection;
    items.push({ type: "item", label: text("appearance.menu.lookUp", { text: shown }), enabled: true, action: { kind: "lookUp" } });
    separate();
  }
  if (params.isEditable) {
    items.push({ type: "item", label: text("appearance.menu.cut"), enabled: params.editFlags.canCut, action: { kind: "role", role: "cut" } });
    items.push({ type: "item", label: text("appearance.menu.copy"), enabled: params.editFlags.canCopy, action: { kind: "role", role: "copy" } });
    items.push({ type: "item", label: text("appearance.menu.paste"), enabled: params.editFlags.canPaste, action: { kind: "role", role: "paste" } });
    separate();
    items.push({ type: "item", label: text("appearance.menu.selectAll"), enabled: params.editFlags.canSelectAll, action: { kind: "role", role: "selectAll" } });
  } else if (selection) {
    items.push({ type: "item", label: text("appearance.menu.copy"), enabled: true, action: { kind: "role", role: "copy" } });
  }
  while (items.at(-1)?.type === "separator") items.pop();
  return items;
}

/** A download's file name made safe and unique in its folder: "report.pdf", then "report (1).pdf". */
export function downloadName(suggested: string, exists: (name: string) => boolean): string {
  const base = suggested.replace(/[\p{Cc}\p{Cf}/\\:]/gu, "_").replace(/^\.+/, "").trim().slice(0, 180) || "download";
  if (!exists(base)) return base;
  const dot = base.lastIndexOf(".");
  const [stem, extension] = dot > 0 ? [base.slice(0, dot), base.slice(dot)] : [base, ""];
  for (let index = 1; index < 10_000; index++) {
    const candidate = `${stem} (${index})${extension}`;
    if (!exists(candidate)) return candidate;
  }
  throw new Error("appearance.error.download");
}

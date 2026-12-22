import type { Parent, PhrasingContent, Root, RootContent } from "mdast";
import { bareFileName, localPath, tokenizeInline, type InlineToken } from "./text.js";

/** Class names the inline pass puts on spans; RichMarkdown's `span` renderer reads them. */
export const INLINE_CLASS = { spoiler: "md-spoiler", mention: "md-mention", sha: "md-sha", path: "md-path", codePath: "md-code-path" } as const;

function span(className: string, value: string): PhrasingContent {
  return { type: "text", value, data: { hName: "span", hProperties: { className: [className] } } } as PhrasingContent;
}

function toNodes(token: InlineToken): PhrasingContent {
  switch (token.kind) {
    case "text": return { type: "text", value: token.value };
    case "break": return { type: "break" };
    case "spoiler": return span(INLINE_CLASS.spoiler, token.value);
    case "mention": return span(INLINE_CLASS.mention, token.value);
    case "sha": return span(INLINE_CLASS.sha, token.value);
    case "path": return span(INLINE_CLASS.path, token.value);
    case "link": return { type: "link", url: token.href, children: [{ type: "text", value: token.value }] };
  }
}

const SKIP = new Set(["link", "linkReference", "inlineCode", "code", "math", "inlineMath", "definition", "html"]);

function walk(node: Parent, options: { botNames: string[]; paths: boolean }): void {
  const next: RootContent[] = [];
  let changed = false;
  for (const child of node.children) {
    if (child.type === "text") {
      const tokens = tokenizeInline(child.value, options);
      if (tokens.length === 1 && tokens[0]!.kind === "text") { next.push(child); continue; }
      next.push(...tokens.map(toNodes));
      changed = true;
      continue;
    }
    if (child.type === "inlineCode" && options.paths && (localPath(child.value) || bareFileName(child.value))) {
      child.data = { ...child.data, hProperties: { className: [INLINE_CLASS.codePath] } };
    }
    if (!SKIP.has(child.type) && "children" in child) walk(child as Parent, options);
    next.push(child);
  }
  if (changed) node.children = next as typeof node.children;
}

/** A remark plugin: spoilers, bot mentions, GitHub refs, commit SHAs, local paths and table cell breaks. */
export function remarkInline(options: { botNames?: string[]; paths?: boolean } = {}) {
  const settings = { botNames: options.botNames ?? [], paths: options.paths ?? false };
  return (tree: Root) => { walk(tree, settings); };
}

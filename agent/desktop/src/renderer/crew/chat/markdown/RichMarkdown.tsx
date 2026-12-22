import katex from "katex";
import { parseThreadLink, ThreadRefLink } from "../../composer/thread-refs.js";
import { Children, isValidElement, memo, useMemo, useRef, type ReactElement, type ReactNode } from "react";
import ReactMarkdown, { defaultUrlTransform, type Components, type UrlTransform } from "react-markdown";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import { CodeCard, DraftCard, OpenFence } from "./CodeCard.js";
import { DiagramCard } from "./DiagramCard.js";
import { HtmlPreview } from "./HtmlPreview.js";
import { FileLink, GatedImage, SettingsLink, Spoiler, WebLink } from "./Inline.js";
import { INLINE_CLASS, remarkInline } from "./remark-inline.js";
import { RichTable, type TableCell, type TableData } from "./RichTable.js";
import { escapeCurrency, localPath, repairTables, SETTINGS_LINK, settingsLinkSection, splitBlocks, textDirection } from "./text.js";

/** The file name an ```html fence shows and saves as. */
const HTML_SNIPPET_NAME = "snippet.html";

export interface RichMarkdownProps {
  content: string;
  streaming?: boolean;
  conversationId: string | null;
  botNames?: string[];
  onInsert?(text: string): void;
  onOpenFile?(path: string): void;
}

type Props = { className?: string; children?: ReactNode; style?: { textAlign?: string } };

/** The plain text of rendered markdown children. */
export function nodeText(node: ReactNode): string {
  if (typeof node === "string") return node;
  if (typeof node === "number") return String(node);
  if (Array.isArray(node)) return node.map(nodeText).join("");
  if (isValidElement<Props>(node)) return nodeText(node.props.children);
  return "";
}

function elements(node: ReactNode): ReactElement<Props>[] {
  return Children.toArray(node).filter((child): child is ReactElement<Props> => isValidElement<Props>(child));
}

/** Reads a rendered markdown table (thead/tbody/tr/th/td elements) into cells. */
export function tableData(children: ReactNode): TableData {
  const header: TableCell[] = [];
  const rows: TableCell[][] = [];
  for (const section of elements(children)) {
    for (const row of elements(section.props.children)) {
      const cells = elements(row.props.children).map((cell): TableCell => ({
        node: cell.props.children, text: nodeText(cell.props.children).trim(),
        align: cell.props.style?.textAlign as TableCell["align"],
      }));
      if (section.type === "thead" && !header.length) header.push(...cells);
      else rows.push(cells);
    }
  }
  return { header, rows };
}

/** TeX as MathML (no fonts or styles needed); the source text when KaTeX cannot parse it. */
export function mathMarkup(tex: string, display: boolean): string {
  return katex.renderToString(tex, { output: "mathml", displayMode: display, throwOnError: false, trust: false, strict: "ignore", maxSize: 50, maxExpand: 500 });
}

function directed(Tag: "p" | "li" | "blockquote" | "h1" | "h2" | "h3" | "h4" | "h5" | "h6", className: string) {
  return function Directed({ children }: Props) {
    return <Tag className={className} dir={textDirection(nodeText(children)) ?? "auto"}>{children}</Tag>;
  };
}

function components(options: { onInsert?(text: string): void; onOpenFile?(path: string): void }): Components {
  return {
    pre({ children }) {
      const child = elements(children)[0];
      const className = child?.props.className ?? "";
      const code = nodeText(child?.props.children ?? children).replace(/\n$/, "");
      if (/\bmath-display\b/.test(className)) {
        return <div className="md-math-display" dangerouslySetInnerHTML={{ __html: mathMarkup(code, true) }} />;
      }
      const language = /language-([\w+#.-]+)/.exec(className)?.[1] ?? "";
      if (language === "draft") return <DraftCard text={code} onInsert={options.onInsert} />;
      if (language === "mermaid") return <DiagramCard code={code} />;
      if (language === "html") return <HtmlPreview html={code} title={HTML_SNIPPET_NAME} initialView="source" />;
      return <CodeCard code={code} language={language} />;
    },
    code({ className, children }) {
      if (className?.includes("math-inline")) return <span className="md-math" dangerouslySetInnerHTML={{ __html: mathMarkup(nodeText(children), false) }} />;
      if (className?.includes(INLINE_CLASS.codePath)) {
        const label = nodeText(children);
        return <FileLink path={localPath(label) ?? label} label={label} code onOpenFile={options.onOpenFile} />;
      }
      return <code className="md-code-inline" dir="ltr">{children}</code>;
    },
    a({ href, children }) {
      if (settingsLinkSection(href ?? "")) return <SettingsLink href={href!}>{children}</SettingsLink>;
      // A "#thread" reference (a bot quoting one, or the person's own): opens that thread in place.
      if (parseThreadLink(href ?? "")) return <ThreadRefLink title={nodeText(children).replace(/^#/, "")} link={href!} />;
      return <WebLink href={href ?? ""}>{children}</WebLink>;
    },
    img({ src, alt }) {
      return <GatedImage src={typeof src === "string" ? src : ""} alt={alt ?? ""} />;
    },
    span({ className, children }) {
      const text = nodeText(children);
      switch (className) {
        case INLINE_CLASS.spoiler: return <Spoiler>{children}</Spoiler>;
        case INLINE_CLASS.mention: return <span className="md-mention">@{text}</span>;
        case INLINE_CLASS.sha: return <code className="md-code-inline md-sha" title={text}>{text.slice(0, 7)}</code>;
        case INLINE_CLASS.path: return <FileLink path={localPath(text) ?? text} label={text} onOpenFile={options.onOpenFile} />;
        default: return <span className={className}>{children}</span>;
      }
    },
    table({ children }) {
      return <RichTable data={tableData(children)} />;
    },
    p: directed("p", "md-p"),
    li: directed("li", "md-li"),
    blockquote: directed("blockquote", "md-quote"),
    h1: directed("h1", "md-h md-h1"),
    h2: directed("h2", "md-h md-h2"),
    h3: directed("h3", "md-h md-h3"),
    h4: directed("h4", "md-h md-h4"),
    h5: directed("h5", "md-h md-h4"),
    h6: directed("h6", "md-h md-h4"),
    ul({ children, className }) { return <ul className={className?.includes("contains-task-list") ? "md-list md-tasks" : "md-list md-ul"}>{children}</ul>; },
    ol({ children, start }) { return <ol className="md-list md-ol" start={start}>{children}</ol>; },
    hr() { return <hr className="md-hr" />; },
  };
}

/** Prepares one block of reply text for parsing. */
export function prepare(markdown: string): string {
  return escapeCurrency(repairTables(markdown));
}

/** Keeps inline data images (they need no network) and app-settings links; every other URL goes through the safe default. */
export const urlTransform: UrlTransform = (url, key) => {
  if (key === "src" && /^data:image\/(png|jpe?g|gif|webp|avif);base64,[a-z0-9+/=\s]+$/i.test(url)) return url;
  if (key === "href" && SETTINGS_LINK.test(url.trim())) return url.trim();
  if (key === "href" && parseThreadLink(url.trim())) return url.trim();
  return defaultUrlTransform(url);
};

type Plugins = { remark: NonNullable<Parameters<typeof ReactMarkdown>[0]["remarkPlugins"]>; components: Components };

const Block = memo(function Block({ text, plugins }: { text: string; plugins: Plugins }) {
  return <ReactMarkdown remarkPlugins={plugins.remark} components={plugins.components} urlTransform={urlTransform} skipHtml>{prepare(text)}</ReactMarkdown>;
});

/**
 * A bot reply as rich markdown: tables with search and CSV, highlighted code, math (MathML), spoilers,
 * mentions, GitHub refs, file links, gated remote images, link hover cards and draft cards. Raw HTML
 * is never rendered. While `streaming`, finished blocks are parsed once and an open code fence shows
 * as plain text.
 */
export const RichMarkdown = memo(function RichMarkdown({ content, streaming, conversationId, botNames, onInsert, onOpenFile }: RichMarkdownProps) {
  const names = (botNames ?? []).join("\u0000");
  // Renderers stay the same functions while the callbacks change identity, so cards (a drawn diagram,
  // a preview's view) keep their state across parent renders.
  const callbacks = useRef({ onInsert, onOpenFile });
  callbacks.current = { onInsert, onOpenFile };
  const canInsert = Boolean(onInsert);
  const canOpen = Boolean(onOpenFile);
  const plugins = useMemo<Plugins>(() => ({
    remark: [remarkGfm, [remarkMath, { singleDollarTextMath: true }], [remarkInline, { botNames: names ? names.split("\u0000") : [], paths: true }]],
    components: components({
      onInsert: canInsert ? (text) => callbacks.current.onInsert?.(text) : undefined,
      onOpenFile: canOpen ? (path) => callbacks.current.onOpenFile?.(path) : undefined,
    }),
  }), [names, canInsert, canOpen]);
  const view = useMemo(() => streaming ? splitBlocks(content) : { blocks: [content], open: null }, [content, streaming]);
  return <div className="md-root" data-testid="rich-markdown" data-conversation={conversationId ?? undefined} aria-busy={streaming || undefined}>
    {view.blocks.map((block, index) => <Block key={index} text={block} plugins={plugins} />)}
    {view.open && <OpenFence code={view.open.code} language={view.open.language} />}
  </div>;
});

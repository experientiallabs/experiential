import { Children, isValidElement, memo, useState, type ReactElement, type ReactNode } from "react";
import ReactMarkdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import { CodeBlock } from "./CodeBlock.js";
import { t, useT } from "../crew/locales/use-locale.js";

/** Render model output without raw HTML, remote images, or renderer navigation. */
function nodeText(node: ReactNode): string {
  if (typeof node === "string") {
    return node;
  }
  if (Array.isArray(node)) {
    return node.map(nodeText).join("");
  }
  if (isValidElement<{ children?: ReactNode }>(node)) {
    return nodeText(node.props.children);
  }
  // Numbers stringify; null/undefined/booleans contribute nothing.
  return typeof node === "number" ? String(node) : "";
}

const COMPONENTS: Components = {
  // A fence arrives as <pre><code class="language-x">. Taking over `pre` (not
  // `code`) is what separates block from inline reliably: react-markdown
  // dropped the `inline` prop, and an unlabelled fence carries no className to
  // discriminate on. The inner `code` override never runs for these, because
  // this replacement does not render its own children.
  pre({ children }) {
    const child = Children.toArray(children).find((node) => isValidElement(node)) as
      | ReactElement<{ className?: string; children?: ReactNode }>
      | undefined;
    const language = /language-([\w+#-]+)/.exec(child?.props.className ?? "")?.[1] ?? "text";
    return <CodeBlock code={nodeText(child?.props.children ?? children)} flush language={language} />;
  },
  code({ children }) {
    return (
      <code className="rounded-control border border-line bg-surface-subtle px-1 py-0.5 font-mono text-[0.92em] text-ink">
        {children}
      </code>
    );
  },
  a: function WebLink({ children, href }) {
    const t = useT();
    const [message, setMessage] = useState<string | null>(null);
    if (!href || !/^https?:\/\//i.test(href)) return <span>{children}</span>;
    return (
      <>
      <button
        type="button"
        className="ui-link"
        title={t("classic.markdown.copyLink", { url: href })}
        onClick={() => { void window.desktop.copyText(href).then(() => setMessage(t("classic.markdown.linkCopied")), () => setMessage(t("classic.markdown.linkCopyFailed"))); }}
      >
        {children}
      </button>
      {message && <span role="status" className="text-sm text-muted"> ({message})</span>}
      </>
    );
  },
  p({ children }) {
    return <p className="my-2 first:mt-0 last:mb-0">{children}</p>;
  },
  ul({ children }) {
    return <ul className="my-2 list-disc ps-5 first:mt-0 last:mb-0 marker:text-muted-2">{children}</ul>;
  },
  ol({ children }) {
    return (
      <ol className="my-2 list-decimal ps-5 first:mt-0 last:mb-0 marker:text-muted-2">{children}</ol>
    );
  },
  li({ children }) {
    return <li className="my-0.5">{children}</li>;
  },
  h1({ children }) {
    return <h1 className="mb-1.5 mt-3 text-title font-semibold first:mt-0">{children}</h1>;
  },
  h2({ children }) {
    return <h2 className="mb-1.5 mt-3 text-heading font-semibold first:mt-0">{children}</h2>;
  },
  h3({ children }) {
    return <h3 className="mb-1 mt-2.5 text-chat font-semibold first:mt-0">{children}</h3>;
  },
  h4({ children }) {
    return <h4 className="mb-1 mt-2.5 text-[13px] font-semibold text-ink-soft first:mt-0">{children}</h4>;
  },
  blockquote({ children }) {
    return (
      <blockquote className="my-2 border-s-2 border-line-strong ps-3 text-ink-soft first:mt-0 last:mb-0">
        {children}
      </blockquote>
    );
  },
  hr() {
    return <hr className="my-3 border-0 border-t border-line" />;
  },
  table({ children }) {
    // Wide model tables scroll inside the bubble rather than widening it.
    return (
      <div className="my-2 overflow-x-auto first:mt-0 last:mb-0">
        <table className="w-full border-collapse text-[12px]">{children}</table>
      </div>
    );
  },
  th({ children }) {
    return (
      <th className="border border-line bg-surface-subtle px-2 py-1 text-start font-semibold">
        {children}
      </th>
    );
  },
  td({ children }) {
    return <td className="border border-line px-2 py-1 align-top">{children}</td>;
  }
};

// Images in model output remain inert instead of making network requests.
const INERT_IMAGE_COMPONENTS: Components = {
  ...COMPONENTS,
  img({ alt, src }) {
    return (
      <span className="rounded-control border border-line bg-surface-subtle px-1 py-0.5 font-mono text-[0.92em] text-muted">
        [{t("classic.markdown.image")}{alt ? `: ${alt}` : ""}{typeof src === "string" ? ` (${src})` : ""}]
      </span>
    );
  }
};


const REMARK_PLUGINS = [remarkGfm];
export const Markdown = memo(function Markdown({ content }: { content: string }) {
  return <div className="break-words text-chat text-ink" data-testid="markdown">
    <ReactMarkdown components={INERT_IMAGE_COMPONENTS} remarkPlugins={REMARK_PLUGINS}>{content}</ReactMarkdown>
  </div>;
});

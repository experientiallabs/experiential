import { describe, expect, it } from "vitest";
import { decodeEntities, htmlToText, parseAttributes } from "./html-text.js";

const page = (body: string, head = "<title>Doc &amp; Co</title>") => `<!doctype html><html><head>${head}<script>var x = "<p>no</p>";</script><style>p{}</style></head><body>${body}</body></html>`;

describe("htmlToText", () => {
  it("keeps headings, paragraphs, lists, links and drops scripts and styles", () => {
    const { title, text } = htmlToText(
      page('<h1>Heading</h1><p>Body   text\n with <a href="/next">a link</a> and <code>inline()</code>.</p><ul><li>One</li><li>Two<ol><li>Nested</li></ol></li></ul>'),
      "https://example.com/docs/page"
    );
    expect(title).toBe("Doc & Co");
    expect(text).toBe("# Heading\n\nBody text with [a link](https://example.com/next) and `inline()`.\n\n- One\n- Two\n  1. Nested");
    expect(text).not.toContain("no");
  });

  it("keeps code blocks verbatim in fences with their language", () => {
    const { text } = htmlToText(page('<p>Run:</p><pre><code class="language-bash">curl -s \\\n  https://a.example\n\n  &lt;done&gt;</code></pre><p>After</p>'));
    expect(text).toBe("Run:\n\n```bash\ncurl -s \\\n  https://a.example\n\n  <done>\n```\n\nAfter");
  });

  it("prefers the main content over navigation and sidebars when it has enough text", () => {
    const article = "Real content. ".repeat(30).trim();
    const { text } = htmlToText(
      page(`<nav><a href="/a">Nav link</a></nav><div class="sidebar">Side</div><main><h1>Title</h1><p>${article}</p><div class="toc">Contents</div></main><footer>Foot</footer>`)
    );
    expect(text).toBe(`# Title\n\n${article}`);
  });

  it("falls back to the whole page when the main region is thin, dropping chrome", () => {
    const { text } = htmlToText(page("<header>Site name</header><main><p>Short</p></main><div><p>Elsewhere</p></div><footer>Foot</footer>"));
    expect(text).toBe("Short\n\nElsewhere");
  });

  it("drops hidden elements and renders tables as rows", () => {
    const { text } = htmlToText(page('<div hidden>gone</div><p aria-hidden="true">gone</p><p style="display: none">gone</p><table><tr><th>A</th><th>B</th></tr><tr><td>1</td><td>2</td></tr></table>'));
    expect(text).toBe("A | B\n1 | 2");
  });

  it("tolerates broken markup and reports the meta description", () => {
    const { text, description } = htmlToText('<meta name="description" content="About it"><p>Open <b>bold <i>both</p><p>Next & more < less');
    expect(description).toBe("About it");
    expect(text).toBe("Open bold both\n\nNext & more < less");
  });

  it("returns no text for a page built by JavaScript", () => {
    expect(htmlToText('<html><body><div hidden=""></div><script>self.__next_f.push([1,"text"])</script></body></html>').text).toBe("");
  });
});

describe("decodeEntities and parseAttributes", () => {
  it("decodes named and numeric references and leaves unknown ones", () => {
    expect(decodeEntities("&lt;a&gt; &#39;x&#x27; &copy; &bogus; &amp")).toBe("<a> 'x' © &bogus; &");
  });

  it("reads quoted, unquoted and bare attributes", () => {
    const attributes = parseAttributes(` href="/a?b=1&amp;c=2" class='x y' hidden data-n=3`);
    expect(Object.fromEntries(attributes)).toEqual({ href: "/a?b=1&c=2", class: "x y", hidden: "", "data-n": "3" });
  });
});

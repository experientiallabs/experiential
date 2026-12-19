const MAX_DEPTH = 128;
const MAX_ITEMS = 50_000; // One full PR report list.
const MAX_MEMBERS = 1_024;
const MAX_VALUES = 1_000_000;
const MAX_SHAPE_MEMBERS = 16_384;

type Scope = { keys: Set<string> | null; width: number };

function nextToken(text: string, index: number): string | undefined {
  while (text.charCodeAt(index) <= 0x20) index++;
  return text[index];
}

/** Bound structure and check names before JSON.parse materializes the document and discards duplicates. */
export function parseStrictJson(text: string): unknown {
  try {
    const scopes: Scope[] = [];
    const shapes = new Set<string>();
    let shapeMembers = 0;
    // The root counts once. Every nonempty container adds its first child, then
    // each comma outside a string adds another. Member names are not values.
    let values = 1;
    for (let i = 0; i < text.length; i++) {
      const c = text[i];
      if (c === "{" || c === "[") {
        if (scopes.length === MAX_DEPTH) throw new SyntaxError();
        const empty = nextToken(text, i + 1) === (c === "{" ? "}" : "]");
        if (!empty && ++values > MAX_VALUES) throw new SyntaxError();
        scopes.push({ keys: c === "{" ? new Set() : null, width: empty ? 0 : 1 });
      } else if (c === ",") {
        const scope = scopes.at(-1);
        if (!scope || ++scope.width > (scope.keys ? MAX_MEMBERS : MAX_ITEMS) || ++values > MAX_VALUES) {
          throw new SyntaxError();
        }
      } else if (c === "}" || c === "]") {
        const keys = scopes.pop()?.keys;
        if (keys?.size) {
          // V8 can retain large amounts of metadata for different property orders.
          // Charge each ordered sequence of decoded names once, not every report row.
          const shape = JSON.stringify([...keys]);
          if (!shapes.has(shape)) {
            shapeMembers += keys.size;
            if (shapeMembers > MAX_SHAPE_MEMBERS) throw new SyntaxError();
            shapes.add(shape);
          }
        }
      } else if (c === '"') {
        const start = i;
        while (++i < text.length && text[i] !== '"') {
          if (text[i] === "\\") i++; // Skip escaped quotes and backslashes alike.
        }
        const keys = scopes.at(-1)?.keys;
        // Only member names precede a colon. Native parsing validates all syntax,
        // including escapes and whitespace, and decodes equivalent key spellings.
        if (keys && nextToken(text, i + 1) === ":") {
          const key: string = JSON.parse(text.slice(start, i + 1));
          if (keys.has(key)) throw new SyntaxError();
          keys.add(key);
        }
      }
    }
    return JSON.parse(text);
  } catch {
    // Native parser errors can quote sensitive input.
    throw new SyntaxError("Invalid JSON");
  }
}

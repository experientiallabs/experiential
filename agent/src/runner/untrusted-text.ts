/** The display side of `untrustedData` (untrusted.ts), free of Node modules so the desktop window can import it. */

/** The text inside an `untrustedData` fence, or the text itself; for screens that show a tool's raw result. */
export function untrustedText(text: string): string {
  const match = /^<untrusted-data id="([0-9a-f]{12})" source="[^"]*">\n[^\n]*\n([\s\S]*)\n<\/untrusted-data id="\1">$/.exec(text);
  return match ? match[2]! : text;
}

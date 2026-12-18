/** The message that runs a saved workflow: `/name key=value key="two words"`; blank values keep the saved ones. */
export function runCommand(name: string, values: Readonly<Record<string, string>>): string {
  const args = Object.entries(values).flatMap(([key, value]) => {
    const text = value.trim();
    if (!text) return [];
    return [`${key}=${/^[^\s"'=]+$/.test(text) ? text : JSON.stringify(text)}`];
  });
  return [`/${name}`, ...args].join(" ");
}

/** A skill's words for people, shared by the host's notices and the renderer's lists: "weekly-report" reads "Weekly report". */
export function skillWords(name: string): string {
  return name.replace(/-/g, " ").replace(/^./, (letter) => letter.toUpperCase());
}

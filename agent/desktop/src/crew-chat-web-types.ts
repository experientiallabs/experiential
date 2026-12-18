/** Host actions for links, remote images and saved snippets in bot replies (the `chat` feature, `webPart`). */
export interface WebApi {
  /** Opens an https link in the user's browser. */
  openLink(url: string): Promise<void>;
  /** Fetches an https image on the host and returns it as a data URL (at most 10 MB). */
  loadImage(url: string): Promise<string>;
  /** Asks where to save `text` (code, CSV) and writes it. Returns the saved path, or null when cancelled. */
  saveText(defaultName: string, text: string): Promise<string | null>;
}

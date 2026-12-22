/** Host actions for links, remote images and saved snippets in bot replies (the `chat` feature, `webPart`). */
export interface WebApi {
  /** Opens an https link in the user's browser. */
  openLink(url: string): Promise<void>;
  /** Fetches an https image on the host and returns it as a data URL (at most 10 MB). */
  loadImage(url: string): Promise<string>;
  /** Asks where to save `text` (code, CSV) and writes it. Returns the saved path, or null when cancelled. */
  saveText(defaultName: string, text: string): Promise<string | null>;
  /** Puts a PNG picture (a `data:image/png;base64,` URL, at most 10 MB) on the clipboard. */
  copyImage(pngDataUrl: string): Promise<void>;
  /**
   * Keeps an HTML page for a preview frame and returns its URL (`exp-code://preview/<token>`), served
   * with a policy that allows no scripts and no network.
   */
  previewHtml(html: string): Promise<string>;
  /**
   * Whether `owner/repo#number` is an issue or a pull request, asked of GitHub with the user's GitHub
   * connector. Null when GitHub is not connected (no request is made) or GitHub cannot say.
   */
  githubRef(owner: string, repo: string, number: number): Promise<GithubRefInfo | null>;
}

/** What GitHub says about an issue or pull request number. */
export interface GithubRefInfo {
  kind: "issue" | "pull";
  /** The issue or pull request title, at most 200 characters. */
  title: string;
  state: "open" | "closed" | "merged";
}

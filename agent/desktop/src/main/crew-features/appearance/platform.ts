/**
 * The operating-system side of Crew's appearance feature: the theme file dialog, spellcheck and the
 * global shortcut. The Electron adapter (`electron.ts`) implements it; tests use a fake.
 */
export interface AppearancePlatform {
  /** An open dialog for a theme file; the chosen path or null. */
  chooseThemeFile(): Promise<string | null>;
  setSpellcheck(on: boolean): void;
  /**
   * Makes `accelerator` the shortcut that shows Crew from any app, replacing the previous one, or
   * removes it (null). False when the system refused it (another app holds it).
   */
  setGlobalShortcut(accelerator: string | null): boolean;
}

let current: AppearancePlatform | null = null;
/** Set once by the app before the Crew features start. */
export function attachAppearancePlatform(platform: AppearancePlatform | null): void { current = platform; }
export function appearancePlatform(): AppearancePlatform | null { return current; }

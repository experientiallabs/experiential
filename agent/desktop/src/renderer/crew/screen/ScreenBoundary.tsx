import { Component, type ReactNode } from "react";
import { t } from "../locales/use-locale.js";

/** Keeps a failing Screen tab from taking the window down: one line and Reload. */
export class ScreenBoundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError(): { failed: boolean } { return { failed: true }; }
  render(): ReactNode {
    if (!this.state.failed) return this.props.children;
    return <div className="screen-callout text-xs" role="alert">
      <span className="min-w-0 flex-1">{t("browser.screen.boundary.failed")}</span>
      <button type="button" className="button" onClick={() => location.reload()}>{t("browser.screen.boundary.reload")}</button>
    </div>;
  }
}

import { Component, type ReactNode } from "react";
import { t } from "../locales/use-locale.js";

/** One message that fails to draw falls back to its plain text instead of taking the chat down. */
export class MessageBoundary extends Component<{ text: string; children: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() { return { failed: true }; }
  render() {
    if (!this.state.failed) return this.props.children;
    return <div className="crew-msg">
      <pre className="crew-raw">{this.props.text}</pre>
      <p className="mt-1 text-[12px] text-muted">{t("chatui.message.fallback")}</p>
    </div>;
  }
}

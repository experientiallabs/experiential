import { Component, type ReactNode } from "react";

/** Keeps a failing Screen tab from taking the window down: one line and Reload. */
export class ScreenBoundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError(): { failed: boolean } { return { failed: true }; }
  render(): ReactNode {
    if (!this.state.failed) return this.props.children;
    return <div className="screen-callout text-xs" role="alert">
      <span className="min-w-0 flex-1">This screen couldn't load.</span>
      <button type="button" className="button" onClick={() => location.reload()}>Reload</button>
    </div>;
  }
}

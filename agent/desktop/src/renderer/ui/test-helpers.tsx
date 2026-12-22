// Test-only helpers for the ui layer's happy-dom tests; never imported by app code.
import { act, type ReactNode } from "react";
import { createRoot, type Root } from "react-dom/client";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

/** Mounts `node` into a fresh container in the document and returns it with an unmount. */
export function mount(node: ReactNode): { container: HTMLElement; root: Root; rerender(next: ReactNode): void; unmount(): void } {
  const container = document.createElement("div");
  document.body.append(container);
  const root = createRoot(container);
  act(() => root.render(node));
  return {
    container, root,
    rerender: (next) => act(() => root.render(next)),
    unmount: () => { act(() => root.unmount()); container.remove(); },
  };
}

/** Dispatches a keydown on `target` (or the focused element) inside act. */
export function press(key: string, target: Element | null = document.activeElement): void {
  act(() => { target?.dispatchEvent(new KeyboardEvent("keydown", { key, bubbles: true, cancelable: true })); });
}

export function click(target: Element | null | undefined): void {
  act(() => { (target as HTMLElement | null | undefined)?.click(); });
}

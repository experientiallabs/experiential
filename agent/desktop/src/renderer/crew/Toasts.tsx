import { useCallback, useEffect, useRef, useState } from "react";
import { X } from "lucide-react";
import { CREW_UNDO_MS } from "../../shared.js";
import { useT } from "./locales/use-locale.js";

export interface Toast { id: number; text: string; undo?: () => void | Promise<unknown>; key?: string }

/** Short notices at the bottom of the window; each closes itself after the undo window. */
export function useToasts(): { toasts: Toast[]; push(text: string, undo?: Toast["undo"], key?: string): void; dismiss(id: number): void; dismissKey(key: string): void } {
  const [toasts, setToasts] = useState<Toast[]>([]);
  const next = useRef(1);
  const timers = useRef(new Map<number, ReturnType<typeof setTimeout>>());
  const dismiss = useCallback((id: number) => {
    clearTimeout(timers.current.get(id));
    timers.current.delete(id);
    setToasts((current) => current.filter((toast) => toast.id !== id));
  }, []);
  /** Removes the toast of a key (a feature's own notice), leaving every other toast; its timer finds nothing later. */
  const dismissKey = useCallback((key: string) => {
    setToasts((current) => current.filter((toast) => toast.key !== key));
  }, []);
  const push = useCallback((text: string, undo?: Toast["undo"], key?: string) => {
    const id = next.current++;
    // At most three at once; the oldest goes first.
    setToasts((current) => [...current.filter((toast) => !key || toast.key !== key).slice(-2), { id, text, ...(undo ? { undo } : {}), ...(key ? { key } : {}) }]);
    timers.current.set(id, setTimeout(() => dismiss(id), CREW_UNDO_MS));
  }, [dismiss]);
  useEffect(() => () => { for (const timer of timers.current.values()) clearTimeout(timer); }, []);
  return { toasts, push, dismiss, dismissKey };
}

export function Toasts({ toasts, dismiss }: { toasts: Toast[]; dismiss(id: number): void }) {
  const t = useT();
  if (!toasts.length) return null;
  return <div className="crew-toasts" aria-live="polite">
    {toasts.map((toast) => <div key={toast.id} role="status" className="crew-toast">
      <span className="min-w-0 flex-1 truncate">{toast.text}</span>
      {toast.undo && <button type="button" className="crew-toast-undo" onClick={() => { dismiss(toast.id); void toast.undo!(); }}>{t("shellui.toast.undo")}</button>}
      <button type="button" className="icon-button" aria-label={t("shellui.toast.dismiss")} onClick={() => dismiss(toast.id)}><X size={14} /></button>
    </div>)}
  </div>;
}

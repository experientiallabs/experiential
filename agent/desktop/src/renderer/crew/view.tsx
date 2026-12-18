import { createContext, useContext, useEffect, useRef } from "react";
import type { CrewBot, CrewChannel, DesktopEvent } from "../../shared.js";
import type { CrewView } from "./slots/types.js";

export const CrewViewContext = createContext<CrewView | null>(null);

/** The Crew window's state and actions, for slot entries and feature components. */
export function useCrewView(): CrewView {
  const view = useContext(CrewViewContext);
  if (!view) throw new Error("useCrewView is available inside the Crew window.");
  return view;
}

/** A Crew feature's host actions, typed by the feature's API interface (see `defineCrewFeature`). */
export function crewFeature<Api extends object>(feature: string): Api {
  return new Proxy({}, {
    get: (_target, name) => typeof name === "string" ? (...args: unknown[]) => window.desktop.crew.invoke(feature, name, ...args) : undefined,
  }) as Api;
}

/** Calls `listener` for each event a feature's host module emits (`ctx.emit(name, payload)`). */
export function useCrewFeatureEvent(feature: string, name: string, listener: (payload: unknown) => void): void {
  const current = useRef(listener);
  current.current = listener;
  useEffect(() => window.desktop.onEvent((event: DesktopEvent) => {
    if (event.type === "crew-feature" && event.feature === feature && event.name === name) current.current(event.payload);
  }), [feature, name]);
}

/** A feature's data on a bot or channel (`extensions[feature]`), or undefined. */
export function extensionOf<T>(record: CrewBot | CrewChannel | undefined, feature: string): T | undefined {
  return record?.extensions[feature] as T | undefined;
}

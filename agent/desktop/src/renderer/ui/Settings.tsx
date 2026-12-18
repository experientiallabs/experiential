import { useId, type ReactNode } from "react";

/**
 * A titled group of settings rows, as in the settings sheet: a 13/600 heading, then rows split by
 * hairlines with no box around them. `description` is one muted line under the heading, if any.
 */
export function SettingsSection({ title, description, children }: { title?: string; description?: ReactNode; children: ReactNode }) {
  return <section className="settings-group" aria-label={title}>
    {title && <h4>{title}</h4>}
    {description && <p className="ui-settings-description">{description}</p>}
    <div className="settings-card">{children}</div>
  </section>;
}

/**
 * One setting: what it is on the left (13/500 title, optional 12px muted line), its control on the
 * right. The control is named by the title through `aria-labelledby` when it is given `controlId`
 * (a Switch, Select or input). `stack` puts a wide control (a text area, a list) under the copy.
 */
export function SettingsRow({ title, description, children, controlId, stack = false }: {
  title: ReactNode; description?: ReactNode; children?: ReactNode; controlId?: string; stack?: boolean;
}) {
  const titleId = useId();
  return <div className={stack ? "settings-row settings-row-stack" : "settings-row"}>
    <div className="settings-row-copy">
      {controlId
        ? <label className="settings-row-title" id={titleId} htmlFor={controlId}>{title}</label>
        : <div className="settings-row-title" id={titleId}>{title}</div>}
      {description && <p>{description}</p>}
    </div>
    {children && <div className={stack ? "ui-settings-stacked" : "settings-row-control"}>{children}</div>}
  </div>;
}

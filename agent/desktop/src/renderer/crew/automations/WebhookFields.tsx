/** The webhook part of the automation editor: event types, the fields a body must carry (up to ten), and the waiting limit. */
import { X } from "lucide-react";
import { MAX_PAYLOAD_FILTERS, type PayloadFilter, type WebhookSettings } from "../../../main/crew/automations/types.js";
import { IconButton } from "../../ui/index.js";
import { useT } from "../locales/use-locale.js";
import { Field, fieldClass, LinkButton } from "./ui.js";

export interface WebhookForm { eventTypes: string; filters: PayloadFilter[]; maxPending: number }

export const webhookForm = (hook: WebhookSettings | undefined): WebhookForm =>
  ({ eventTypes: hook?.eventTypes.join(", ") ?? "", filters: hook?.payloadFilters?.map((filter) => ({ ...filter })) ?? [], maxPending: hook?.maxPending ?? 5 });

/** The draft's webhook: rows with no path are left out. */
export const webhookDraft = (form: WebhookForm) => ({
  eventTypes: form.eventTypes.split(",").map((entry) => entry.trim()).filter(Boolean),
  payloadFilters: form.filters.filter((filter) => filter.path.trim()).map((filter) => ({ path: filter.path.trim(), equals: filter.equals })),
  maxPending: form.maxPending,
});

export function WebhookFields({ value, onChange }: { value: WebhookForm; onChange: (value: WebhookForm) => void }) {
  const t = useT();
  const filters = value.filters.length ? value.filters : [{ path: "", equals: "" }];
  const setFilter = (index: number, change: Partial<PayloadFilter>) => onChange({ ...value, filters: filters.map((filter, at) => at === index ? { ...filter, ...change } : filter) });
  return <>
    <Field label={t("automations.editor.eventTypes")} hint={t("automations.editor.eventTypesHint")}>
      <input className={fieldClass} value={value.eventTypes} onChange={(event) => onChange({ ...value, eventTypes: event.target.value })} placeholder={t("automations.editor.eventTypesPlaceholder")} /></Field>
    <div className="flex flex-col gap-2">
      {filters.map((filter, index) => <div key={index} className="flex items-end gap-3">
        <Field label={index ? t("automations.editor.andAt") : t("automations.editor.bodyAt")}><input className={`${fieldClass} font-mono text-[12px]`} value={filter.path}
          aria-label={t("automations.editor.fieldPath", { n: index + 1 })} onChange={(event) => setFilter(index, { path: event.target.value })} placeholder={t("automations.editor.bodyAtPlaceholder")} /></Field>
        <Field label={t("automations.editor.equals")}><input className={fieldClass} value={filter.equals} disabled={!filter.path.trim()}
          aria-label={t("automations.editor.fieldValue", { n: index + 1 })} onChange={(event) => setFilter(index, { equals: event.target.value })} placeholder={t("automations.editor.equalsPlaceholder")} /></Field>
        <IconButton className="mb-0.5" label={t("automations.editor.removeField", { n: index + 1 })} icon={<X size={14} />} disabled={filters.length === 1 && !filter.path}
          onClick={() => onChange({ ...value, filters: filters.filter((_, at) => at !== index) })} />
      </div>)}
      {filters.length < MAX_PAYLOAD_FILTERS && filters.at(-1)?.path.trim() && <span><LinkButton tone="accent" onClick={() => onChange({ ...value, filters: [...filters, { path: "", equals: "" }] })}>{t("automations.editor.addField")}</LinkButton></span>}
    </div>
    <div className="flex flex-wrap gap-3">
      <Field className="max-w-[180px]" label={t("automations.editor.mostWaiting")}><input type="number" className={fieldClass} min={1} max={20} value={value.maxPending} onChange={(event) => onChange({ ...value, maxPending: Number(event.target.value) })} /></Field>
    </div>
  </>;
}

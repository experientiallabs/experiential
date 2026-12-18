import { useModelName } from "../components/ModelPicker.js";

/**
 * A model as people know it: the catalog display name an alias resolves to (through the ModelNames
 * context the app provides), never the bare alias. Where the alias itself matters (the model picker,
 * a bot's model setting) pass `showAlias` to add it as a small muted note; the alias is always in the tooltip.
 */
export function ModelName({ id, showAlias = false, className }: { id: string; showAlias?: boolean; className?: string }) {
  const name = useModelName()(id);
  const aliased = name !== id;
  return <span className={["ui-model-name", className].filter(Boolean).join(" ")} title={aliased ? id : undefined}>
    <span className="ui-model-label">{name}</span>
    {showAlias && aliased && <small className="ui-model-alias">{id}</small>}
  </span>;
}

"""Map grouped Analyze TOML and command overrides to a single typed policy."""

import tomllib
from pathlib import Path
from typing import overload

from pydantic import ValidationError

from exp.build.analyze.contracts import AnalysisPolicy, AnalyzeInput
from exp.common.core.artifacts import JsonObject

_SECTIONS = {
    "tools": {
        "model": "embedding_model",
        "clustering": "tool_clustering",
        "similarity": "tool_similarity",
        "min_neighbors": "min_neighbors",
    },
    "families": {
        "clustering": "family_clustering",
        "similarity": "family_similarity",
        "min_neighbors": "family_min_neighbors",
        "min_size": "min_family_size",
        "min_observations": "min_observations",
    },
    "state": {
        "vocabulary": "state_vocabulary",
        "enabled": "state_enabled",
        "depth": "state_depth",
        "route_threshold": "state_route_threshold",
        "threshold": "state_threshold",
        "ambiguity": "state_ambiguity",
        "weight": "state_weight",
        "strict": "strict_state",
        "max_contradictions": "max_state_contradictions",
    },
    "errors": {
        "vocabulary": "error_vocabulary",
        "mode": "errors",
        "ambiguity": "error_ambiguity",
    },
}


def _flatten(document: JsonObject, config_path: Path | None) -> JsonObject:
    """Accept only documented sections, keeping unknown field names out of diagnostics."""
    if document.keys() - {"max_usd", "decision_model", "gateway", *_SECTIONS}:
        raise ValueError(
            "Invalid analysis settings. Use [tools], [families], [state], [errors], "
            "[gateway] and top-level decision_model and max_usd."
        )
    values = {
        key: document[key] for key in ("max_usd", "decision_model", "gateway") if key in document
    }
    for section, names in _SECTIONS.items():
        table = document.get(section, {})
        if not isinstance(table, dict) or table.keys() - names.keys():
            raise ValueError(f"Invalid analysis settings in [{section}]. Use {', '.join(names)}.")
        values.update({names[k]: v for k, v in table.items()})
    for key in ("state_vocabulary", "error_vocabulary"):
        value = values.get(key)
        if config_path and isinstance(value, str):
            values[key] = str(config_path.parent / value)
    return values


def _merge(values: JsonObject, overrides: JsonObject) -> None:
    """Switch mutually exclusive controls only when replacing a lower priority layer."""
    if overrides.get("errors") in ("off", "local"):
        values.pop("error_ambiguity", None)
    if overrides.get("state_enabled") is False:
        for field in _SECTIONS["state"].values():
            values.pop(field, None)
    if overrides.get("state_depth") == 1:
        values.pop("state_route_threshold", None)
    if "state_threshold" in overrides:
        values.pop("state_ambiguity", None)
        values.pop("max_state_contradictions", None)
    if "state_ambiguity" in overrides:
        values.pop("state_threshold", None)
        values.pop("strict_state", None)
    if overrides.get("strict_state"):
        values.pop("state_weight", None)
        values.pop("state_ambiguity", None)
        values.pop("max_state_contradictions", None)
    if "state_weight" in overrides:
        values.pop("strict_state", None)
    values.update(overrides)


@overload
def analysis_settings(
    document: JsonObject, overrides: JsonObject, *, config_path: Path | None = None
) -> AnalyzeInput: ...


@overload
def analysis_settings(
    document: JsonObject,
    overrides: JsonObject,
    *,
    saved: AnalysisPolicy,
    config_path: Path | None = None,
) -> AnalysisPolicy: ...


def analysis_settings(
    document: JsonObject,
    overrides: JsonObject,
    *,
    saved: AnalysisPolicy | None = None,
    config_path: Path | None = None,
) -> AnalysisPolicy:
    """Apply checkpoint defaults, then TOML and explicit flags, before domain validation."""
    values: JsonObject = saved.model_dump(mode="json") if saved else {}
    configured = _flatten(document, config_path)
    if saved and any(
        key in configured or overrides.get(key) is not None
        for key in ("state_vocabulary", "error_vocabulary")
    ):
        raise ValueError("Offline reuse keeps the saved questions. Omit vocabulary overrides.")
    _merge(values, configured)
    _merge(values, {k: v for k, v in overrides.items() if v is not None})
    if saved and values.keys() & {"state_depth", "state_route_threshold"}:
        raise ValueError(
            "Offline reuse keeps the recorded state routes. Omit depth and route_threshold."
        )
    if saved and values.keys() & {"embedding_model", "gateway"}:
        raise ValueError("Offline reuse keeps saved model pins. Omit gateway and model overrides.")
    if values.get("state_weight") == "pooled":
        if values.get("strict_state"):
            raise ValueError("Choose either pooled or strict state grouping.")
        values.pop("state_weight")
    if values.get("max_state_contradictions") == "none":
        values.pop("max_state_contradictions")
    if "state_threshold" in values and "state_ambiguity" in values:
        raise ValueError("Choose a binary state threshold or a ternary ambiguity band.")
    try:
        if saved:
            # A spend cap applies only to live collection. Preserve the saved alias.
            values.pop("max_usd", None)
            return AnalysisPolicy.model_validate(values)
        return AnalyzeInput.model_validate(values)
    except ValidationError as exc:
        detail = exc.errors(include_input=False, include_context=False, include_url=False)[0]
        loc = detail["loc"]
        field = loc[0] if loc and loc[0] in AnalyzeInput.model_fields else "analysis settings"
        raise ValueError(
            f"Invalid {field}. {detail['msg']}. See exp build analyze --help."
        ) from None


def read_analysis_config(path: Path | None) -> JsonObject:
    """Read the standalone settings file without including its contents in errors."""
    try:
        return tomllib.loads(path.read_text(encoding="utf-8")) if path else {}
    except (OSError, ValueError):
        raise ValueError(
            "Cannot read analysis configuration. Check the TOML file and permissions."
        ) from None

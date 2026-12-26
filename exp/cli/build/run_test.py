"""Check the default paid path through every stage with controlled gateway responses."""

import json
from collections.abc import Mapping
from pathlib import Path
from unittest.mock import Mock

import pytest
import tomli_w
from typer.testing import CliRunner

from exp.build.analyze.tests.support import KEY_ENV, FixtureGateway, state_input, tool
from exp.build.base.contracts import DEFAULT_CHAT_MODEL
from exp.build.ground.world.compiler_test import response as world_response
from exp.build.prepare.service_test import conversation
from exp.build.sample.authoring.batch_test import response as task_response
from exp.build.sample.authoring.contracts_test import proposal
from exp.cli.app import app
from exp.common.core.artifacts import JsonObject
from exp.runtime.models import gateway
from exp.runtime.transport.contracts import JsonHttpResponse


class _BuildGateway(FixtureGateway):
    """Serve the full default workflow while checking each outbound model selection."""

    def post(
        self, url: str, *, headers: Mapping[str, str], payload: JsonObject, timeout_seconds: float
    ) -> JsonHttpResponse:
        """Verify the alias, distinguish authoring from compilation and reject replay calls."""
        if url.endswith("/embeddings"):
            assert payload["model"] == "text-embedding-3-small"
            return super().post(
                url, headers=headers, payload=payload, timeout_seconds=timeout_seconds
            )
        if url.endswith("/systemone"):
            assert payload["model"] == "clef"
            questions = payload["questions"]
            assert isinstance(questions, dict)
            self.history.append("errors" if "STATUS_APPLIES" in questions else "state")
            return JsonHttpResponse(
                200,
                {
                    "model": "clef",
                    "answers": {key: {"type": "noul", "noul": 0.9} for key in questions},
                    "usage": {"input_tokens": 100, "output_tokens": 10},
                },
            )
        assert url.endswith("/chat/completions") and payload["model"] == DEFAULT_CHAT_MODEL
        if "json_schema" in str(payload.get("response_format")):
            assert payload["reasoning_effort"] == "high"
            assert payload["max_completion_tokens"] == 8192
            self.history.append("author")
            decision = proposal()
            assert decision.task
            decision.task.initialization["P1"] = decision.task.bindings[0]
            return task_response(decision)
        self.history.append("compile")
        assert payload["reasoning_effort"] == "low" and "temperature" not in payload
        assert self.history.count("compile") <= 2
        return world_response(revised=self.history.count("compile") == 2)


def test_default_build_generates_runnable_tasks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Leave model choices and stage switches unset from raw traces to a verified export."""
    traces = tmp_path / "orders.jsonl"
    rows = []
    for number in range(6):
        row = conversation(str(number))
        messages = row["messages"]
        assert isinstance(messages, list)
        messages[0] = {"role": "user", "content": f"Inspect order {number}"}
        row["tools"] = [tool()]
        rows.append(json.dumps(row))
    traces.write_text("\n".join(rows) + "\n")
    pins = state_input().gateway.model_dump(mode="json")
    config = tmp_path / "build.toml"
    config.write_text(
        tomli_w.dumps(
            {
                "analyze": {"gateway": pins},
                "ground": {"gateway": pins},
                "sample": {"gateway": pins},
            }
        )
    )
    transport = _BuildGateway()
    monkeypatch.setattr(gateway, "HttpxJsonTransport", Mock(return_value=transport))
    monkeypatch.setenv(KEY_ENV, "fixture")
    dest = tmp_path / "dataset"
    args = [
        "build",
        "run",
        "orders",
        "--root",
        str(tmp_path / "root"),
        "--config",
        str(config),
        "--traces",
        str(traces),
        "--source",
        "chat-json",
        "--out",
        str(dest),
    ]
    runner = CliRunner()
    valid = config.read_text()
    config.write_text("[sample]\nauthoring = false\n")
    blocked = runner.invoke(app, [*args, "--yes"])
    assert blocked.exit_code and "authored tasks" in blocked.output
    assert not transport.history and not (tmp_path / "root").exists()
    config.write_text(valid)
    preview = runner.invoke(app, [*args, "--dry-run"])
    assert preview.exit_code == 0 and not transport.history, preview.output
    built = runner.invoke(app, [*args, "--yes"])
    assert built.exit_code == 0, (built.output, repr(built.exception), transport.history)
    assert transport.history.count("embed") == 1
    assert transport.history.count("state") == 18
    assert transport.history.count("errors") == 6
    assert transport.history[-3:] == ["compile", "compile", "author"]
    (task,) = dest.glob("tasks/*/tests/task.json")
    data = json.loads(task.read_bytes())
    assert data["simulator_model"] == data["judge_model"] == "deepseek-v4.1-flash-1214"
    assert data["rubric"]["checks"]
    assert "Account access with private session state" in data["system_prompt"]
    assert "The selected order is open." in str(data["initial_state"])
    assert len(list((tmp_path / "root").rglob("transitions.db"))) == 1
    transport.history.clear()
    again = runner.invoke(app, args)
    assert again.exit_code == 0 and not transport.history, again.output

# Tag routing

A tag-rules router policy picks the model for each request from a decision model's answers.
The decision model scores the request before it is dispatched, the first matching rule names a
candidate, and a default covers everything else. It is a project activation like a learned
router policy, so an alias activates it the same way.

Use it when the routing rule is something you can state, such as "cyber work goes to model A,
other coding work to model B". Each rule names an explicit candidate and the policy freezes the selection logic.

## The rules file

```json
{
  "candidates": ["coder", "secure", "generalist"],
  "default": "generalist",
  "classifier": {
    "adapter_id": "task-tags",
    "kind": "decision_model",
    "url": "http://127.0.0.1:30000/systemone",
    "model": "Cloudflare/clef",
    "categories": {
      "coding": {"threshold": 0.7, "questions": {"coding_work": {"instructions": "Is the latest user message asking for coding work?"}}},
      "cyber": {"threshold": 0.8, "questions": {"security_work": {"instructions": "Is the latest user message about computer security?"}}}
    }
  },
  "rules": [
    {"when_all": ["cyber"], "route": "secure"},
    {"when_all": ["coding"], "when_none": ["cyber"], "route": "coder"}
  ]
}
```

- `candidates` are aliases in `ROOT/models.toml`. Each one's model identity is pinned when the
  policy is frozen. An active alias keeps serving the catalog snapshot it was created with; after
  a catalog change to a candidate, freeze the policy again before the next `alias create`, which
  refuses a candidate whose identity changed.
- `classifier` is a `decision_model` document, exactly as a
  [classification guardrail](gateway-classification-guardrails.md) declares one: endpoint,
  model, categories with their questions, aggregate and threshold, window, timeout and cache.
  A category is flagged when its score reaches its threshold. The classifier names no
  credential (`bearer_env` and URL query strings are refused): a frozen policy carries none,
  so point it at a decision-model server that needs no token, such as one on the same host.
- A rule matches when every `when_all` category is flagged and no `when_none` category is.
  Rules apply in order and the first match wins. Every rule must route to a candidate and name
  only the classifier's categories.

## Freeze and activate

```bash
exp config gateway router tags rules.json --project PROJECT
exp config gateway alias create ALIAS --project PROJECT --policy POLICY_ID
```

`router tags` stores the policy in an existing project and prints its ID. The ID covers the
pinned candidates, the classifier, the rules and the default, so freezing the same file against
the same catalog again changes nothing. `alias create` checks the candidates against the catalog
and activates the alias.

## At request time

- The decision model reads its window of the request once, before dispatch. Tag routing is
  serial: the model has to be chosen before it is called.
- The selected candidate's exact model and certified pool serve the request, with
  `route_reason` `tag_router`.
- A selected candidate whose declared capabilities rule out the request (tools, or an output
  token limit below the request) yields to the default, then the first eligible candidate, with
  `fallback_reason` `capability_eligibility`, as in learned routing. The episode then stays on
  the candidate that served it.
- When no rule matches, the default serves with `fallback_reason` `no_rule_matched`. When the
  decision model fails or times out, when 32 classifications are already in flight across the
  gateway, or when the request has no text to classify, the default serves with
  `classifier_unavailable`, `classifier_busy` or `no_classifiable_text`. Routing never fails a
  request; only an expired request deadline does.
- An episode's decision serves its later turns, as in learned routing, so a conversation
  keeps one model while it stays active; an idle episode expires after a day, or
  sooner when many other episodes arrive. A default chosen because the decision model had no
  answer is not kept for the episode, so the next turn asks again. Requests with no episode
  identity are routed one by one. Verdicts are cached by window, so the tool loop that follows
  one user message asks once.
- A request whose deadline runs out while the decision model is answering fails, as in learned
  routing.
- Selection runs on the gateway's callback loop, not in the learned selection lane, and is
  bounded by the classifier timeout and the request deadline.

Tag-rules policies are stored as their own artifact type. Gateway activation verifies
them, and they serve through gateway aliases.

## First-turn routing in an embedded gateway

Use `FirstTurnRouter` when an embedded gateway needs to ask a question once and keep
the answer's destination for later turns. The host resolves a routing alias to a policy
and verifies that its destinations are direct models. Create one router per worker.

```python
from exp.runtime.gateway.first_turn.contracts import RoutingPolicy, RoutingRule
from exp.runtime.gateway.first_turn.pins import MemoryRoutingPins
from exp.runtime.gateway.first_turn.router import FirstTurnRouter

router = FirstTurnRouter(pins=MemoryRoutingPins())
policy = RoutingPolicy(
    default_model="general",
    rules=(RoutingRule(question="Is the user asking for a proof?", model="reasoning"),),
)
```

For each authenticated request, build a `RouteScope` from trusted caller identifiers,
the alias and its immutable policy revision. Change that revision when a question or
destination changes. Pass the canonical request before expanding history. The host
must authorize sending the opening user text to the scorer. Its `score` callback
receives a `DecisionRequest` and a `RequestDeadline` and returns the decision model's
JSON response as bytes.

```python
choice = router.select(policy, request, scope=scope, score=score, deadline=deadline)
snapshot = control_store.authorize_request(
    raw_key=raw_key,
    alias=choice.model,
    request=request,
    deadline_monotonic=deadline.expires_at_monotonic,
)
router.remember_response(scope, request, snapshot.request_id, choice)
```

Authorize the destination on every turn and apply the usual guardrails. The router
asks all questions in one call and selects the first matching rule. A new opening
outside the target audience (`targeted=False`) goes to the default without scoring.
A scorer or storage outage returns a retryable error. If a stored conversation loses
its pin, supply a configured model in `metadata.experiential_previous_model` or start
a new conversation. A live pin always takes precedence over that hint.

`MemoryRoutingPins` serves a single process. Multiple workers need a shared
`RoutingPins` implementation with atomic claims. Disabling conversation storage
still allows a retry with an `Idempotency-Key` to reuse its model. Call
`router.close()` when the worker stops taking requests.

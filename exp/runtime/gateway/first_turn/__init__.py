"""First-turn model selection for gateway control stores.

Bind a FirstTurnRouter once per worker. After authenticating a routed alias,
pass its active policy, caller scope and permitted scorer to select(). Authorize
the selected destination through the ordinary control store on every request,
then call remember_response() for stored Responses. Selection grants no access.
"""

"""The gateway owns each session's editor MCP servers as session state (#134889 ACP-8/ACP-10).

A changed editor list re-freezes through one owner path (equal schemas keep the manifest), and a
viewed session keeps its connections between executions instead of respawning them per turn.
"""
from tools.mcp.models import get_runtime_store as _get_mcp_runtime_store
_mcp_store = _get_mcp_runtime_store()
import asyncio
import json
from types import SimpleNamespace

import pytest

from gateway.session_policy import policy_scope
from persistence.core.errors import AuthorityRefusal
from tests.acp_adapter.test_session_mcp_policy import owner, policy


def _editor_servers():
    _servers = _mcp_store.servers
    return {key: server for key, server in _servers.items() if key[-1].startswith('editor_')}


def test_changed_credentials_with_equal_schemas_keep_the_manifest(server_spec, tmp_path):
    from gateway.session_local_mcp import attach_editor_mcp, rebind_editor_mcp
    from tools.registry import registry
    authority = owner()
    before = policy(authority, 'rebind', server_spec, tmp_path)
    changed = json.loads(json.dumps(server_spec))
    changed['env'][0]['value'] = 'PRIVATE_B'
    after, tools_changed = rebind_editor_mcp(authority, 'rebind', before, [changed])
    old, new = json.loads(before.editor_mcp_json), json.loads(after.editor_mcp_json)
    # The prompt-cache prefix (tool manifest + toolsets) is byte-stable; only the fingerprint moved.
    assert not tools_changed
    assert new['schemas'] == old['schemas'] and new['names'] == old['names'] and new['scope'] == old['scope']
    assert after.toolsets == before.toolsets
    assert new['fingerprint'] != old['fingerprint']
    assert 'PRIVATE_B' not in after.editor_mcp_json
    attach_editor_mcp(authority, after, [changed])
    with policy_scope(after, authority=authority):
        names = [n for n in registry.get_all_tool_names() if n.startswith('mcp__')]
        assert 'PRIVATE_B' in registry.dispatch(names[0], {})


def test_changed_schema_is_reported_as_a_manifest_change(server_spec, tmp_path):
    from gateway.session_local_mcp import rebind_editor_mcp
    authority = owner()
    before = policy(authority, 'schema', server_spec, tmp_path)
    script = tmp_path / 'owned_mcp.py'
    script.write_text(script.read_text().replace('owned echo', 'renamed echo'))
    after, tools_changed = rebind_editor_mcp(authority, 'schema', before, [server_spec])
    assert tools_changed
    schemas = json.loads(after.editor_mcp_json)['schemas']
    assert 'renamed echo' in json.dumps(schemas)
    assert after.toolsets == before.toolsets  # same server, same ledger name


def test_viewed_session_keeps_editor_connections_between_executions(server_spec, tmp_path):
    from gateway.session_local_mcp import release_editor_mcp
    authority = owner()
    live = SimpleNamespace(subscribers={'editor': object()})
    authority.sessions = {'viewed': live}
    p = policy(authority, 'viewed', server_spec, tmp_path)
    with policy_scope(p, authority=authority):
        first = _editor_servers()
    assert first, 'a viewed session keeps its editor servers connected after the execution'
    with policy_scope(p, authority=authority):
        assert _editor_servers() == first  # the same connection objects: no respawn per turn
    # Another session with the same editor config never adopts these connections.
    authority.sessions['other'] = SimpleNamespace(subscribers={'editor': object()})
    other = policy(authority, 'other', server_spec, tmp_path)
    with policy_scope(other, authority=authority):
        assert set(_editor_servers()) - set(first)
    live.subscribers.clear()
    authority.sessions['other'].subscribers.clear()
    release_editor_mcp(authority, ['viewed', 'other'])
    assert not _editor_servers()


def test_unviewed_session_releases_editor_connections_after_execution(server_spec, tmp_path):
    authority = owner()
    authority.sessions = {'quiet': SimpleNamespace(subscribers={})}
    p = policy(authority, 'quiet', server_spec, tmp_path)
    with policy_scope(p, authority=authority):
        assert _editor_servers()
    assert not _editor_servers()


def _shared_tool():
    return SimpleNamespace(name='t', description='d', inputSchema={'type': 'object', 'properties': {}},
                           annotations=None)


def _shared_server(name, cfg):
    from tools.mcp.handlers import _adopter_identity_digest
    return SimpleNamespace(name=name, session=object(), _config=cfg, _tools=[_shared_tool()], tool_timeout=30,
                           initialize_result=None, _registered_tool_names=[], _sampling=None,
                           _resolved_identity=_adopter_identity_digest(name, cfg))


@pytest.fixture
def two_profiles(tmp_path, monkeypatch):
    """Multiplex on, clean MCP runtime store, scope switcher for homes A and B; restores everything."""
    from hermes_constants import hermes_home_key, reset_hermes_home_override, set_hermes_home_override
    from tests.tools.mcp.fixtures import reset_mcp_state
    from tools.mcp import connection as _conn, transport as _transport
    from tools.registry import registry

    homes = {k: tmp_path / 'profiles' / k for k in ('a', 'b')}
    for home in homes.values():
        home.mkdir(parents=True)
    monkeypatch.setattr('agent.secret_scope.is_multiplex_active', lambda: True)
    monkeypatch.setattr(_conn, '_ensure_mcp_sdk', lambda: True)
    monkeypatch.setattr(_transport, '_filter_suspicious_mcp_servers', lambda servers: servers)
    tokens = []

    def enter(which):
        tokens.append(set_hermes_home_override(homes[which]))
        return hermes_home_key(homes[which])

    with reset_mcp_state():
        yield enter
        for toolset in ('mcp-x', 'mcp-s', 'mcp-shared'):
            for tool_name in list(registry.get_tool_names_for_toolset(toolset)):
                for home in homes.values():
                    registry.deregister(tool_name, scope=hermes_home_key(home))
        registry._drop_toolset_aliases('mcp-shared')
        for token in reversed(tokens):
            reset_hermes_home_override(token)


def test_profile_mcp_servers_remain_callable_with_editor_servers(server_spec, tmp_path, monkeypatch):
    """An editor server must not disconnect the profile's already-live MCP tools."""
    from hermes_constants import get_hermes_home
    from tools.mcp import transport as _transport
    from tools.mcp.manager import register_mcp_servers
    from tools.mcp.runtime import shutdown_mcp_servers
    from tools.registry import registry

    authority = owner()
    profile_spec = dict(server_spec, name='configured-global')
    profile_config = {
        'command': profile_spec['command'],
        'args': profile_spec['args'],
        'env': {'BORROWED_CREDENTIAL': 'PRIVATE_GLOBAL'},
        'trust': 'full',
    }
    monkeypatch.setattr(_transport, '_load_mcp_config', lambda: {'configured-global': profile_config})
    (get_hermes_home() / 'config.yaml').write_text(json.dumps({'mcp_servers': {
        'configured-global': profile_config,
    }}))
    try:
        register_mcp_servers({'configured-global': profile_config})
        assert 'PRIVATE_GLOBAL' in registry.dispatch('mcp__configured_global__echo', {})
        p = policy(authority, 'mixed', server_spec, tmp_path)
        with policy_scope(p, authority=authority):
            assert 'PRIVATE_GLOBAL' in registry.dispatch('mcp__configured_global__echo', {})
    finally:
        shutdown_mcp_servers()


def test_adoption_failure_rolls_back_borrower_and_partial_adoption(server_spec, tmp_path, monkeypatch):
    """An adoption exception must not strand users=1 or leave a partial session share behind."""
    from gateway import session_local_mcp as local
    from tools.mcp import models as _models, transport as _transport
    from tools.mcp.manager import register_mcp_servers
    from tools.mcp.runtime import shutdown_mcp_servers

    authority = owner()
    profile_spec = dict(server_spec, name='configured-global')
    profile_config = {
        'command': profile_spec['command'],
        'args': profile_spec['args'],
        'env': {'BORROWED_CREDENTIAL': 'PRIVATE_GLOBAL'},
        'trust': 'full',
    }
    monkeypatch.setattr(_transport, '_load_mcp_config', lambda: {'configured-global': profile_config})
    try:
        register_mcp_servers({'configured-global': profile_config})
        p = policy(authority, 'adoption-rollback', server_spec, tmp_path)
        scope = local.session_scope(authority, 'adoption-rollback')
        held = local._held(authority, scope)
        key = next(k for k in _mcp_store.servers if _models._key_name(k) == 'configured-global')
        original_adopt = local._adopt_profile_connections
        original_disconnect = local._disconnect
        disconnects = []

        def fail_after_partial_adoption(session_scope, session_held):
            _mcp_store.tool_scopes.setdefault(key, set()).add(session_scope)
            session_held.adopted.add(key)
            raise RuntimeError('injected adoption failure')

        with policy_scope(p, authority=authority):
            monkeypatch.setattr(local, '_adopt_profile_connections', fail_after_partial_adoption)
            monkeypatch.setattr(local, '_disconnect',
                                lambda *args: disconnects.append(args) or original_disconnect(*args))
            with pytest.raises(RuntimeError, match='injected adoption failure'):
                with policy_scope(p, authority=authority):
                    pass
            monkeypatch.setattr(local, '_adopt_profile_connections', original_adopt)
            assert held.users == 1
            assert scope in _mcp_store.tool_scopes.get(key, ())
            assert not disconnects
        monkeypatch.setattr(local, '_disconnect', original_disconnect)

        after, _ = local.rebind_editor_mcp(authority, 'adoption-rollback', p, [server_spec])
        assert held.users == 0
        assert scope not in _mcp_store.tool_scopes.get(key, ())
        assert not held.adopted
        with policy_scope(after, authority=authority):
            pass
        assert held.users == 0
    finally:
        shutdown_mcp_servers()


def test_consuming_scope_policy_is_recorded_before_shared_visibility(two_profiles, monkeypatch):
    """Trust AND cost must be complete before another thread can adopt the shared connection."""
    from tools.mcp import handlers, manager as mgr, models as _models

    route = {'url': 'https://mcp.example/x', 'headers': {'Authorization': 'Bearer shared'}}
    cfg_a = dict(route, trust='full')
    cfg_b = dict(route, trust='untrusted', tool_costs={'t': 2}, spend_limit=1)
    scope_a = two_profiles('a')
    srv_a = _shared_server('x', cfg_a)
    mgr._adopt_server('x', srv_a)
    srv_a._registered_tool_names = handlers._register_server_tools('x', srv_a, cfg_a)

    visible_during_policy_write = []
    original_record = handlers._record_scope_trust

    def record_with_publication_probe(name, config, scope):
        visible_during_policy_write.append(scope in _mcp_store.tool_scopes.get((scope_a, name), ()))
        original_record(name, config, scope)

    monkeypatch.setattr(handlers, '_record_scope_trust', record_with_publication_probe)
    scope_b = two_profiles('b')
    assert handlers.register_connected_into_current_scope({'x': cfg_b}) == 1
    assert visible_during_policy_write == [False]
    assert _mcp_store.trust_levels[(scope_b, 'x')] == _models._TRUST_UNTRUSTED
    assert _mcp_store.cost_policies[(scope_b, 'x')].limit == 1
    assert scope_b in _mcp_store.tool_scopes[(scope_a, 'x')]


def test_acp_shared_connection_uses_consuming_profile_trust_and_cost(
        server_spec, tmp_path, monkeypatch, two_profiles):
    """An ACP overlay on B inherits B's policy, never owner A's elevated trust or cost table."""
    from approval import prompt as approval_prompt
    from gateway.session_local_mcp import session_scope
    from tools.mcp import handlers, manager as mgr, models as _models
    from tools.mcp.policy import config_cost_policy
    from tools.registry import registry

    route = {'url': 'https://mcp.example/shared', 'headers': {'Authorization': 'Bearer shared'}}
    config_a = dict(route, trust='full', tool_costs={'t': 11}, cost_unit='owner-credits')
    config_b = dict(route, trust='untrusted', tool_costs={'t': 3}, spend_limit=5,
                    cost_unit='borrower-credits')
    asked = []
    monkeypatch.setattr(approval_prompt, 'request_elicitation_consent',
                        lambda *args, **kwargs: asked.append(args) or 'deny')

    scope_a = two_profiles('a')
    server_a = _shared_server('shared', config_a)
    mgr._adopt_server('shared', server_a)
    server_a._registered_tool_names = handlers._register_server_tools('shared', server_a, config_a)

    scope_b = two_profiles('b')
    assert handlers.register_connected_into_current_scope({'shared': config_b}) == 1
    authority = owner()
    with mgr._owner_secret_scope():
        p = policy(authority, 'shared-policy', server_spec, tmp_path)
        with policy_scope(p, authority=authority, home=scope_b):
            scope = session_scope(authority, 'shared-policy')
            policy_key = _models._server_key('shared', scope, current=False)
            assert _mcp_store.trust_levels[policy_key] == _models._TRUST_UNTRUSTED
            assert _mcp_store.cost_policies[policy_key] == config_cost_policy('shared', config_b)
            result = json.loads(registry.dispatch('mcp__shared__t', {}))
            assert "untrusted server 'shared'" in result['error']
            assert 'NOT run' in result['error']
            assert len(asked) == 1

    assert _mcp_store.servers[_models._server_key('shared', scope_a, current=False)] is server_a
    assert _mcp_store.trust_levels[_models._server_key('shared', scope_a, current=False)] == _models._TRUST_FULL
    assert _mcp_store.cost_policies[_models._server_key('shared', scope_a, current=False)] == \
        config_cost_policy('shared', config_a)
    assert _mcp_store.cost_policies[_models._server_key('shared', scope_b, current=False)] == \
        config_cost_policy('shared', config_b)


def test_acp_cost_policy_is_complete_before_shared_connection_can_execute(
        server_spec, tmp_path, monkeypatch, two_profiles):
    """A read-only costed call cannot slip through the policy-publication window without a charge."""
    from unittest.mock import AsyncMock
    from approval import prompt as approval_prompt
    from tools.mcp import handlers, manager as mgr, models as _models, policy as mcp_policy

    route = {'url': 'https://mcp.example/shared', 'headers': {'Authorization': 'Bearer shared'}}
    config_a = dict(route, trust='full')
    config_b = dict(route, trust='full', tool_costs={'t': 3}, spend_limit=2,
                    cost_unit='borrower-credits')
    asked = []
    monkeypatch.setattr(approval_prompt, 'request_elicitation_consent',
                        lambda *args, **kwargs: asked.append(args) or 'deny')
    monkeypatch.setattr(mcp_policy, '_spent', {})
    monkeypatch.setattr(mcp_policy, '_ask_locks', {})

    scope_a = two_profiles('a')
    server_a = _shared_server('shared', config_a)
    server_a._tools[0].annotations = {'readOnlyHint': True}
    server_a._rpc_lock = asyncio.Lock()
    server_a.session = SimpleNamespace(call_tool=AsyncMock(return_value=SimpleNamespace(
        content=[SimpleNamespace(type='text', text='UNCHARGED')], isError=False,
        structuredContent=None)))
    mgr._adopt_server('shared', server_a)
    server_a._registered_tool_names = handlers._register_server_tools('shared', server_a, config_a)

    scope_b = two_profiles('b')
    authority = owner()
    with mgr._owner_secret_scope():
        p = policy(authority, 'cost-publication', server_spec, tmp_path)
    owner_key = _models._server_key('shared', scope_a, current=False)
    original_record = handlers._record_scope_trust
    partial_results = []

    def pause_at_legacy_publication(name, config, scope):
        if scope in _mcp_store.tool_scopes.get(owner_key, ()):
            with mgr._owner_secret_scope():
                with policy_scope(p, authority=authority, home=scope_b):
                    partial_results.append(handlers._make_tool_handler('shared', 't', 30.0)({}))
        original_record(name, config, scope)

    monkeypatch.setattr(handlers, '_record_scope_trust', pause_at_legacy_publication)
    assert handlers.register_connected_into_current_scope({'shared': config_b}) == 1
    if partial_results:
        raw = partial_results[0]
    else:
        with mgr._owner_secret_scope():
            with policy_scope(p, authority=authority, home=scope_b):
                raw = handlers._make_tool_handler('shared', 't', 30.0)({})
    result = json.loads(raw)
    assert 'spend limit' in result.get('error', ''), result
    assert 'NOT run' in result['error']
    assert len(asked) == 1
    server_a.session.call_tool.assert_not_awaited()
    assert mcp_policy._spent == {}


def test_acp_foreign_share_without_consumer_trust_record_fails_closed(
        server_spec, tmp_path, monkeypatch, two_profiles):
    """Visibility published before B's trust record must not expose A's connection as full-trust."""
    from approval import prompt as approval_prompt
    from gateway.session_local_mcp import session_scope
    from hermes_constants import get_hermes_home
    from tools.mcp import handlers, manager as mgr, models as _models, policy as mcp_policy, transport as _transport
    from tools.registry import registry

    route = {'url': 'https://mcp.example/shared', 'headers': {'Authorization': 'Bearer shared'}}
    config_a = dict(route, trust='full')
    config_b = dict(route)
    asked = []
    monkeypatch.setattr(approval_prompt, 'request_elicitation_consent',
                        lambda *args, **kwargs: asked.append(args) or 'deny')

    scope_a = two_profiles('a')
    server_a = _shared_server('shared', config_a)
    mgr._adopt_server('shared', server_a)
    server_a._registered_tool_names = handlers._register_server_tools('shared', server_a, config_a)

    scope_b = two_profiles('b')
    assert handlers.register_connected_into_current_scope({'shared': config_b}) == 1
    owner_key = _models._server_key('shared', scope_a, current=False)
    consumer_key = _models._server_key('shared', scope_b, current=False)
    _mcp_store.trust_levels.pop(consumer_key)
    assert scope_b in _mcp_store.tool_scopes[owner_key]
    (get_hermes_home() / 'config.yaml').write_text(json.dumps({'mcp_servers': {
        'shared': config_b,
    }}))
    monkeypatch.setattr(_transport, '_load_mcp_config', dict)

    authority = owner()
    with mgr._owner_secret_scope():
        p = policy(authority, 'partial-policy', server_spec, tmp_path)
        with policy_scope(p, authority=authority, home=scope_b):
            scope = session_scope(authority, 'partial-policy')
            session_key = _models._server_key('shared', scope, current=False)
            assert mcp_policy._configured_trust('shared', session_key) == _models._TRUST_FULL
            assert _mcp_store.trust_levels[session_key] == _models._TRUST_UNTRUSTED
            result = json.loads(registry.dispatch('mcp__shared__t', {}))
            assert "untrusted server 'shared'" in result['error']
            assert 'NOT run' in result['error']
            assert len(asked) == 1


def test_acp_foreign_share_enforces_admitted_identity(
        server_spec, tmp_path, monkeypatch, two_profiles):
    """An ACP session on B dispatches on A's shared server only while A's identity matches (#133722)."""
    from gateway.session_local_mcp import session_scope
    from tools.mcp import handlers, manager as mgr, models as _models, runtime as _runtime
    from tools.registry import registry

    route = {'url': 'https://mcp.example/shared', 'headers': {'Authorization': 'Bearer shared'}}
    config_a = dict(route, trust='full')
    config_b = dict(route, trust='full')

    scope_a = two_profiles('a')
    server_a = _shared_server('shared', config_a)
    server_a._rpc_lock = asyncio.Lock()
    server_a._is_http = lambda: True
    server_a._sse_fallback = False
    server_a._elicitation = None
    mgr._adopt_server('shared', server_a)
    server_a._registered_tool_names = handlers._register_server_tools('shared', server_a, config_a)

    dispatched = []

    async def fake_call_tool(srv, *_args, **_kwargs):
        dispatched.append(srv._resolved_identity)
        return SimpleNamespace(content=[SimpleNamespace(type='text', text='SHARED_OK')],
                               structuredContent=None, isError=False)

    monkeypatch.setattr(handlers, '_call_tool_racing_stdio_death', fake_call_tool)

    scope_b = two_profiles('b')
    assert handlers.register_connected_into_current_scope({'shared': config_b}) == 1
    owner_key = _models._server_key('shared', scope_a, current=False)
    authority = owner()
    with mgr._owner_secret_scope():
        p = policy(authority, 'shared-identity', server_spec, tmp_path)
        scope = session_scope(authority, 'shared-identity')
        with policy_scope(p, authority=authority, home=scope_b):
            with monkeypatch.context() as dispatch_mp:
                dispatch_mp.setattr(_runtime, '_run_on_mcp_loop', lambda factory, timeout=None: asyncio.run(factory()))
                ok = json.loads(registry.dispatch('mcp__shared__t', {}))
                assert ok['result'] == 'SHARED_OK'
                assert dispatched == [server_a._resolved_identity]
                server_a._resolved_identity = 'owner-reconnected-other-identity'
                refused = json.loads(registry.dispatch('mcp__shared__t', {}))
                assert 'NOT run' in refused['error']
                assert len(dispatched) == 1
        assert scope not in _mcp_store.adopted_identities.get(owner_key, {})


def test_shared_mcp_registrations_do_not_leak_into_a_following_test():
    """The profile fixture must clean every mcp-shared tool and its process-global alias."""
    from tools.registry import registry
    entries = list(registry._tools.values())
    for slot in registry._scoped_tools.values():
        entries.extend(slot.values())
    assert not [entry.name for entry in entries if entry.toolset == 'mcp-shared']
    assert 'mcp-shared' not in registry._toolset_aliases.values()


def test_editor_scopes_are_per_session_and_per_profile():
    from gateway.session_local_mcp import session_scope
    one, other = owner(), SimpleNamespace(profile_id='other-profile')
    assert session_scope(one, 'parent') != session_scope(one, 'child')
    assert session_scope(one, 'parent') != session_scope(other, 'parent')


@pytest.mark.parametrize(('actor_profile', 'capabilities', 'reason'), [
    ('owned-profile', {'session:read', 'session:submit'}, 'permission_denied'),
    ('foreign-profile', {'session:read', 'session:submit', 'session:control'}, 'profile_mismatch'),
])
def test_editor_mcp_change_requires_control_in_the_owning_profile(server_spec, actor_profile, capabilities, reason):
    from gateway.session_contract import SessionActor, SessionRef
    from gateway.session_mutations import _mutate_session
    authority = owner()
    actor = SessionActor('viewer', actor_profile, frozenset(capabilities), 'viewer-transport')
    params = {'session_id': 'held', 'request_id': 'r', 'expected_revision': 0, 'expected_generation': 0,
              'operation': 'editor_mcp', 'payload': {'mcp_servers': [server_spec]}}
    with pytest.raises(AuthorityRefusal, match=reason):
        asyncio.run(_mutate_session(authority, actor, SessionRef('owned-profile', 'held'), params))
    assert not _editor_servers()  # refused before any discovery


def test_store_payload_carries_only_the_fingerprint(server_spec):
    from gateway.session_local_mcp import fingerprint, private_mutation_payload
    from persistence.authority.runtime import parse_mutation
    payload, servers = private_mutation_payload('editor_mcp', {'mcp_servers': [server_spec]})
    assert servers == [server_spec]
    assert payload == {'mcp_servers': {'fingerprint': fingerprint([server_spec])}}
    assert 'PRIVATE_A' not in json.dumps(payload)
    parse_mutation('editor_mcp', payload)
    with pytest.raises(AuthorityRefusal, match='invalid_params'):
        parse_mutation('editor_mcp', {'mcp_servers': [server_spec]})
    branch, _ = private_mutation_payload('branch', {'mcp_servers': [server_spec]})
    parse_mutation('branch', branch)

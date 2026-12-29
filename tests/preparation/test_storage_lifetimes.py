# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Storage snapshots preserve reads across aliased writes and last-use boundaries."""

import operator
import random

import pytest
import torch

from ignition.preparation import compilation


def reference_reads_across_mutations(nodes, keys, mutations):
    """Compute snapshot requirements by scanning live values."""
    positions = {node: index for index, node in enumerate(nodes)}
    last_use = {node: max((positions[user] for user in node.users), default=-1) for node in nodes}
    for node in reversed(nodes):
        if ((isinstance(node.target, torch._ops.OpOverload)
             and node.target.namespace == 'aten' and not node.target._schema.is_mutable)
                or node.target is operator.getitem):
            for operand in node.all_input_nodes:
                last_use[operand] = max(last_use[operand], last_use[node])
    mutations = {node: {keys[operand] for operand in operands}
                 for node, operands in mutations.items() if operands}
    mutable = set().union(*mutations.values()) if mutations else set()
    live, fresh, required = {}, set(), {}
    pure_inputs = {}
    for index, node in enumerate(nodes):
        operands = node.all_input_nodes
        reads = set().union(*(live.get(arg, set()) for arg in operands)) if operands else set()
        reads.update(keys[arg] for arg in operands if keys.get(arg) in mutable)
        if node in mutations:
            for previous, pending in live.items():
                if previous in fresh and last_use[previous] > index and pending & mutations[node]:
                    required.setdefault(previous, []).append(node)
                    pending -= mutations[node]
        live = {value: pending for value, pending in live.items() if pending and last_use[value] > index}
        if (node.op == 'call_function' and isinstance(node.target, torch._ops.OpOverload)
                and node.target.namespace == 'aten'):
            if node in keys:
                if keys[node] not in {keys[arg] for arg in operands if arg in keys}:
                    fresh.add(node)
                live[node] = reads
            elif not node.target._schema.is_mutable:
                pure_inputs[node] = {keys[arg] for arg in operands if arg in keys}
                live[node] = reads
        elif (node.op == 'call_function' and node.target is operator.getitem
              and node.args and node.args[0] in pure_inputs):
            source_keys = pure_inputs[node.args[0]]
            if node in keys:
                if keys[node] not in source_keys:
                    fresh.add(node)
            else:
                pure_inputs[node] = source_keys
            live[node] = reads
        elif node in keys and keys[node] in mutable:
            live[node] = {keys[node]}
    return {node: required[node] for node in nodes if node in required}


def assert_matches_reference(graph, keys, mutations):
    graph.lint()
    nodes = list(graph.nodes)
    expected = reference_reads_across_mutations(nodes, keys, mutations)
    actual = compilation._reads_across_mutations(nodes, keys, mutations)
    assert list(actual.items()) == list(expected.items())
    return actual


def random_storage_graph(seed, size=160):
    rng = random.Random(seed)
    graph = torch.fx.Graph()
    values = [graph.placeholder(f'input_{index}') for index in range(8)]
    keys = {value: index // 2 for index, value in enumerate(values)}
    mutations = {}
    next_key = 4
    for _ in range(size):
        left, right, destination = rng.choices(values, k=3)
        kind = rng.randrange(10)
        if kind == 0:
            node = graph.call_function(torch.ops.aten.sin.default, (left,))
        elif kind == 1:
            node = graph.call_function(torch.ops.aten.add.Tensor, (left, right))
        elif kind == 2:
            node = graph.call_function(torch.ops.aten.view.default, (left, [8]))
            keys[node] = keys[left]
        elif kind == 3:
            node = graph.call_function(torch.ops.aten.copy_.default, (destination, left))
            keys[node] = keys[destination]
            mutations[node] = [destination]
        elif kind == 4:
            node = graph.call_function(torch.ops.aten.add.out, (left, right), {'out': destination})
            keys[node] = keys[destination]
            mutations[node] = [destination]
        elif kind == 5:
            node = graph.call_function(torch.ops.aten._foreach_add_.List, ([left, right], [right, left]))
            mutations[node] = [left, right]
            node = graph.call_function(operator.getitem, (node, 0))
            keys[node] = keys[left]
        elif kind == 6:
            node = graph.call_function(torch.ops.aten.mul.Tensor, (left, right))
        elif kind == 7:
            parts = graph.call_function(torch.ops.aten.split.Tensor, (left, 4))
            node = graph.call_function(operator.getitem, (parts, 0))
            keys[node] = keys[left]
        elif kind == 8:
            result = graph.call_function(torch.ops.aten.topk.default, (left, 4))
            node = graph.call_function(operator.getitem, (result, 0))
        else:
            node = graph.call_function(torch.ops.aten.neg.default, (left,))
        if node not in keys:
            keys[node] = next_key
            next_key += 1
        values.append(node)
    graph.output(tuple(rng.sample(values, 16)))
    return graph, keys, mutations


@pytest.mark.parametrize('seed', range(200))
def test_random_aliases_mutations_and_out_arguments(seed):
    graph, keys, mutations = random_storage_graph(seed)
    assert_matches_reference(graph, keys, mutations)


def test_reads_precede_mutation_and_last_use_expiry():
    graph = torch.fx.Graph()
    source = graph.placeholder('source')
    saved = graph.call_function(torch.ops.aten.sin.default, (source,))
    write = graph.call_function(torch.ops.aten.copy_.default, (source, saved))
    graph.output(source)
    keys = {source: 0, saved: 1, write: 0}
    assert assert_matches_reference(graph, keys, {write: [source]}) == {}


def test_snapshot_tracks_each_disjoint_pending_storage_dependency():
    graph = torch.fx.Graph()
    left, right = graph.placeholder('left'), graph.placeholder('right')
    saved = graph.call_function(torch.ops.aten.add.Tensor, (left, right))
    first = graph.call_function(torch.ops.aten.zero_.default, (left,))
    second = graph.call_function(torch.ops.aten.zero_.default, (right,))
    third = graph.call_function(torch.ops.aten.zero_.default, (left,))
    consumed = graph.call_function(torch.ops.aten.sin.default, (saved,))
    graph.output(consumed)
    keys = {left: 0, right: 1, saved: 2, first: 0, second: 1, third: 0, consumed: 3}
    actual = assert_matches_reference(graph, keys, {first: [left], second: [right], third: [left]})
    assert actual == {saved: [first, second]}


def test_mutation_reads_propagate_before_snapshot_clears():
    graph = torch.fx.Graph()
    source = graph.placeholder('source')
    saved = graph.call_function(torch.ops.aten.sin.default, (source,))
    first = graph.call_function(torch.ops.aten.add_.Tensor, (source, saved))
    derived = graph.call_function(torch.ops.aten.cos.default, (first,))
    second = graph.call_function(torch.ops.aten.zero_.default, (source,))
    graph.output((saved, derived))
    keys = {source: 0, saved: 1, first: 0, derived: 2, second: 0}
    actual = assert_matches_reference(graph, keys, {first: [source], second: [source]})
    assert actual == {saved: [first], derived: [second]}


def test_immutable_dependency_chain_extends_last_use():
    graph = torch.fx.Graph()
    source = graph.placeholder('source')
    first = graph.call_function(torch.ops.aten.sin.default, (source,))
    second = graph.call_function(torch.ops.aten.cos.default, (first,))
    write = graph.call_function(torch.ops.aten.zero_.default, (source,))
    graph.output(second)
    keys = {source: 0, first: 1, second: 2, write: 0}
    actual = assert_matches_reference(graph, keys, {write: [source]})
    assert list(actual) == [first, second]
    assert all(consumers == [write] for consumers in actual.values())


def test_empty_pending_dead_nodes_and_no_mutations():
    graph = torch.fx.Graph()
    source = graph.placeholder('source')
    dead = graph.call_function(torch.ops.aten.sin.default, (source,))
    empty = graph.call_function(torch.ops.aten.ones.default, ([8],))
    graph.output(source)
    assert assert_matches_reference(graph, {source: 0, dead: 1, empty: 2}, {}) == {}


@pytest.mark.parametrize('alias_target', [torch.ops.aten.view.default, torch.ops.aten.slice.Tensor])
def test_snapshot_tracks_alias_storage_and_out_writes(alias_target):
    graph = torch.fx.Graph()
    source = graph.placeholder('source')
    unrelated = graph.placeholder('unrelated')
    args = (source, [8]) if alias_target is torch.ops.aten.view.default else (source, 0, 0, 8)
    alias = graph.call_function(alias_target, args)
    saved = graph.call_function(torch.ops.aten.sin.default, (alias,))
    dead = graph.call_function(torch.ops.aten.cos.default, (alias,))
    other = graph.call_function(torch.ops.aten.neg.default, (unrelated,))
    write = graph.call_function(torch.ops.aten.add.out, (unrelated, unrelated), {'out': source})
    graph.output((saved, other, alias))
    keys = {source: 0, unrelated: 1, alias: 0, saved: 2, dead: 3, other: 4, write: 0}
    assert assert_matches_reference(graph, keys, {write: [source]}) == {saved: [write]}


def test_snapshot_deduplicates_multi_storage_mutations_in_graph_order():
    graph = torch.fx.Graph()
    left, right = graph.placeholder('left'), graph.placeholder('right')
    first = graph.call_function(torch.ops.aten.add.Tensor, (left, right))
    second = graph.call_function(torch.ops.aten.mul.Tensor, (left, right))
    write = graph.call_function(torch.ops.aten._foreach_add_.List, ([left, right], [right, left]))
    later = graph.call_function(torch.ops.aten.zero_.default, (left,))
    graph.output((first, second))
    keys = {left: 0, right: 1, first: 2, second: 3, later: 0}
    actual = assert_matches_reference(graph, keys, {write: [left, right], later: [left]})
    assert list(actual.items()) == [(first, [write]), (second, [write])]


@pytest.mark.parametrize('separate_views', [False, True])
def test_lowered_cpu_snapshots_preserve_reused_scratch(separate_views):
    from ignition.preparation.compilation import _INVOCATIONS, _lower_storage
    from torch.fx.experimental.proxy_tensor import make_fx

    scratch = torch.zeros(8)
    alias = scratch.view(2, 4)[0] if separate_views else scratch

    def forward():
        saved = alias.sin().cos()
        scratch.fill_(2.)
        return saved, alias

    module = make_fx(forward)()
    calls = _lower_storage(module)
    module.recompile()
    token = _INVOCATIONS.set(calls)
    try:
        for initial in (0., 3., -7.):
            scratch.fill_(initial)
            saved, result = module()
            torch.testing.assert_close(saved, torch.full_like(alias, initial).sin().cos())
            torch.testing.assert_close(result, torch.full_like(alias, 2.))
            assert result.data_ptr() == alias.data_ptr()
    finally:
        _INVOCATIONS.reset(token)


_FILL_ADDRESSES = []


@torch.library.custom_op('flare_test_lifetimes::fill', mutates_args=('destination',))
def _fill(destination: torch.Tensor, value: float) -> None:
    _FILL_ADDRESSES.append(destination.data_ptr())
    destination.fill_(value)


@_fill.register_fake
def _fake_fill(destination, value):
    pass


@torch.library.custom_op('flare_test_lifetimes::accumulate', mutates_args=('destination',))
def _accumulate(destination: torch.Tensor, source: torch.Tensor) -> None:
    destination.add_(source)


@_accumulate.register_fake
def _fake_accumulate(destination, source):
    pass


@pytest.mark.parametrize('offset', [0, 16])
def test_lowered_opaque_writes_keep_caller_storage_and_intermediate_values(offset):
    storage = torch.zeros(64)
    source = storage[:8]
    destination = storage[offset:offset + 8]
    output = torch.empty(3, 8)

    def forward():
        first = source + 3
        _fill(destination, 7.)
        second = source + 5
        _fill(destination, 11.)
        output[0].copy_(first)
        output[1].copy_(second)
        output[2].copy_(source)
        return output, destination

    module = torch.fx.experimental.proxy_tensor.make_fx(forward)()
    calls = compilation._lower_storage(module)
    module.recompile()
    token = compilation._INVOCATIONS.set(calls)
    try:
        for initial in (2., -17., 101.):
            _FILL_ADDRESSES.clear()
            storage.fill_(initial)
            output.fill_(float('nan'))
            result, written = module()
            expected = torch.tensor([initial + 3, (7 if offset == 0 else initial) + 5,
                                     11 if offset == 0 else initial]).view(3, 1).expand_as(output)
            torch.testing.assert_close(result, expected, rtol=0, atol=0)
            assert _FILL_ADDRESSES == [destination.data_ptr(), destination.data_ptr()]
            assert result.data_ptr() == output.data_ptr()
            assert written.data_ptr() == destination.data_ptr()
            assert torch.all(destination == 11)
            assert torch.all(storage[offset + 8:] == initial)
            if offset:
                assert torch.all(storage[:offset] == initial)
    finally:
        compilation._INVOCATIONS.reset(token)


@torch.library.custom_op('flare_test_lifetimes::copy_from', mutates_args=('destination',))
def _copy_from(destination: torch.Tensor, source: torch.Tensor) -> None:
    destination.copy_(source)


@_copy_from.register_fake
def _fake_copy_from(destination, source):
    pass


def test_lowered_dtype_views_of_mutated_temporaries_pass_through_their_owner(monkeypatch):
    seed = torch.arange(32.)

    def forward():
        storage = seed + 1
        other = seed * 2
        plain = seed - 1
        _fill(storage[8:16].view(torch.bfloat16).view(4, 4), 5.)
        _copy_from(storage[:8].view(torch.bfloat16), other[8:16].view(torch.bfloat16))
        _fill(plain[4:8], 7.)
        return storage, plain

    expected = forward()
    module = torch.fx.experimental.proxy_tensor.make_fx(forward)()
    calls = compilation._lower_storage(module)
    assert len(calls) == 3
    module.recompile()
    owners = []
    original = compilation._Invocation.run

    def observe(invocation, reads, writes, integers=()):
        owners.append((len(reads), len(writes), [array.numel() for array in (*reads, *writes)]))
        return original(invocation, reads, writes, integers)

    monkeypatch.setattr(compilation._Invocation, 'run', observe)
    token = compilation._INVOCATIONS.set(calls)
    try:
        torch.testing.assert_close(module(), expected, rtol=0, atol=0)
    finally:
        compilation._INVOCATIONS.reset(token)
    # A mutated allocation that is also viewed as bfloat16 is passed whole. The read of a bfloat16 slice
    # and the mutation of a slice that has only one dtype are passed as the slices themselves.
    assert owners == [(0, 1, [32]), (1, 1, [16, 32]), (0, 1, [4])]


def test_lowering_rejects_temporary_owner_that_cannot_be_viewed_as_operand_dtype():
    def forward():
        scratch = torch.zeros(7, dtype=torch.bfloat16)
        _fill(scratch[2:6].view(torch.float32), 1.)

    module = torch.fx.experimental.proxy_tensor.make_fx(forward)()
    with pytest.raises(ValueError, match='cannot view temporary storage-call owner'):
        compilation._lower_storage(module)


@torch.library.custom_op('flare_test_lifetimes::gather_ranks', mutates_args=('output',))
def _gather_ranks(source: torch.Tensor, output: torch.Tensor, world: int) -> None:
    # Rank r contributes the candidates plus r, in rank order across each row.
    columns = source.shape[1]
    for rank in range(world):
        output[:, rank * columns:(rank + 1) * columns].copy_(source + rank)


@_gather_ranks.register_fake
def _fake_gather_ranks(source, output, world):
    pass


@pytest.mark.parametrize(('world', 'rows'), [(3, 1), (3, 512), (3, 1152), (3, 1536), (3, 4096), (2, 1536), (4, 3584)])
def test_compiled_dtype_view_gathers_write_every_slice_in_place(world, rows):
    # The context-parallel indexer gathers each 512-row slice of packed float32 candidates into a
    # float32 buffer through bfloat16 views of both, and merges the whole buffer afterwards.
    from torch._inductor import standalone_compile
    from torch.fx.experimental.proxy_tensor import make_fx

    from ignition import runtime_patches

    runtime_patches.apply()
    seed = torch.randn(rows, 512, 2).to(torch.bfloat16).to(torch.float32)

    def forward(seed):
        candidates = seed.clone()
        gathered = torch.zeros(rows, world * 512, 2)
        for start in range(0, rows, 512):
            end = min(start + 512, rows)
            _gather_ranks(candidates[start:end].view(torch.bfloat16).view(end - start, -1),
                          gathered[start:end].view(torch.bfloat16).view(end - start, -1), world)
        return (gathered,)

    packed = seed.view(torch.bfloat16).view(rows, -1)
    expected = torch.cat([packed + rank for rank in range(world)], 1).view(torch.float32).view(rows, world * 512, 2)
    module = make_fx(forward)(seed)
    calls = compilation._lower_storage(module)
    module.recompile()
    compiled = standalone_compile(module, [seed], dynamic_shapes='from_example_inputs', aot=True,
        options={'config_patches': {'memory_planning': True, 'memory_pool': 'combined', 'compile_threads': 1}})
    token = compilation._INVOCATIONS.set(calls)
    try:
        observed, = compiled(seed)
    finally:
        compilation._INVOCATIONS.reset(token)
    torch.testing.assert_close(observed.view(torch.int32), expected.view(torch.int32), rtol=0, atol=0)


@pytest.mark.parametrize('computed', [False, True])
def test_compiled_mutated_clones_keep_selected_source_offsets(computed):
    from torch._inductor import standalone_compile
    from torch.fx.experimental.proxy_tensor import make_fx

    from ignition import runtime_patches

    runtime_patches.apply()
    source = torch.arange(3 * 8, dtype=torch.float32).reshape(1, 3, 8)
    output = torch.empty_like(source)

    def forward(source, output):
        values = source + 1 if computed else source
        for index in range(3):
            selected = values[:, index].clone()
            _accumulate(selected.view(1, 8), selected.view(1, 8))
            output[:, index].copy_(selected)
        return (output,)

    module = make_fx(forward)(source, output)
    calls = compilation._lower_storage(module)
    assert any(node.target is torch.ops.flare.snapshot.default for node in module.graph.nodes)
    module.recompile()
    compiled = standalone_compile(module, [source, output], dynamic_shapes='from_example_inputs', aot=True,
        options={'config_patches': {'memory_planning': True, 'memory_pool': 'combined', 'compile_threads': 1}})
    token = compilation._INVOCATIONS.set(calls)
    try:
        for step in range(3):
            source.add_(step)
            output.fill_(float('nan'))
            expected = (source + 1 if computed else source) * 2
            (result,) = compiled(source, output)
            torch.testing.assert_close(result, expected, rtol=0, atol=0)
    finally:
        compilation._INVOCATIONS.reset(token)


def test_lower_storage_skips_snapshot_for_single_use_full_temp_and_deferred_copy_clones():
    from torch.fx.experimental.proxy_tensor import make_fx

    def single_use_temp_forward(source):
        temp = source + 1
        cloned = temp.clone()
        _accumulate(cloned.view(1, 8), cloned.view(1, 8))
        return (cloned,)

    def deferred_copy_forward(source, other):
        temp = source[:, 1].clone()
        temp.copy_(other)
        return (temp,)

    source = torch.arange(24, dtype=torch.float32).reshape(1, 3, 8)
    single_module = make_fx(single_use_temp_forward)(source[:, 0].contiguous())
    compilation._lower_storage(single_module)
    assert not any(node.target is torch.ops.flare.snapshot.default for node in single_module.graph.nodes)

    deferred_module = make_fx(deferred_copy_forward)(source, torch.ones((1, 8), dtype=torch.float32))
    compilation._lower_storage(deferred_module)
    assert not any(node.target is torch.ops.flare.snapshot.default for node in deferred_module.graph.nodes)

    def strided_offset_zero_forward(source, output):
        selected = source[:, :, 0].clone()
        _accumulate(selected.view(1, 3), selected.view(1, 3))
        output[:, :, 0].copy_(selected)
        return (output,)

    output = torch.empty_like(source)
    strided_module = make_fx(strided_offset_zero_forward)(source, output)
    compilation._lower_storage(strided_module)
    assert any(node.target is torch.ops.flare.snapshot.default for node in strided_module.graph.nodes)


class _ScalarConstantForward:
    def __init__(self):
        self.source = torch.linspace(-2.0, 2.0, 16, dtype=torch.float32)
        self.output = torch.empty_like(self.source)

    def __call__(self):
        self.output.copy_(self.source * torch.tensor(2.5, dtype=torch.float32))


def test_lower_storage_rewrites_cpu_scalar_lift_fresh_copy_to_scalar_tensor():
    from torch.fx.experimental.proxy_tensor import make_fx

    def forward():
        return torch.tensor(3.5, dtype=torch.float32) + torch.ones(4, dtype=torch.float32)

    module = make_fx(forward)()
    lifted = [node.args[0].target for node in module.graph.nodes
              if node.target is torch.ops.aten.lift_fresh_copy.default]
    assert lifted
    calls = compilation._lower_storage(module)
    module.recompile()
    assert not any(node.target is torch.ops.aten.lift_fresh_copy.default for node in module.graph.nodes)
    assert any(node.target is torch.ops.aten.scalar_tensor.default for node in module.graph.nodes)
    assert all(not hasattr(module, name) for name in lifted)
    token = compilation._INVOCATIONS.set(calls)
    try:
        result = module()
    finally:
        compilation._INVOCATIONS.reset(token)
    torch.testing.assert_close(result, torch.full((4,), 4.5), rtol=0, atol=0)


def test_aot_forward_inlines_zero_dimensional_cpu_tensor_constants():
    from ignition.preparation import aot

    forward = _ScalarConstantForward()
    compiled = aot.aot_forward(forward, options={'compile_threads': 1})
    compiled(forward)
    torch.testing.assert_close(forward.output, forward.source * 2.5, rtol=0, atol=0)


class _LazyViewForward:
    def __init__(self, base):
        self.conjugate = base.conj()
        self.imaginary = self.conjugate.imag

    def __call__(self):
        return self.conjugate + 1, self.conjugate.imag + 1, self.imaginary * 2


def test_aot_forward_preserves_lazy_views_from_worker_metadata():
    from dataclasses import replace
    from ignition.preparation import aot, forward_metadata

    base = torch.tensor([1 + 2j, 3 - 4j])
    forward = _LazyViewForward(base)
    loaded = forward_metadata.loads(forward_metadata.dumps(forward))
    compiled = aot.aot_forward(loaded, options={'compile_threads': 1})
    # Reload the worker's serialized guards for real tensors without relocating the CPU artifact to CUDA.
    compiled = type(compiled)(replace(compiled._artifacts, guard_manager=None))
    expected = (torch.tensor([2 - 2j, 4 + 4j]), torch.tensor([-1., 5.]), torch.tensor([-4., 8.]))
    torch.testing.assert_close(compiled(forward), expected, rtol=0, atol=0)

    # Call the compiled body directly so Dynamo's outer guards cannot mask a storage binding error.
    torch._C._set_conj(forward.conjugate, False)
    with pytest.raises(aot.BindingMismatch):
        compiled.fn(forward)
    for name, plain in (('conjugate', base), ('imaginary', base.imag)):
        changed = _LazyViewForward(base)
        setattr(changed, name, plain)
        with pytest.raises(aot.BindingMismatch):
            compiled.fn(changed)


def test_opaque_storage_call_preserves_lazy_views():
    base = torch.tensor([1 + 2j, 3 - 4j])
    conjugate, imaginary = base.conj(), base.conj().imag
    output, signs = torch.empty_like(base), torch.empty_like(imaginary)

    def forward():
        _copy_from(output, conjugate)
        _copy_from(signs, imaginary)

    module = torch.fx.experimental.proxy_tensor.make_fx(forward)()
    calls = compilation._lower_storage(module)
    module.recompile()
    token = compilation._INVOCATIONS.set(calls)
    try:
        module()
    finally:
        compilation._INVOCATIONS.reset(token)
    torch.testing.assert_close(output, conjugate, rtol=0, atol=0)
    torch.testing.assert_close(signs, imaginary, rtol=0, atol=0)


def test_reads_across_mutations_tracks_multi_output_aten_and_getitem():
    # Split of a fresh tensor extends last_use through operator.getitem so the
    # fresh producer snapshots before the source storage is overwritten.
    graph = torch.fx.Graph()
    source = graph.placeholder('source')
    added = graph.call_function(torch.ops.aten.add.Tensor, (source, 1.0))
    parts = graph.call_function(torch.ops.aten.split.Tensor, (added, 4))
    head = graph.call_function(operator.getitem, (parts, 0))
    write = graph.call_function(torch.ops.aten.zero_.default, (source,))
    out = graph.call_function(torch.ops.aten.mul.Tensor, (head, 2.0))
    graph.output(out)
    keys = {source: 0, added: 1, head: 1, write: 0, out: 2}
    assert assert_matches_reference(graph, keys, {write: [source]}) == {added: [write]}

    # Split directly on mutable storage produces a view that must observe later mutations.
    view_graph = torch.fx.Graph()
    v_source = view_graph.placeholder('source')
    v_parts = view_graph.call_function(torch.ops.aten.split.Tensor, (v_source, 4))
    v_head = view_graph.call_function(operator.getitem, (v_parts, 0))
    v_write = view_graph.call_function(torch.ops.aten.zero_.default, (v_source,))
    v_out = view_graph.call_function(torch.ops.aten.add.Tensor, (v_head, 1.0))
    view_graph.output(v_out)
    v_keys = {v_source: 0, v_head: 0, v_write: 0, v_out: 1}
    assert assert_matches_reference(view_graph, v_keys, {v_write: [v_source]}) == {}

    # Multi-output ops returning fresh tensors snapshot their extracted tensor elements.
    fresh_graph = torch.fx.Graph()
    f_source = fresh_graph.placeholder('source')
    topk = fresh_graph.call_function(torch.ops.aten.topk.default, (f_source, 2))
    values = fresh_graph.call_function(operator.getitem, (topk, 0))
    f_write = fresh_graph.call_function(torch.ops.aten.zero_.default, (f_source,))
    f_out = fresh_graph.call_function(torch.ops.aten.add.Tensor, (values, 1.0))
    fresh_graph.output(f_out)
    f_keys = {f_source: 0, values: 1, f_write: 0, f_out: 2}
    assert assert_matches_reference(fresh_graph, f_keys, {f_write: [f_source]}) == {values: [f_write]}


def test_lower_storage_snapshots_split_and_delayed_multi_output_getitem():
    from torch.fx.experimental.proxy_tensor import make_fx

    buf = torch.arange(8, dtype=torch.float32)
    out = torch.empty(4, dtype=torch.float32)

    def split_forward():
        x = buf + 5.0
        a, b = torch.split(x, 4)
        _fill(buf, 1000.0)
        out.copy_(a + b)
        return out

    split_mod = make_fx(split_forward)()
    compilation._lower_storage(split_mod)
    assert any(node.target is torch.ops.flare.snapshot.default for node in split_mod.graph.nodes)

    scalar_out = torch.empty((), dtype=torch.float32)

    def delayed_getitem_forward():
        result = torch.var_mean(buf)
        _fill(buf, 1000.0)
        scalar_out.copy_(result[1])
        return scalar_out

    delayed_mod = make_fx(delayed_getitem_forward)()
    compilation._lower_storage(delayed_mod)
    assert any(node.target is torch.ops.flare.snapshot.default for node in delayed_mod.graph.nodes)


def test_lower_storage_does_not_defer_copy_past_mutated_temporary():
    from torch.fx.experimental.proxy_tensor import make_fx

    dst = torch.empty(4, dtype=torch.float32)
    dst2 = torch.empty(4, dtype=torch.float32)

    def mutated_empty_temp():
        tmp = torch.empty(4, dtype=torch.float32)
        _fill(tmp, 5.0)
        dst.copy_(tmp * 2.0)
        _fill(tmp, 99.0)
        dst2.copy_(tmp)

    mod = make_fx(mutated_empty_temp)()
    compilation._lower_storage(mod)
    copy_nodes = [node for node in mod.graph.nodes if node.target is torch.ops.aten.copy_.default]
    # Only the final copy (after the last mutation of tmp) may remain deferred.
    assert len(copy_nodes) == 1
    assert copy_nodes[0].args[1].target is torch.ops.aten.empty.memory_format

    source = torch.arange(4, dtype=torch.float32)

    def mutated_computed_temp():
        y = source + 1.0
        dst.copy_(y)
        _fill(y, 99.0)
        dst2.copy_(y)

    mod2 = make_fx(mutated_computed_temp)()
    compilation._lower_storage(mod2)
    copy_nodes2 = [node for node in mod2.graph.nodes if node.target is torch.ops.aten.copy_.default]
    assert len(copy_nodes2) == 1
    assert copy_nodes2[0].args[1].target is torch.ops.aten.add.Tensor


def test_reads_across_mutations_orders_against_all_disjoint_input_mutations():
    # A computed value reading two distinct mutable storages must be ordered before
    # both mutations; clearing all pending keys on the first mutation leaves the
    # second mutation free to reorder ahead of the snapshot.
    graph = torch.fx.Graph()
    buf_a = graph.placeholder('buf_a')
    buf_b = graph.placeholder('buf_b')
    added = graph.call_function(torch.ops.aten.add.Tensor, (buf_a, buf_b))
    write_a = graph.call_function(torch.ops.aten.zero_.default, (buf_a,))
    write_b = graph.call_function(torch.ops.aten.zero_.default, (buf_b,))
    out = graph.call_function(torch.ops.aten.mul.Tensor, (added, 2.0))
    graph.output(out)
    keys = {buf_a: 0, buf_b: 1, added: 2, write_a: 0, write_b: 1, out: 3}
    result = assert_matches_reference(graph, keys, {write_a: [buf_a], write_b: [buf_b]})
    assert result == {added: [write_a, write_b]}


def test_storage_regions_align_per_group_without_exceeding_storage_length():
    from torch.fx.experimental.proxy_tensor import make_fx

    # A 5-byte backing storage with float32 at [0..4) and uint8 at [4..5) must keep
    # the two views disjoint and never round the uint8 tail past storage.nbytes().
    backing = torch.empty(5, dtype=torch.uint8)
    f32_view = backing[:4].view(torch.float32)
    u8_view = backing[4:5]

    def forward():
        return f32_view + 1.0, u8_view + 1

    mod = make_fx(forward)()
    compilation._lower_storage(mod)
    storage_buffers = [buf for name, buf in mod.named_buffers() if name.startswith('_storage_')]
    assert len(storage_buffers) == 2
    assert sorted(buf.nbytes for buf in storage_buffers) == [1, 4]


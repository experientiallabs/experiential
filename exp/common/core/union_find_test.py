"""Tests for the shared lexically stable union-find."""

from __future__ import annotations

from exp.common.core.union_find import UnionFind


def test_union_find_keeps_the_lexically_smallest_root() -> None:
    """Joined identities share the smaller root after path compression."""
    groups = UnionFind(("lineage-b", "lineage-a", "lineage-c"))

    groups.union("lineage-c", "lineage-b")
    groups.union("lineage-b", "lineage-a")

    assert groups.find("lineage-a") == "lineage-a"
    assert groups.find("lineage-b") == "lineage-a"
    assert groups.find("lineage-c") == "lineage-a"


def test_union_find_resolves_a_long_descending_chain_without_recursion() -> None:
    """A parent chain longer than the interpreter recursion limit still resolves."""
    names = [f"lineage-{index:05d}" for index in range(5000)]
    groups = UnionFind(names)

    for newer, older in zip(reversed(names), reversed(names[:-1]), strict=False):
        groups.union(newer, older)

    assert groups.find(names[-1]) == names[0]
    assert groups.find(names[len(names) // 2]) == names[0]
    assert groups._parent[names[-1]] == names[0]
    assert groups.find(names[-1]) == names[0]

"""TEDS (Tree-Edit-Distance-based Similarity) for tables — independent implementation.

Definition (Zhong et al., 2020, "Image-based table recognition"):
    TEDS(Ta, Tb) = 1 - EditDist(Ta, Tb) / max(|Ta|, |Tb|)
with unit insert/delete cost; renaming costs 1 if tags differ, or for two ``td`` nodes 1 if
their colspan/rowspan differ, else the normalized Levenshtein distance of their contents.
TEDS-S ignores cell content.

Tree edit distance: Zhang & Shasha (1989) ordered-tree algorithm. Written from the published
algorithm; no GPL code is used (ADR-0005).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from document_intelligence.evaluation.metrics.text import levenshtein


@dataclass
class Node:
    tag: str
    colspan: int = 1
    rowspan: int = 1
    content: str = ""
    children: list[Node] = field(default_factory=list)


def table_tree(n_rows: int, cells: Sequence[tuple[int, int, int, int, str]]) -> Node:
    """Build table -> tr -> td tree from (row, col, row_span, col_span, text) cells."""
    rows: list[list[tuple[int, int, int, int, str]]] = [[] for _ in range(n_rows)]
    for c in cells:
        if 0 <= c[0] < n_rows:
            rows[c[0]].append(c)
    trs = [Node("tr", children=[Node("td", colspan=cs, rowspan=rs, content=t)
                                for (_, _, rs, cs, t) in sorted(r, key=lambda x: x[1])])
           for r in rows]
    return Node("table", children=trs)


def _postorder(root: Node) -> tuple[list[Node], list[int]]:
    """Nodes in post-order and the index of each node's leftmost leaf descendant."""
    nodes: list[Node] = []
    lml: list[int] = []

    def visit(n: Node) -> int:
        first_leaf = -1
        for ch in n.children:
            leaf = visit(ch)
            if first_leaf < 0:
                first_leaf = leaf
        nodes.append(n)
        idx = len(nodes) - 1
        lml.append(first_leaf if first_leaf >= 0 else idx)
        return lml[idx]

    visit(root)
    return nodes, lml


def tree_edit_distance(a: Node, b: Node, rename: Callable[[Node, Node], float]) -> float:
    an, al = _postorder(a)
    bn, bl = _postorder(b)
    na, nb = len(an), len(bn)

    def keyroots(lml: list[int]) -> list[int]:
        seen: dict[int, int] = {}
        for i in range(len(lml)):
            seen[lml[i]] = i  # highest index with that leftmost leaf
        return sorted(seen.values())

    td = [[0.0] * nb for _ in range(na)]
    for i in keyroots(al):
        for j in keyroots(bl):
            li, lj = al[i], bl[j]
            rows, cols = i - li + 2, j - lj + 2
            fd = [[0.0] * cols for _ in range(rows)]
            for x in range(1, rows):
                fd[x][0] = fd[x - 1][0] + 1
            for y in range(1, cols):
                fd[0][y] = fd[0][y - 1] + 1
            for x in range(1, rows):
                for y in range(1, cols):
                    ii, jj = li + x - 1, lj + y - 1
                    if al[ii] == li and bl[jj] == lj:
                        fd[x][y] = min(fd[x - 1][y] + 1, fd[x][y - 1] + 1,
                                       fd[x - 1][y - 1] + rename(an[ii], bn[jj]))
                        td[ii][jj] = fd[x][y]
                    else:
                        px, py = al[ii] - li, bl[jj] - lj
                        fd[x][y] = min(fd[x - 1][y] + 1, fd[x][y - 1] + 1,
                                       fd[px][py] + td[ii][jj])
    return td[na - 1][nb - 1]


def _rename(structure_only: bool) -> Callable[[Node, Node], float]:
    def cost(x: Node, y: Node) -> float:
        if x.tag != y.tag:
            return 1.0
        if x.tag == "td":
            if x.colspan != y.colspan or x.rowspan != y.rowspan:
                return 1.0
            if structure_only:
                return 0.0
            m = max(len(x.content), len(y.content))
            return levenshtein(x.content, y.content) / m if m else 0.0
        return 0.0
    return cost


def _count(n: Node) -> int:
    return 1 + sum(_count(c) for c in n.children)


def teds(a: Node, b: Node, structure_only: bool = False) -> float:
    d = tree_edit_distance(a, b, _rename(structure_only))
    return 1.0 - d / max(_count(a), _count(b))

"""
Defines the basic types needed for constraints, dependencies, and processes.
"""

import copy
from dataclasses import dataclass, field
from typing import overload, Literal, TypeAlias, TypeVar
from typing_extensions import TypeIs

CombinationType = Literal["and", "or", "chain", "gate"]


"""constraints and dependency types"""

EmptyConstr: TypeAlias = None | Literal[True] | Literal[False] | tuple[()]      # Empty Constraint
Constr: TypeAlias = tuple[Literal["single"], str, dict[str, str] | None]        # Constraint
HConstr: TypeAlias = tuple[Literal["single"], str, tuple[str, ...] | None]      # Hashed Constraint
CombConstr: TypeAlias = tuple[CombinationType, list["Dep"]]                     # Combination Constraint
HCombConstr: TypeAlias = tuple[CombinationType, tuple["HDep", ...]]             # Hashed Combination Constraint
Dep: TypeAlias = Constr | CombConstr | EmptyConstr                              # Dependency
HDep: TypeAlias = HConstr | HCombConstr | EmptyConstr                           # Hashed Dependency
C: TypeAlias = Constr | HConstr
CC: TypeAlias = CombConstr | HCombConstr
D: TypeAlias = Dep | HDep
DT = TypeVar("DT", EmptyConstr, Constr, HConstr, CombConstr, HCombConstr, Dep, HDep)  # Used to denote each dep type (not all), not recommended to be used

def is_emptyconstr(dep: D) -> TypeIs[EmptyConstr]:
    return dep is None or dep is True or dep is False or dep == ()

@overload
def is_constr(dep: Dep) -> TypeIs[Constr]: ...
@overload
def is_constr(dep: HDep) -> TypeIs[HConstr]: ...
def is_constr(dep: D) -> bool:
    return not is_emptyconstr(dep) and dep[0] == "single"

@overload
def is_combconstr(dep: Dep) -> TypeIs[CombConstr]: ...
@overload
def is_combconstr(dep: HDep) -> TypeIs[HCombConstr]: ...
def is_combconstr(dep: D) -> bool:
    return not is_emptyconstr(dep) and dep[0] != "single"

def is_c(dep: D) -> TypeIs[C]:
    return not is_emptyconstr(dep) and dep[0] == "single"

def is_cc(dep: D) -> TypeIs[CC]:
    return not is_emptyconstr(dep) and dep[0] != "single"

@overload
def constr(name: str, args: dict[str, str] | None) -> Constr: ...
@overload
def constr(name: str, args: tuple[str, ...] | None) -> HConstr: ...
def constr(name: str, args: dict[str, str] | tuple[str, ...] | None) -> C:
    return ("single", name, args) if isinstance(args, dict) else ("single", name, args)

@overload
def combconstr(typ: CombinationType, dep_parts: list[Dep]) -> CombConstr: ...
@overload
def combconstr(typ: CombinationType, dep_parts: tuple[HDep, ...]) -> HCombConstr: ...
def combconstr(typ: CombinationType, dep_parts: list[Dep] | tuple[HDep, ...]) -> CC:
    return (typ, dep_parts) if isinstance(dep_parts, list) else (typ, dep_parts)


"""process tree types"""

EmptyAction: TypeAlias = None | tuple[()]                                       # Empty Action
Action: TypeAlias = tuple[Literal["single"], str, dict[str, str] | None]        # Action
CombAction: TypeAlias = tuple[CombinationType, list["Pro"]]                     # Combination Action
Pro: TypeAlias = Action | CombAction | EmptyAction                              # Process

def is_emptyaction(pro: Pro) -> TypeIs[EmptyAction]:
    return pro is None or pro == ()

def is_action(pro: Pro) -> TypeIs[Action]:
    return not is_emptyaction(pro) and pro[0] == "single"

def is_combaction(pro: Pro) -> TypeIs[CombAction]:
    return not is_emptyaction(pro) and pro[0] != "single"


"""dependency and process types"""

# no real distinction between dependency and process structures
def is_dep(dep: Dep | Pro) -> TypeIs[Dep]:
    return True

def is_empty(dep: Dep | Pro) -> TypeIs[EmptyConstr | EmptyAction]:
    return is_emptyconstr(dep) if is_dep(dep) else is_emptyaction(dep)


"""pro graph types"""

ActionNode: TypeAlias = tuple[str, dict[str, str]]
HActionNode: TypeAlias = tuple[str, tuple[str, ...]]
CombNode: TypeAlias = str
Node: TypeAlias = ActionNode | CombNode
HNode: TypeAlias = HActionNode | CombNode

@dataclass
class ProGraph:
    # list of nodes (tuples with string action and dictionary parameters) or strings ("and" or "or")
    nodes: list[Node] = field(default_factory=list)
    # directional connection from each node index to the connected node indicies, could have empty sets
    conns: list[set[int]] = field(default_factory=list)
    # index of the root node, defaults to first node for non-empty graphs
    root_ind: int | None = None
    def __post_init__(self):
        if self.root_ind is None:
            self.root_ind = 0 if self.nodes else -1
    def copy(self, root_ind: int | None = None) -> "ProGraph":
        graph = copy.deepcopy(self)
        if root_ind is not None: graph.root_ind = root_ind
        return graph
    # returns the conns as a list of tuples (from, to)
    def conns_to_list(self) -> list[tuple[int, int]]:
        list_conn = []
        for a in range(len(self.conns)):
            if not self.conns[a]: continue
            for b in self.conns[a]: list_conn.append((a, b))
        return list_conn

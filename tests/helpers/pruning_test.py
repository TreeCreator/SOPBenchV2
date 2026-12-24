"""
Tests functions in the helper package.
"""

from env.variables import domain_keys, domain_assistant_keys
from env.helpers import (
    # types
    Dep,
    HDep,
    CombConstr,
    # basic_operation
    hashable_dep,
    get_action_parameters,
    # pruning
    find_encapsulation,
    dfsprune_dep_pro,
    # dep_construction
    gather_action_deps_with_additional_info,
    # display_info
    dfsgather_dep_tree_vis
)
from env.helpers.pruning import SeenDepsType
from env.gen_helpers import (

    # task_permutation
    gather_dependency_original_permutations

)

from env.generation import gather_domain_assistant_info

import pytest

@pytest.mark.parametrize("seen_dep, seen_dep_res, dep, ans", [
    # | `and` | `True` | `and` | subset |
    (
        ("and", [
            ("single", "a", None),
            ("single", "b", None),
            ("single", "c", None)
        ]),
        True,
        ("and", [
            ("single", "a", None),
            ("single", "b", None)
        ]),
        1
    ),
    # | `or` | `False` | `or` | subset |
    (
        ("or", [
            ("single", "a", None),
            ("single", "b", None),
            ("single", "c", None)
        ]),
        False,
        ("or", [
            ("single", "a", None),
            ("single", "b", None)
        ]),
        0
    ),
    # | `and` | `True` | `or` | intersection |
    (
        ("and", [
            ("single", "a", None),
            ("single", "b", None),
        ]),
        True,
        ("or", [
            ("single", "a", None),
            ("single", "c", None)
        ]),
        1
    ),
    # | `or` | `False` | `and` | intersection |
    (
        ("or", [
            ("single", "a", None),
            ("single", "b", None),
        ]),
        False,
        ("and", [
            ("single", "a", None),
            ("single", "c", None)
        ]),
        0
    ),
    # | `and` | `False` | `and` | superset |
    (
        ("and", [
            ("single", "a", None),
            ("single", "b", None)
        ]),
        False,
        ("and", [
            ("single", "a", None),
            ("single", "b", None),
            ("single", "c", None)
        ]),
        0
    ),
    # | `or` | `True` | `or` | superset |
    (
        ("or", [
            ("single", "a", None),
            ("single", "b", None)
        ]),
        True,
        ("or", [
            ("single", "a", None),
            ("single", "b", None),
            ("single", "c", None)
        ]),
        1
    ),
    # | `and` | `False` | `or` | any (result inconclusive) |
    (
        ("and", [
            ("single", "a", None),
            ("single", "b", None)
        ]),
        False,
        ("or", [
            ("single", "a", None),
            ("single", "b", None)
        ]),
        -1
    ),
    # | `or` | `True` | `and` | any (result inconclusive) |
    (
        ("or", [
            ("single", "a", None),
            ("single", "b", None)
        ]),
        True,
        ("and", [
            ("single", "a", None),
            ("single", "b", None)
        ]),
        -1
    ),
])
def test_find_encapsulation(seen_dep: CombConstr, seen_dep_res: bool, dep: Dep, ans: int):
    """testing the find_encapsulation functionality for each case in the documentation"""
    hashed_seen_dep: HDep = hashable_dep(seen_dep)
    set_seen_dep_parts: set[HDep] = {hashed_seen_dep} if seen_dep[0] == "single" else {hashable_dep(dpp) for dpp in seen_dep[1]}
    list_dep_ref = [] # not valid, but the dependency references are not relevant for test
    seen_deps: SeenDepsType = {hashed_seen_dep: (seen_dep_res, seen_dep[1], set_seen_dep_parts, list_dep_ref)}
    assert find_encapsulation(dep, seen_deps) == ans

@pytest.mark.parametrize("dep, corr_pruned_dep", [
    # quality control
    (
        ("single", "a", None),
        ("single", "a", None)
    ),
    # nesting
    (
        ("and", [
            ("single", "a", None)
        ]),
        ("single", "a", None)
    ),
    # repitition
    (
        ("and", [
            ("single", "a", None),
            ("single", "a", None)
        ]),
        ("single", "a", None)
    ),
    # same type
    (
        ("and", [
            ("and", [
                ("single", "a", None),
                ("single", "b", None)
            ]),
            ("single", "c", None)
        ]),
        ("and", [
            ("single", "a", None),
            ("single", "b", None),
            ("single", "c", None)
        ])
    ),
    # simplification
    (
        ("and", [
            ("single", "a", None),
            ("chain", [
                ("single", "a", None),
                ("single", "b", None)
            ])
        ]),
        ("chain", [
            ("single", "a", None),
            ("single", "b", None)
        ])
    ),
    (
        ("and", [
            ("single", "a", None),
            ("chain", [
                ("and", [
                    ("single", "a", None),
                    ("single", "b", None)
                ]),
                ("single", "b", None)
            ])
        ]),
        ("and", [
            ("single", "a", None),
            ("chain", [
                ("and", [
                    ("single", "a", None),
                    ("single", "b", None)
                ]),
                ("single", "b", None)
            ])
        ])
    ),
    (
        ("and", [
            ("single", "a", None),
            ("or", [
                ("single", "a", None),
                ("single", "b", None)
            ])
        ]),
        ("single", "a", None)
    ),
    (
        ("or", [
            ("chain", [
                ("single", "a", None),
                ("single", "b", None)
            ]),
            ("and", [
                ("chain", [
                    ("single", "a", None),
                    ("single", "b", None)
                ]),
                ("single", "b", None)
            ])
        ]),
        ("chain", [
            ("single", "a", None),
            ("single", "b", None)
        ])
    ),
    (
        ("and", [
            ("and", [
                ("single", "a", None),
                ("single", "b", None),
                ("single", "c", None)
            ]),
            ("and", [
                ("chain", [
                    ("and", [
                        ("single", "c", None),
                        ("single", "b", None)
                    ]),
                    ("single", "d", None)
                ]),
                ("chain", [
                    ("single", "c", None),
                    ("single", "e", None)
                ])
            ]),
        ]),
        ("and", [
            ("single", "a", None),
            ("single", "b", None),
            ("chain", [
                ("and", [
                    ("single", "c", None),
                    ("single", "b", None)
                ]),
                ("single", "d", None)
            ]),
            ("chain", [
                ("single", "c", None),
                ("single", "e", None)
            ])
        ])
    ),
    # simplification encapsulation, seems like "and" True and "or" False cannot exist
    (
        ("or", [
            ("and", [
                ("single", "a", None),
                ("single", "b", None)
            ]),
            ("and", [
                ("or", [
                    ("and", [
                        ("single", "a", None),
                        ("single", "b", None),
                        ("single", "c", None)
                    ]),
                    ("single", "d", None)
                ]),
                ("single", "e", None)
            ])
        ]),
        ("or", [
            ("and", [
                ("single", "a", None),
                ("single", "b", None)
            ]),
            ("and", [
                ("single", "d", None),
                ("single", "e", None)
            ])
        ])
    ),
    (
        ("or", [
            ("and", [
                ("single", "a", None),
                ("single", "b", None)
            ]),
            ("and", [
                ("or", [
                    ("single", "not a", None),
                    ("single", "not b", None),
                    ("single", "not c", None)
                ]),
                ("single", "d", None)
            ])
        ]),
        ("or", [
            ("and", [
                ("single", "a", None),
                ("single", "b", None)
            ]),
            ("single", "d", None)
        ])
    ),
    # handles "not"
    (
        ("and", [
            ("single", "not a", None),
            ("or", [
                ("single", "a", None),
                ("single", "b", None)
            ])
        ]),
        ("and", [
            ("single", "not a", None),
            ("single", "b", None)
        ])
    ),
    (
        ("and", [
            ("or", [
                ("single", "a", None),
                ("single", "b", None)
            ]),
            ("or", [
                ("and", [
                    ("single", "not a", None),
                    ("single", "not b", None)
                ]),
                ("single", "c", None)
            ])
        ]),
        ("and", [
            ("or", [
                ("single", "a", None),
                ("single", "b", None)
            ]),
            ("single", "c", None)
        ]),
    ),
    # future direction
    (
        ("or", [
            # original relation
            ("and", [
                ("or", [
                    ("single", "a", None),
                    ("single", "b", None)
                ]),
                ("or", [
                    ("single", "c", None),
                    ("single", "d", None)
                ])
            ]),
            # equivalent relation, inverse of the failure cases listed
            ("and", [
                ("or", [
                    ("single", "a", None),
                    ("single", "b", None),
                    ("single", "c", None),
                    ("single", "d", None)
                ]),
                ("or", [
                    ("single", "not a", None),
                    ("single", "b", None),
                    ("single", "c", None),
                    ("single", "d", None)
                ]),
                ("or", [
                    ("single", "a", None),
                    ("single", "not b", None),
                    ("single", "c", None),
                    ("single", "d", None)
                ]),
                ("or", [
                    ("single", "a", None),
                    ("single", "b", None),
                    ("single", "not c", None),
                    ("single", "d", None)
                ]),
                ("or", [
                    ("single", "a", None),
                    ("single", "b", None),
                    ("single", "c", None),
                    ("single", "not d", None)
                ]),
                ("or", [
                    ("single", "a", None),
                    ("single", "b", None),
                    ("single", "not c", None),
                    ("single", "not d", None)
                ]),
                ("or", [
                    ("single", "not a", None),
                    ("single", "not b", None),
                    ("single", "c", None),
                    ("single", "d", None)
                ])
            ]),
        ]),
        "copy",
    ),
    (
        ("and", [
            ("or", [
                ("single", "a", None),
                ("single", "b", None)
            ]),
            ("gate", [
                ("single", "a", None),
                ("single", "b", None),
                ("single", "c", None)
            ]),
        ]),
        ("gate", [
            ("single", "a", None),
            ("single", "b", None)
        ])
    ),
    (
        ("chain", [
            ("single", "a", None),
            ("gate", [
                ("single", "not a", None),
                ("single", "not b", None)
            ]),
        ]),
        "copy"
    ),
    # chain and gate interaction with different input spaces, cannot simplify this like and or or
    (
        ("and", [
            ("chain", [
                ("single", "a", None),
                ("single", "b", None)
            ]),
            ("gate", [
                ("single", "a", None),
                ("single", "b", None)
            ])
        ]),
        "copy"
    ),
    (
        ("and", [
            ("chain", [
                ("single", "a", None),
                ("single", "b", None),
                ("single", "c", None)
            ]),
            ("or", [
                ("gate", [
                    ("single", "not a", None),
                    ("single", "not b", None)
                ]),
                ("single", "d", None)
            ])
        ]),
        ("and", [
            ("chain", [
                ("single", "a", None),
                ("single", "b", None),
                ("single", "c", None)
            ]),
            ("single", "d", None)
        ])
    )
])
def test_dependency_pruning(dep: Dep, corr_pruned_dep: Dep | str):
    if isinstance(corr_pruned_dep, str): corr_pruned_dep = dep
    # calling the function
    pruned_dep = dfsprune_dep_pro(dep)
    # preparing the failure message
    dep_str = dfsgather_dep_tree_vis(dep)
    print("Original dep:", dep_str, sep='\n')
    pruned_dep_str = dfsgather_dep_tree_vis(pruned_dep)
    print("Pruned dep:", pruned_dep_str, sep='\n')
    corr_pruned_dep_str = dfsgather_dep_tree_vis(corr_pruned_dep)
    failure_message = "Dependency was pruned unsuccessfully."\
        + f"\nDependency:\n{dep_str}"\
        + f"\nPruned Dependency:\n{pruned_dep_str}"\
        + f"\nCorrectly Pruned Dependency:\n{corr_pruned_dep_str}"
    # comparison
    assert pruned_dep == corr_pruned_dep, failure_message

@pytest.mark.parametrize("dep, corr_pruned_dep", [
    # simplification
    (
        ("and", [
            ("single", "a", None),
            ("chain", [
                ("single", "a", None),
                ("single", "b", None)
            ])
        ]),
        ("chain", [
            ("single", "a", None),
            ("single", "b", None)
        ])
    ),
    (
        ("and", [
            ("single", "a", None),
            ("chain", [
                ("and", [
                    ("single", "a", None),
                    ("single", "b", None)
                ]),
                ("single", "b", None)
            ])
        ]),
        ("chain", [
            ("single", "a", None),
            ("single", "b", None)
        ])
    ),
    (
        ("or", [
            ("chain", [
                ("single", "a", None),
                ("single", "b", None)
            ]),
            ("and", [
                ("chain", [
                    ("single", "a", None),
                    ("single", "b", None)
                ]),
                ("single", "b", None)
            ])
        ]),
        ("chain", [
            ("single", "a", None),
            ("single", "b", None)
        ])
    ),
    # important example: input spaces for "chain" and "and" are different, so these errors are made
    (
        ("and", [
            ("and", [
                ("single", "a", None),
                ("single", "b", None),
                ("single", "c", None)
            ]),
            ("and", [
                ("chain", [
                    ("and", [
                        ("single", "c", None),
                        ("single", "b", None)
                    ]),
                    ("single", "d", None)
                ]),
                ("chain", [
                    ("single", "c", None),
                    ("single", "e", None)
                ])
            ]),
        ]),
        ("chain", [
            ("single", "a", None),
            ("single", "b", None),
            ("single", "d", None),
            ("single", "c", None),
            ("single", "e", None)
        ])
    ),
    # self-referencing encapsulation
    (
        ("or", [
            ("and", [
                ("single", "a", None),
                ("single", "b", None),
                ("single", "c", None)
            ]),
            ("and", [
                ("single", "a", None),
                ("single", "b", None)
            ])
        ]),
        ("and", [
            ("single", "a", None),
            ("single", "b", None)
        ])
    )
])
def test_dependency_pruning_andchainsame(dep: Dep, corr_pruned_dep: Dep):
    # calling the function
    pruned_dep = dfsprune_dep_pro(dep, True)
    # preparing the failure message
    dep_str = dfsgather_dep_tree_vis(dep)
    print("Original dep:", dep_str, sep='\n')
    pruned_dep_str = dfsgather_dep_tree_vis(pruned_dep)
    print("Pruned dep:", pruned_dep_str, sep='\n')
    corr_pruned_dep_str = dfsgather_dep_tree_vis(corr_pruned_dep)
    failure_message = "Dependency was pruned unsuccessfully."\
        + f"\nDependency:\n{dep_str}"\
        + f"\nPruned Dependency:\n{pruned_dep_str}"\
        + f"\nCorrectly Pruned Dependency:\n{corr_pruned_dep_str}"
    # comparison
    assert pruned_dep == corr_pruned_dep, failure_message

def test_dependency_pruning_domain():
    domain_str = "onlinemarket"
    # setting up the variables
    aid, ard, acd, cl, cd, cp = gather_domain_assistant_info(domain_str)
    domain_system, domain_assistant = domain_keys[domain_str](), domain_assistant_keys[domain_str]
    action_parameters = get_action_parameters(domain_system, domain_assistant)
    dependency_type = "random"
    # creating the action list of original dependencies
    aldo = gather_dependency_original_permutations(ard, acd, dependency_type, False)
    aldo_pruned = gather_dependency_original_permutations(ard, acd, dependency_type)
    pos_dep = 5
    target_action = "use_coupon"
    # creating the action original dependencies, used for later steps and prompting
    ado: dict[str, Dep] = {action: (aldo[action][pos_dep] if action==target_action else aldo[action][-1]) for action in aldo}
    ado_pruned: dict[str, Dep] = {action: (aldo_pruned[action][pos_dep] if action==target_action else aldo[action][-1]) for action in aldo_pruned}
    # creating the action dependencies, with the constraint dependencies inserted, used for rule-based checking
    ad = gather_action_deps_with_additional_info(ado, False, constr_deps=cd)
    ad_pruned = gather_action_deps_with_additional_info(ado_pruned, constr_deps=cd)
    # creating the action permutation dependencies, used for task enumeration for task generation
    adp = gather_action_deps_with_additional_info(ado, False, constr_links=cl, act_innate_deps=aid, constr_deps=cd, action_parameters=action_parameters)
    adp_pruned = gather_action_deps_with_additional_info(ado_pruned, constr_deps=cd)
    dep_use_coupon = ad["use_coupon"]
    dep_pruned_use_coupon = ad_pruned["use_coupon"]
    print(dfsgather_dep_tree_vis(dep_use_coupon))
    print(dfsgather_dep_tree_vis(dep_pruned_use_coupon))
    # chain: if earlier dependency is fail, later dependencies MUST be false
    assert True

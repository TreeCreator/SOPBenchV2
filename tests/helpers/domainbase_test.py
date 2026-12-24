"""Domain base and domain strict base tests"""

from env.variables import domain_assistant_keys, domain_keys


def test_bank_domain_and_strict_defaults_are_loaded_from_class_defaults():
    """
    Ensure that when the Bank strict domain is initialized without explicitly
    passing dependency/process/link dictionaries, DomainBase and DomainStrictBase
    populate the runtime evaluators from the class-level defaults.
    Covers:
    - action_deps_innate -> DomainBase / underlying bank domain
    - action_deps        -> DomainStrictBase / enhanced dependency evaluator
    - constr_pros        -> DomainStrictBase / ProcessEvaluator
    - constr_links       -> DomainStrictBase / ProcessEvaluator
    """
    domain_str = "bank"
    da = domain_assistant_keys[domain_str]
    bank_strict_cls = domain_keys[f"{domain_str}_strict"]
    bank_strict = bank_strict_cls()
    bank_domain = bank_strict.evaluation_get_domain_system()
    # Class-level defaults should have been populated by __init_subclass__.
    assert type(bank_domain).default_action_deps_innate == da.action_innate_dependencies
    assert type(bank_strict).default_action_deps == da.action_required_dependencies
    assert type(bank_strict).default_constr_pros == da.constraint_processes
    assert type(bank_strict).default_constr_links == da.constraint_links
    # Runtime evaluators should receive those defaults when constructor args are omitted.
    assert bank_strict.helper_get_action_deps_innate() == da.action_innate_dependencies
    assert bank_strict.helper_get_action_deps() == da.action_required_dependencies
    assert bank_strict.helper_get_constr_pros() == da.constraint_processes
    assert bank_strict.helper_get_constr_links() == da.constraint_links
    # The base constructors make top-level dict copies, so instance wiring should
    # not alias the mutable class-level default dicts.
    assert bank_strict.helper_get_action_deps_innate() is not type(bank_domain).default_action_deps_innate
    assert bank_strict.helper_get_action_deps() is not type(bank_strict).default_action_deps
    assert bank_strict.helper_get_constr_pros() is not type(bank_strict).default_constr_pros
    assert bank_strict.helper_get_constr_links() is not type(bank_strict).default_constr_links

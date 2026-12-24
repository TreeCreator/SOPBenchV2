from env.gen_helpers.sequence_identity import (
    SequenceIdentity,
    admit_sequence_identity,
    gather_seen_sequence_keys_from_tasks_info,
)


def test_admit_sequence_identity_rejects_duplicate_key():
    seen = {"same-key"}
    duplicate: SequenceIdentity = {
        "key": "same-key",
        "step_keys": [],
        "constraint_results": [],
    }
    fresh: SequenceIdentity = {
        "key": "fresh-key",
        "step_keys": [],
        "constraint_results": [],
    }

    assert admit_sequence_identity(duplicate, seen) is False
    assert seen == {"same-key"}

    assert admit_sequence_identity(fresh, seen) is True
    assert seen == {"same-key", "fresh-key"}


def test_gather_seen_sequence_keys_from_tasks_info_uses_permanent_sequence_identity():
    tasks_info = {
        "0": {"sequence_identity": {"key": "key-0"}},
        "1": {"sequence_identity": {"key": "key-1"}},
        "bad": {"sequence_identity": {"key": 3}},
        "missing": {},
    }

    assert gather_seen_sequence_keys_from_tasks_info(tasks_info) == {"key-0", "key-1"}

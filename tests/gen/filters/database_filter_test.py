from __future__ import annotations

from env.gen_helpers.database_filter.base import DatabaseFilter


class _FailingDatabaseFilter(DatabaseFilter):
    @property
    def list_filter_database(self):
        return [self.filterdatabase_example_failure]

    @property
    def list_filter_depparam(self):
        return []

    @property
    def list_filter_userknown(self):
        return []

    def filterdatabase_example_failure(self, state: dict) -> tuple[bool, str]:
        return False, "reserved slot must not remain available"


def test_filter_state_preserves_failed_filter_reason():
    database_filter = _FailingDatabaseFilter()

    passed_filter, list_db_prompt, list_failed_filter = database_filter.filter_state({"rooms": {}}, 0)

    assert passed_filter is False
    assert list_db_prompt == ["reserved slot must not remain available"]
    assert list_failed_filter == ["_FailingDatabaseFilter.filterdatabase_example_failure"]

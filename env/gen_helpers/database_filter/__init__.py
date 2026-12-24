
from .base import DatabaseFilter
from .bank import BankDatabaseFilter
from .dmv import DMVDatabaseFilter
from .library import LibraryDatabaseFilter
from .hotel import HotelDatabaseFilter
from .onlinemarket import OnlineMarketDatabaseFilter
from .healthcare import HealthcareDatabaseFilter
from .university import UniversityDatabaseFilter
from .abcd import ABCDDatabaseFilter

domain_database_filter_keys = {
    "bank": BankDatabaseFilter,
    "dmv": DMVDatabaseFilter,
    "library": LibraryDatabaseFilter,
    "hotel": HotelDatabaseFilter,
    "onlinemarket": OnlineMarketDatabaseFilter,
    "healthcare": HealthcareDatabaseFilter,
    "university": UniversityDatabaseFilter,
    "abcd": ABCDDatabaseFilter,
}

__all__ = [
    "DatabaseFilter",
    "BankDatabaseFilter",
    "DMVDatabaseFilter",
    "LibraryDatabaseFilter",
    "HotelDatabaseFilter",
    "OnlineMarketDatabaseFilter",
    "HealthcareDatabaseFilter",
    "UniversityDatabaseFilter",
    "ABCDDatabaseFilter",
    "domain_database_filter_keys",
]
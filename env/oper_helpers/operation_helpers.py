"""Operation helper functions"""

from env.variables import KEYS
from env.misc_helpers.basic_read_and_write import read_data_file
from env.misc_helpers.basic_read_and_write import write_data_file
from env.helpers.basic_operation import call_safely
from env.misc_helpers.arg_encoding import select_file_with_args
from env.misc_helpers.util import EmptyType as MiscEmptyType

import json
from collections.abc import Callable
from functools import partial, wraps
from pathlib import Path
from typing import Any, Protocol

class EmptyType(MiscEmptyType):
    def __bool__(self) -> bool:
        return False

EMPTY = EmptyType()


"""helper functions"""

class ReadOperationWriteWrapper(Protocol):
    def __call__(
        self,
        list_path: list[str] | list[Path],
        *args: Any,
        write_fn: partial | Callable | None = None,
        read_fn: partial | Callable | None = None,
        **kwargs: Any
    ) -> list[Any] | None: ...

def read_operation_write(operation: Callable) -> ReadOperationWriteWrapper:
    """
    Wrapper that reads data at each path, performs an operation all data, and writes back to each path.
    The parameters marked with `pos` or `key` means that they are typically called either by position (args) or by key (kwargs).
    If there no edits, then nothing is returned from the operation, and no edits will be made.
    
    Typical wrapper nested structure:
        1. wrapper              (*args):                                                    adapts the data paths
        2. read_operation_write (list_path (pos), write_fn (key), read_fn (key), *args):    reads and writes, read is optional
        3. adapted_operation    (list_data (pos), list_path (key), *args):                  adapts read and write data
        4. operation            (data (pos|key), list_path (pos|key), *args):               the actual operation, with inputs
        
    Parameters:
        list_path (list[str] | list[Path]): list of paths to read from
        write_fn (Callable | None): custom write function, less optional
        read_fn (Callable | None): custom read function, needs to handle the data loading as well (doesn't always return strings), optional
    """
    @wraps(operation)
    def wrapper(
        list_path: list[str] | list[Path],
        *args: Any,
        write_fn: Callable[[Any, str | Path], None] | None = None, # forces these parameters to be keyed
        read_fn: Callable[[str | Path], Any] | None = None,
        **kwargs: Any
    ):
        # open and read the file at each path
        list_data: list[Any] = [read_fn(data_path) if read_fn else read_data_file(data_path) for data_path in list_path]
        # perform some sort of operation, getting a list of results
        list_res: list[Any] | None = call_safely(operation, list_data, *args, list_path=list_path, **kwargs)
        if not list_res: return
        assert isinstance(list_res, list) and len(list_path) == len(list_res)
        # write back to the file
        has_edits = False
        for i in range(len(list_path)):
            if list_data[i] == list_res[i]: continue
            has_edits = True
            if write_fn: write_fn(list_res[i], list_path[i])
            else: write_data_file(json.dumps(list_res[i], indent=2), list_path[i])
        if not has_edits: return
        return list_res
    return wrapper

def get_args_hits(
    list_args: list[dict],
    arg_key_value_pairs: dict[str, Any] | None, 
    arg_key: str | None | EmptyType = EMPTY,
    arg_value: Any = EMPTY
) -> list[bool]:
    """Filters out the argument dictionaries that do not have the key and value pair(s)."""
    filter_args = arg_key_value_pairs if arg_key_value_pairs else {arg_key: arg_value} if isinstance(arg_key, str) else {}
    list_hit_args_filter = []
    for i in range(len(list_args)):
        args = list_args[i]
        # filtering to see if target arguments are hit
        if isinstance(arg_key, str) and arg_value is EMPTY: filter_res = arg_key in args
        else: filter_res = select_file_with_args({KEYS.ARGS: args}, **filter_args)
        list_hit_args_filter.append(filter_res)
    return list_hit_args_filter

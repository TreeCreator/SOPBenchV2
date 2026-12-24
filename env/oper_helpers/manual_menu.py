"""Manual menu to execute functions with human inputs"""

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Mapping, Sequence, TypeAlias


"""Manual menu definitions"""

@dataclass
class ManualMenuOption:
    """
    A single node in a navigable manual menu tree.
    
    A branch node will have `prompt` and `children` defined with no `value` defined.
    
    A leaf node will only have `value` defined with no `prompt` nor `children` defined.
    
    Attributes:
        prompt (str | None): The prompt directed at the user.
        children (dict[str, ManualMenuOption]): A dictionary of options, if there are options listed.
        value (Any): The value stored at this option. If a `partial` function was predefined with arguments, then that will be called.
    """
    prompt: str | None = None
    children: dict[str, "ManualMenuOption"] = field(default_factory=dict)
    value: Any = None
    @property
    def is_leaf(self) -> bool: return not self.children

class ManualMenu:
    """Manually navigate a pre-defined menu with menu options."""
    def __init__(
        self,
        root: ManualMenuOption | dict[str, Any] | Any,
        input_fn: Callable[[str], str] = input,
        print_fn: Callable[..., None] = print
    ):
        self.root = root if isinstance(root, ManualMenuOption) else self.build_menu_option_tree(root)
        self.input_fn = input_fn
        self.print_fn = print_fn
    @staticmethod
    def build_menu_option_tree(
        data: Any,
        prompt: str = "These are the options:"
    ) -> ManualMenuOption:
        if isinstance(data, ManualMenuOption): return data
        if isinstance(data, dict):
            return ManualMenuOption(
                prompt=prompt,
                children={
                    str(key): ManualMenu.build_menu_option_tree(value, prompt=f"{key}:")
                    for key, value in data.items()
                }
            )
        if isinstance(data, (list, tuple)):
            return ManualMenuOption(
                prompt=prompt,
                children={
                    str(i): ManualMenu.build_menu_option_tree(value, prompt=f"{i}:")
                    for i, value in enumerate(data)
                }
            )
        return ManualMenuOption(prompt="Result:", value=data)
    def run(self): self._run_node(self.root)
    def _run_node(self, node: ManualMenuOption) -> bool:
        """Runs the menu node at the current level. Returns if the menu should continue (not quit)."""
        continue_bool: bool = True
        while continue_bool:
            self.print_fn() # new line for neatness
            # leaf node, with a value or a callable function
            if node.is_leaf:
                if callable(node.value): node.value()
                else: self.print_fn(node.value)
                return True
            # display the options
            self.print_fn(node.prompt)
            keys = list(node.children.keys()) # in theory, the keys should all be strings
            for i, key in enumerate(keys): self.print_fn(f"{i}. {key}")
            self.print_fn("b. back")
            self.print_fn("q. quit")
            # recording the choices, choosing the children option key or the numeric option is allowed
            choice = self.input_fn("Choose an option: ").strip()
            # in case the keys overlap with reserved keys
            choice_overlap_keys_and_reserved_keys: bool = (
                choice.lower() in {str(k).lower() for k in node.children}
                and (choice.lower() in {"q", "b"}
                    or (choice.isdigit()
                        and int(choice.lower()) in set(range(len(keys)))
                        and str(keys[int(choice.lower())]) != choice.lower()))
            )
            reserved_key_chosen: bool = False
            if choice_overlap_keys_and_reserved_keys:
                quit_back_meaning = {'q': "quit", 'b': "go back"}
                reserved_meaning = quit_back_meaning[choice.lower()] if choice.lower() in quit_back_meaning else "select the reserved option"
                follow_up = self.input_fn(
                    f"'{choice}' is both a reserved option and a menu key. "
                    f"Type 'reserved' to {reserved_meaning}, or 'key' to select the menu key '{choice}': "
                ).strip().lower()
                if follow_up == "key": pass
                elif follow_up == "reserved": reserved_key_chosen = True
                else:
                    self.print_fn("Invalid choice.")
                    return True
            # processing the option chosen, direct key or one of the reserved choices
            selected_key: str | None = None
            if choice in node.children and not reserved_key_chosen:
                selected_key = choice
            else:
                if choice.lower() == "q": return False
                if choice.lower() == "b": return True
                if choice.isdigit():
                    index = int(choice)
                    if 0 <= index < len(keys): selected_key = keys[index]
            # runs the child node
            if selected_key is None:
                self.print_fn("Invalid choice.")
                continue
            child = node.children[selected_key]
            continue_bool = self._run_node(child)
        return continue_bool # should only be `False` at this point


"""Building the manual menu graph"""

LeafKey: TypeAlias = (
    Mapping[str, "LeafKey"]
    | list["LeafKey"]
    | tuple["LeafKey", ...]
    | Callable[[Any], Any]
)

def match_leaf_key(
    data: Any,
    leaf_key: LeafKey,
    prompt: str = "These are the options:",
) -> ManualMenuOption | None:
    """
    Matches the key template against the data.
    Returns a `ManualMenuOption` if a key is matched, `None` otherwise.
    DFS traversal of the data and the leaf key, in parallel.
    
    If the partial structure is found, then it will build with the defined functions.
    The non-matching parts of the data structure will have the default nodes built.
    At least a partial match must be found.
    
    These conditions will allow for the functions to be matched:
    | key structure | data structure | relation |
    |-|-|-|
    | `dict` | `dict` | all keys in the key must be in the data |
    | `list` | `list` | all elements in the key must match the data |
    | `func` | `*` | value is the partial function with the data inputted |
    
    Note that the key is a list or tuple to represent multiple possible keys.
    """
    # base case: direct function call and rejection cases
    if callable(leaf_key): return ManualMenuOption(value=partial(leaf_key, data))
    if type(data) != type(leaf_key): return None
    # recursive case: matching the various data structures
    children = {}
    if isinstance(data, Mapping) and isinstance(leaf_key, Mapping):
        if leaf_key.keys() - data.keys(): return None
        # try to find a match
        for key in leaf_key:
            child = match_leaf_key(data[key], leaf_key[key], prompt)
            if child is None: return None
            children[key] = child
        # leaf keys are matched, default construction for the other keys
        non_matched_keys = data.keys() - leaf_key.keys()
        for key in non_matched_keys:
            children[key] = build_menu_option_tree_for_data(data[key], None, prompt)
    if isinstance(data, (list, tuple)) and isinstance(leaf_key, (list, tuple)):
        if len(leaf_key) > len(data): return None
        # try to find a match, compare every element key against every element data
        matched_data_ind = set() # one-to-one relation between the data and leaf_key elements
        for leaf_key_ind in range(len(leaf_key)):
            ele_leaf_key = leaf_key[leaf_key_ind]
            child = None
            data_ind = 0
            while child is None and data_ind < len(data):
                if data_ind not in matched_data_ind:
                    ele_data = data[data_ind]
                    child = match_leaf_key(ele_data, ele_leaf_key, prompt)
                data_ind += 1
            if child is None: return None
            data_ind -= 1
            children[str(data_ind)] = child
            matched_data_ind.add(data_ind)
        # remaining elements have default construction
        non_matched_data_inds = [data_ind for data_ind in range(len(data)) if data_ind not in matched_data_ind]
        for data_ind in non_matched_data_inds:
            children[str(data_ind)] = build_menu_option_tree_for_data(data[data_ind], None, prompt)
    return ManualMenuOption(prompt=prompt, children=children)

def build_menu_option_tree_for_data(
    data: Any,
    leaf_keys: list[LeafKey] | tuple[LeafKey] | None = None,
    prompt: str = "These are the options:",
) -> ManualMenuOption:
    """
    Build a ManualMenuOption tree from nested data while traversing a matching leaf-key structure in parallel.
    From the list of keys, it uses the first matched leaf key to construct the `ManualMenuOption`.
    DFS traversal of data, static leaf keys.
    
    `leaf_keys` must be a list or tuple. These will be individually tried as potential keys.
    
    If `leaf_keys` is `None`, then typical construction is performed.
    """
    # base case: un-iterable data types
    if not isinstance(data, (Mapping, list, tuple)):
        return ManualMenuOption(value=data)
    # base case: data and leaf key directly match
    matched_data = None
    leaf_key_ind = 0
    while matched_data is None and leaf_keys is not None and leaf_key_ind < len(leaf_keys):
        matched_data = match_leaf_key(data, leaf_keys[leaf_key_ind], prompt)
        leaf_key_ind += 1
    if matched_data is not None: return matched_data
    # recursive case: dive deeper into the structure
    children = {}
    data_keys = data.items() if isinstance(data, Mapping) else enumerate(data)
    for key, value in data_keys:
        children[str(key)] = build_menu_option_tree_for_data(value, leaf_keys, prompt)
    return ManualMenuOption(prompt=prompt, children=children)

def build_menu_tree_for_data(
    data: Any,
    leaf_keys: list[LeafKey] | tuple[LeafKey] | None = None,
    prompt: str = "These are the options:",
) -> ManualMenu:
    """
    Build a ManualMenu from nested data while traversing
    a matching leaf-key structure in parallel.
    """
    if leaf_keys:
        root = build_menu_option_tree_for_data(data, leaf_keys, prompt)
    else: root = data
    return ManualMenu(root=root)
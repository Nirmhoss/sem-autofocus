from .nested_runtime import NestedPair


class Controller(NestedPair):
    def __init__(self, split="vol0"):
        super().__init__(split, "balanced")

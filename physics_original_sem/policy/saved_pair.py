from .stop_controller import StopController


class PairModel(StopController):
    def __init__(self, split="vol0"):
        super().__init__(split, "pair")

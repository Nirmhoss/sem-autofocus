from .peaks_controller import PeakController


class Combined(PeakController):
    def __init__(self, split="vol0"):
        super().__init__(split, "combined")

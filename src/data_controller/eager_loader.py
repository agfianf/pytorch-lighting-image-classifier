"""A DataLoader that is already working on the next epoch while the current one ends."""
from torch.utils.data import DataLoader


class EagerDataLoader(DataLoader):
    """The usual DataLoader starts its workers on an epoch when that epoch begins, so every epoch waits for a first batch that one worker builds alone. This one asks for the next epoch as soon as the last batch of the current one is out, so the training batches are made during the validation and the validation batches during the training.

    Needs persistent workers to help; without workers it behaves like a plain DataLoader.
    """

    _next = None

    def __iter__(self):
        batches, self._next = self._next or super().__iter__(), None
        count = len(self)
        for number in range(1, count + 1):
            batch = next(batches)
            if number == count:
                # before the yield: the training loop may never ask for more after the last batch
                self._next = super().__iter__()
            yield batch

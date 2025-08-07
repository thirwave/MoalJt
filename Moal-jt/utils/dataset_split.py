import math
import warnings
import itertools
from typing import Sequence, Union, Optional, List, TypeVar
import numpy as np
from jittor.dataset import Dataset

_T = TypeVar("_T")


class Subset(Dataset):
    """
    Subset of a dataset at specified indices.

    Args:
        dataset (Dataset): The whole Dataset
        indices (Sequence[int]): Indices in the whole set selected for subset
    """

    def __init__(self, dataset: Dataset, indices: Sequence[int]) -> None:
        super().__init__()
        self.dataset = dataset
        self.indices = indices
        self.set_attrs(total_len=len(indices))

    def __getitem__(self, idx):
        if isinstance(idx, list):
            return [self.dataset[self.indices[i]] for i in idx]
        return self.dataset[self.indices[idx]]

    def __len__(self):
        return len(self.indices)


def random_split(
        dataset: Dataset,
        lengths: Sequence[Union[int, float]],
        generator: Optional[np.random.RandomState] = None,
) -> List[Subset]:
    """
    Randomly split a dataset into non-overlapping new datasets of given lengths.

    If a list of fractions that sum up to 1 is given,
    the lengths will be computed automatically as
    floor(frac * len(dataset)) for each fraction provided.

    After computing the lengths, if there are any remainders, 1 count will be
    distributed in round-robin fashion to the lengths
    until there are no remainders left.

    Args:
        dataset (Dataset): Dataset to be split
        lengths (sequence): lengths or fractions of splits to be produced
        generator (np.random.RandomState): Random state used for the random permutation.
            If None, uses default random state.

    Returns:
        List[Subset]: List of subset datasets

    Example:
        >>> # Split dataset into train/val with 80%/20% ratio
        >>> train_dataset, val_dataset = random_split(dataset, [0.8, 0.2])
        >>> 
        >>> # Split dataset into fixed sizes
        >>> train_dataset, val_dataset = random_split(dataset, [800, 200])
        >>> 
        >>> # Use custom random generator for reproducibility
        >>> generator = np.random.RandomState(42)
        >>> train_dataset, val_dataset = random_split(dataset, [0.8, 0.2], generator)
    """

    if hasattr(dataset, 'total_len') and dataset.total_len is not None:
        total_len = dataset.total_len
    else:
        try:
            total_len = len(dataset.imgs) if hasattr(dataset, 'imgs') else len(dataset)
        except:
            raise ValueError("Cannot determine dataset length. Please set total_len attribute.")

    if math.isclose(sum(lengths), 1) and sum(lengths) <= 1:
        subset_lengths: List[int] = []
        for i, frac in enumerate(lengths):
            if frac < 0 or frac > 1:
                raise ValueError(f"Fraction at index {i} is not between 0 and 1")
            n_items_in_split = int(math.floor(total_len * frac))
            subset_lengths.append(n_items_in_split)

        remainder = total_len - sum(subset_lengths)
        for i in range(remainder):
            idx_to_add_at = i % len(subset_lengths)
            subset_lengths[idx_to_add_at] += 1

        lengths = subset_lengths

        for i, length in enumerate(lengths):
            if length == 0:
                warnings.warn(
                    f"Length of split at index {i} is 0. "
                    f"This might result in an empty dataset."
                )

    if sum(lengths) != total_len:
        raise ValueError(
            "Sum of input lengths does not equal the length of the input dataset! "
            f"Expected {total_len}, got {sum(lengths)}"
        )

    if generator is None:
        generator = np.random.RandomState()

    indices = generator.permutation(total_len).tolist()

    subsets = []
    offset = 0
    for length in lengths:
        subset_indices = indices[offset:offset + length]
        subset = Subset(dataset, subset_indices)
        subsets.append(subset)
        offset += length

    return subsets



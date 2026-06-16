"""
Copyright (C) 2024  Instituto Andaluz Interuniversitario en Ciencia de Datos e Inteligencia Computacional (DaSCI)

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU Affero General Public License as published
    by the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU Affero General Public License for more details.

    You should have received a copy of the GNU Affero General Public License
    along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""

import functools

from flex.common.utils import check_min_arguments
from flex.data import Dataset

from flexclash.data.dataset import PoisonedDataset
from flexclash.data.dataset_v2 import To_Modify_all_the_PoisonedDataset


def data_poisoner_all(func):
    """
    Decorator function that applies data poisoning to a given dataset. Wrappes a function that will take a feature and a label and
    return the poisoned feature and label.

    Note: features and labels are passed by reference, so any direct modification will affect the original dataset.

    Args:
    ----
        func: The function that performs the data poisoning. It should take at least two arguments: label and feature.

    Returns:
    -------
        A function that poisons a `Dataset` object.

    Raises:
    ------
        AssertionError: If the decorated function does not have at least two arguments.
        ValueError: If the decorated function does not return two values: features and labels.
    """

    min_args = 2
    assert check_min_arguments(
        func, min_args
    ), f"The decorated function: {func.__name__} is expected to have at least {min_args} argument/s."

    @functools.wraps(func)
    def _poison_Dataset_(
        client_dataset: Dataset,
        *args,
        **kwargs,
    ):
        
        def poison_func(X_datas, y_datas):
            try:                
                new_labels, new_features = func(X_datas, y_datas, *args, **kwargs)
            except ValueError:
                raise ValueError(
                    f"The decorated function: {func.__name__} must return two values: the new features and labels."
                )
            return new_labels, new_features


        poisoned_dataset = To_Modify_all_the_PoisonedDataset(
            X_data=client_dataset.X_data,
            y_data=client_dataset.y_data,
            poisoning_function=poison_func,
        )

        data = poisoned_dataset.apply_modif()
        return data

    return _poison_Dataset_
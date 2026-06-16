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

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from flex.data import Dataset
from flex.data.lazy_indexable import LazyIndexable


def _indentity_poisoning(x, y):
    return x, y


@dataclass(frozen=True)
class To_Modify_all_the_PoisonedDataset(Dataset):
    """
    Dataset class that allows to apply a poison function lazily. You are not
    supposed to use this class directly, but to use the `data_poisoner` decorator.
    """

    poisoning_function: Callable = field(init=True, default=_indentity_poisoning)

    def apply_modif(self):
        """Function to return the new modificate database as FlexDataObject."""
        #print("Entra aca")
        x_np, y_np = self.to_numpy()
        x, y = self.poisoning_function(x_np, y_np)
        X_data = LazyIndexable(x, length=len(x))
        y_data = LazyIndexable(y, length=len(y))
        return Dataset(X_data = X_data, y_data = y_data)

    def to_numpy(self, x_dtype=None, y_dtype=None):
        """Function to return the FlexDataObject as numpy arrays."""  
        return super().to_numpy()
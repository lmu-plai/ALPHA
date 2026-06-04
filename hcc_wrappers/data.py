"""
data.py
~~~~~~~

Functions for loading data.

"""

import numpy as np
import os
from typing import Iterable, Tuple, Union, List

def load_range_dataset_w_benign(data_name, start_month, end_month, folder='data/', suffix="selected"):
    if start_month != end_month:
        dataset_name = f'{start_month}to{end_month}'
        saved_data_file = os.path.join(folder, data_name, f'{dataset_name}.npz') 
    else:
        dataset_name = f'{start_month}'
        saved_data_file = os.path.join(folder, data_name, f'{dataset_name}_{suffix}.npz')
    data = np.load(saved_data_file, allow_pickle=True)
    X_train, y_train = data['X_train'], data['y_train']
    y_mal_family = data['y_mal_family']
    return X_train, y_train, y_mal_family

def load_many_w_benign(
    data_name: str,
    spans: Iterable[Union[str, Tuple[str, str]]],
    folder: str = 'data/',
    suffix="selected"
):
    
    X_list = dict()
    y_list = dict()
    y_multi = dict()

    for span in spans:
        saved_data_file = os.path.join(folder, data_name, f'{span}_{suffix}.npz')
        if not os.path.exists(saved_data_file):
            raise FileNotFoundError(f'cannot find: {saved_data_file}')

        data = np.load(saved_data_file, allow_pickle=True)
        X_train, y_train = data['X_train'], data['y_train']

        X_list[span] = X_train
        y_all = np.where(y_train == 0, 0, 1) 
        y_all = np.asarray(y_all).ravel()
        y_list[span] = y_all
        y_multi[span] = y_train

    

    return X_list, y_list, y_multi
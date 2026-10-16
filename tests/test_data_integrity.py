from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from prepare_data import save, drive_end_key
from bearing_tl.experiment import metrics
from bearing_tl.model import PaperCNN


def test_duplicate_window_ids_are_rejected():
    import pytest
    rows = [{'id': 'same', 'record': 'r', 'x': np.ones(10), 'y': 0}] * 2
    with pytest.raises(ValueError, match='Duplicate'):
        save(rows, 'source', {})


def test_official_99_mat_does_not_leak_load1_record_into_load2():
    mat = {'X098_DE_time': np.zeros(10), 'X099_DE_time': np.ones(10)}
    assert drive_end_key(mat, 99) == 'X099_DE_time'


def test_metrics_keep_fault_as_positive_class():
    class Fixed(torch.nn.Module):
        def forward(self, x):
            return torch.tensor([[3., 0.], [3., 0.], [0., 3.], [0., 3.]])
    result, _ = metrics(Fixed(), torch.zeros(4, 10), torch.tensor([0, 1, 1, 1]))
    assert result['accuracy'] == .75
    assert np.isclose(result['recall_fault'], 2 / 3)
    assert result['confusion_matrix'] == [[1, 0], [1, 2]]

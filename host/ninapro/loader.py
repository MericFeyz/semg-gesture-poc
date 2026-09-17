"""Self-contained NinaPro DB2 loader.

Adapted from ``sEMG-gesture-classification/ninapro_db2_loader.py`` so that this
deliverable does not depend on the parent repository. Only the loading logic is
kept; the data location is configurable via ``parent_dir`` and defaults to the
``data/`` folder next to this package.
"""

import os

import numpy as np
import scipy.io

# Variables we absolutely need from each .mat file.
required_variables = ["emg", "restimulus", "rerepetition", "subject", "exercise", "acc"]


def _default_parent_dir():
    # <package>/ninapro/loader.py -> <package>/data
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def load_subjects(subjects_to_load, exercises=(1, 2, 3), parent_dir=None):
    """Load selected variables for the given subjects and exercises.

    Args:
        subjects_to_load: iterable of int subject ids.
        exercises: iterable of int exercise ids (NinaPro DB2 uses 1, 2, 3).
        parent_dir: directory containing ``DB2_s<id>/`` subfolders. Defaults to
            the ``data/`` folder shipped with this package.

    Returns:
        dict keyed by filename (e.g. "S1_E1_A1") mapping to a dict with keys
        ``emg``, ``restimulus``, ``rerepetition``, ``subject``, ``exercise``,
        ``acc``.
    """
    if parent_dir is None:
        parent_dir = _default_parent_dir()

    all_subject_data = {}

    print(f"Loading data from '{parent_dir}' for subjects: {list(subjects_to_load)}")

    for subject_id in subjects_to_load:
        subject_dir_name = f"DB2_s{subject_id}"
        subject_path = os.path.join(parent_dir, subject_dir_name)

        if not os.path.isdir(subject_path):
            print(f"  Warning: directory not found, skipping subject {subject_id}: {subject_path}")
            continue

        mat_files = [
            os.path.join(subject_path, f"S{subject_id}_E{ex}_A1.mat")
            for ex in exercises
        ]

        for file_path in mat_files:
            if not os.path.isfile(file_path):
                print(f"  Warning: file not found, skipping: {file_path}")
                continue

            file_name = os.path.basename(file_path)
            file_key = file_name.replace(".mat", "")
            print(f"  Processing {file_name}")

            try:
                mat_content = scipy.io.loadmat(file_path)
            except Exception as e:
                print(f"  Error loading {file_name}: {e}")
                continue

            selected_data_for_file = {}
            for key in required_variables:
                if key not in mat_content:
                    print(f"    Warning: required variable '{key}' not found in {file_name}")
                    continue

                value = mat_content[key]

                if key in ["restimulus", "rerepetition"] and value.ndim == 2 and value.shape[1] == 1:
                    value = value.ravel()
                elif key in ["subject", "exercise"] and isinstance(value, np.ndarray) and value.shape == (1, 1):
                    value = value[0, 0]

                selected_data_for_file[key] = value

            all_subject_data[file_key] = selected_data_for_file

    print(f"Loaded {len(all_subject_data)} file(s).")
    return all_subject_data

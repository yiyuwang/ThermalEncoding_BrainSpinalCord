#!/usr/bin/env python

'''
util functions 

Yiyu Wang 2025/10/07
'''

import nibabel as nib
import numpy as np
import pandas as pd


import nilearn
from nilearn.masking import apply_mask
from nilearn import plotting
from nilearn.image import math_img
from nilearn.masking import apply_mask
from nilearn.input_data import NiftiMasker
from nilearn import datasets
from warnings import warn

import numpy as np
from nilearn.image import new_img_like, resample_to_img

def detect_and_fill_nan(parc_array):
    """Find all NaN's and replace."""
    if np.isnan(parc_array).any():
        warn("Parcellation array contains NaN values, replacing with 0...")
        parc_array = np.nan_to_num(parc_array)

    return parc_array


def resample_if_needed(source_img, target_img):
    """Check image shapes and resample if not equal."""
    if source_img.shape != target_img.shape:
        warn(
            "Resampling the second parcellation according to the first parcellation"
            "due to different resolutions."
        )
        resample = resample_to_img(source_img, target_img, interpolation="nearest")

    return resample, target_img


def merge_parcellations(parc_one, parc_two):
    """Merge two volumetric nifti parcellations.

    Parameters
    ----------
    parc_one : niimg
        First parcellation. This parcellation gets preference for voxels at
        which parcellations overlap.
    parc_two : niimg
        Second parcellation.

    Returns
    -------
    niimg
        The resulting parcellation after merging parc_one and parc_two.

    """
    parc_two, parc_one = resample_if_needed(parc_two, parc_one)

    # get both parcs as arrays + replace nan's if any
    parc_one_array = detect_and_fill_nan(np.array(parc_one.dataobj))
    parc_two_array = detect_and_fill_nan(np.array(parc_two.dataobj))

    n_roi_one = len(np.unique(parc_one_array[parc_one_array != 0]))
    n_roi_two = len(np.unique(parc_two_array[parc_two_array != 0]))

    # combine the parcellations
    # renumber the second parcellation to avoid overlap
    parc_two_array[parc_two_array != 0] += n_roi_one

    # parcellation one gets preference: only where it is 0 we overwrite values from parcellation 1 with values from parcellation 2, ensuring that for overlap, parcellation 1 stays the same.
    parc_one_array[parc_one_array == 0] += parc_two_array[parc_one_array == 0]

    # check how much overlap there is
    overlap = (parc_one_array != 0) & (parc_two_array != 0)
    overlap_sum = overlap.sum()
    warn(
        f"The parcellations overlap for {overlap_sum} voxels! For these "
        "voxels, labels are always set to the values from 'parc_one'."
        "If this is undesired, reverse the order of the arguments."
    )

    return new_img_like(parc_one, parc_one_array)



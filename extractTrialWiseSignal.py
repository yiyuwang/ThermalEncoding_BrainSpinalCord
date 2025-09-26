#!/usr/bin/env python3
from __future__ import annotations
import math
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import nibabel as nib

try:
    from scipy.io import savemat  # type: ignore
    HAVE_SCIPY = True
except Exception:
    HAVE_SCIPY = False



def load_ev_3col(ev_path: Path) -> np.ndarray:
    rows = []
    with ev_path.open("r") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if len(parts) < 3:
                continue
            rows.append((float(parts[0]), float(parts[1]), float(parts[2])))
    return np.array(rows, dtype=float) if rows else np.zeros((0, 3), dtype=float)

def mean_mask_timeseries(img_4d: nib.Nifti1Image, mask_3d: nib.Nifti1Image) -> np.ndarray:
    data = img_4d.get_fdata(dtype=np.float32)
    mask = mask_3d.get_fdata(dtype=np.float32)
    if data.ndim != 4: raise ValueError("Input image is not 4D.")
    if mask.ndim != 3: raise ValueError("Mask image is not 3D.")
    if tuple(data.shape[:3]) != mask.shape:
        raise ValueError(f"Mask shape {mask.shape} != image spatial shape {data.shape[:3]}.")
    m = mask > 0
    nvox = int(m.sum())
    if nvox == 0: raise ValueError("Mask has zero nonzero voxels.")
    ts = (data * m[..., None]).sum(axis=(0, 1, 2)) / float(nvox)
    return ts

def onset_to_index(onset_sec: float, tr: float, rule: str) -> int:
    if rule == "contain":
        return int(math.floor(onset_sec / tr))
    elif rule == "next":
        return int(math.ceil(onset_sec / tr))
    else:
        raise ValueError("ALIGN_RULE must be 'next' or 'contain'.")

import numpy as np

def round_shift(frac_trs, how="nearest"):
    # Normalize to ndarray
    arr = np.asarray(frac_trs)

    # If someone passed timedeltas, convert to seconds first (or to TRs if that’s your unit)
    if np.issubdtype(arr.dtype, np.timedelta64):
        arr = arr / np.timedelta64(1, 's')

    # Force numeric
    try:
        arr = arr.astype(np.float64)
    except Exception as e:
        raise TypeError(
            f"round_shift expected numeric values; got dtype={arr.dtype}, value={frac_trs!r}"
        ) from e

    # Choose rounding rule
    if how in ("nearest", None, True):
        out = np.rint(arr)
    elif how == "floor":
        out = np.floor(arr)
    elif how == "ceil":
        out = np.ceil(arr)
    else:
        raise ValueError("SHIFT_ROUND must be 'nearest', 'ceil', or 'floor'.")

    # Return Python int for scalar; ndarray[int] otherwise
    return int(out) if out.shape == () else out.astype(int)


def main(HRF_SHIFT_TRS: float, SHIFT_ROUND: str, BRAIN_SPINE: str, MASKS: str) -> None:
    # convert mask str to list of Paths
    MASKS = [Path(MASKS)]
    
    # ============================== CONFIG ====================================
    TR = 2.5                              # seconds
    ALIGN_RULE = "next"                   # 'next' or 'contain'

    # --- NEW: HRF shift and window ---
    # HRF_SHIFT_TRS: float = 1.0            # default: shift by 1 volume
    HRF_SHIFT_SEC: Optional[float] = None # e.g., 2.563; if set, overrides TRS
    # SHIFT_ROUND = "nearest"               # 'nearest' | 'ceil' | 'floor'
    WINDOW_TRS = 5                        # grab this many consecutive TRs
    # ----------------------------------

    SUBJECTS: List[str] = ["sub-101", "sub-102", "sub-103", "sub-106", "sub-108", "sub-110",
            "sub-112", "sub-113", "sub-114", "sub-115", "sub-116", "sub-119",
            "sub-120", "sub-121", "sub-122", "sub-123", "sub-124", "sub-125",
            "sub-128", "sub-130", "sub-131", "sub-132", "sub-135", "sub-136",
            "sub-137", "sub-138", "sub-139", "sub-140"]

    #DERIV_ROOT = Path(
    #    "/home/mkaptan/pain-srvr/Mackeylab/PROJECTS/R01_Simultaneous_Spine_Brain/pilot/BIDS/derivatives/Aim_1_Analysis/derivatives"
    #)

    DERIV_ROOT = Path(
        "derivatives/"
    )


    EVS: Dict[str, Path] = {
        "c464748":  Path("experiment_files/c464748.txt")
    }

    WRITE_TSV = True
    # =========================== END CONFIG ===================================
    # compute final integer TR shift
    if HRF_SHIFT_SEC is not None:
        shift_trs_float = HRF_SHIFT_SEC / TR
    else:
        shift_trs_float = HRF_SHIFT_TRS
    SHIFT_TRS_INT = round_shift(shift_trs_float, SHIFT_ROUND)

    if BRAIN_SPINE == "SPINE":
        FEAT_RELPATH = (
            "{sub}/ses-01spinalcord/"
            "{sub}_ses-01spinalcord_task-heat_acq-ungated_rec-RetroicorSliceTime_bold_mc3_csf_sct2template_smoothed_2_2_5_new_sigmoid_fit_double_gamma.feat"
            "/stats/res4d_meanadded.nii.gz"
        )
        
         
        OUTDIR = Path("Data/Brain_SC_connectivity/matrices/spinal_cord_meanadded")
    else: 
        FEAT_RELPATH = (
            "{sub}/ses-01brain/"
            "{sub}_ses-01brain_task-heat_acq-ungated_rec-RetroicorSliceTime_with_EVs.feat/stats/"
            "res4d_meanadded_normalized.nii.gz"
        )
        OUTDIR = Path("Data/Brain_SC_connectivity/matrices/brain_meanadded")

    # make suffixes for filenames
    if HRF_SHIFT_SEC is not None:
        shift_tag = f"{HRF_SHIFT_SEC:.3f}s_{SHIFT_TRS_INT}TR"
    else:
        shift_tag = f"{HRF_SHIFT_TRS}TR_{SHIFT_TRS_INT}TR"
    win_tag = f"{WINDOW_TRS}TR"

    if not SUBJECTS:
        raise RuntimeError("SUBJECTS list is empty.")
    for cond, evp in EVS.items():
        if not evp.exists():
            raise FileNotFoundError(f"EV file missing for {cond}: {evp}")
    if not MASKS:
        raise RuntimeError("Please list at least one mask in MASKS.")
    OUTDIR.mkdir(parents=True, exist_ok=True)

    # load EVs once
    ev_onsets: Dict[str, np.ndarray] = {}
    n_events: Dict[str, int] = {}
    for cond, evp in EVS.items():
        ev = load_ev_3col(evp)
        ev = ev[(ev[:, 1] > 0) & (ev[:, 2] > 0)]
        ev_onsets[cond] = ev[:, 0] if ev.size else np.array([], dtype=float)
        n_events[cond] = ev_onsets[cond].shape[0]
        if n_events[cond] == 0:
            print(f"[WARN] No valid events found in {cond} ({evp}).")

    # preload masks
    mask_imgs: Dict[str, nib.Nifti1Image] = {}
    for mpath in MASKS:
        if not mpath.exists():
            raise FileNotFoundError(f"Mask not found: {mpath}")
        key = mpath.name.replace(".nii.gz","").replace(".nii","")
        mask_imgs[key] = nib.load(str(mpath))

    conditions = list(EVS.keys())
    for mask_tag, mask_img in mask_imgs.items():
        for cond in conditions:
            onsets = ev_onsets[cond]
            E = n_events[cond]
            S = len(SUBJECTS)
            T = WINDOW_TRS
            data = np.full((S, E, T), np.nan, dtype=float)

            for si, sub in enumerate(SUBJECTS):
                print(f"[INFO] Processing {cond}/{mask_tag} for {sub}...")
                img_path = DERIV_ROOT / FEAT_RELPATH.format(sub=sub)
                if not img_path.exists():
                    print(f"[WARN] Missing 4D for {sub}: {img_path}")
                    continue

                try:
                    img = nib.load(str(img_path))
                    zooms = img.header.get_zooms()
                    if len(zooms) >= 4 and abs(zooms[3] - TR) > 1e-3:
                        print(f"[WARN] {sub}: header TR={zooms[3]:.6f}s != configured TR={TR:.6f}s. Using configured TR.")
                    ts = mean_mask_timeseries(img, mask_img)
                    n_time = ts.shape[0]
                except Exception as e:
                    print(f"[WARN] {sub}: {e}")
                    continue

                for ei, onset in enumerate(onsets):
                    i0 = onset_to_index(float(onset), TR, ALIGN_RULE) + SHIFT_TRS_INT
                    i_last = i0 + (T - 1)
                    if i0 < 0 or i_last >= n_time:
                        continue  # leave NaNs
                    data[si, ei, :] = ts[i0:i_last+1]

            base = f"{cond}__shift-{shift_tag}__win-{win_tag}__{mask_tag}__SxExT"
            np.save(OUTDIR / f"{base}.npy", data, allow_pickle=False)

            if HAVE_SCIPY:
                savemat(
                    OUTDIR / f"{base}.mat",
                    {
                        "data": data,
                        "subjects": np.array(SUBJECTS, dtype=object),
                        "onsets": onsets,
                        "TR": TR,
                        "align": ALIGN_RULE,
                        "mask": mask_tag,
                        "condition": cond,
                        "hrf_shift_trs_float": shift_trs_float,
                        "hrf_shift_trs_int": SHIFT_TRS_INT,
                        "window_trs": WINDOW_TRS,
                        "shift_round": SHIFT_ROUND,
                    },
                )

            if WRITE_TSV:
                rows = []
                for si, sub in enumerate(SUBJECTS):
                    for ei in range(E):
                        vals = data[si, ei, :]
                        rows.append([sub, ei] + [None if np.isnan(v) else float(v) for v in vals])
                import csv
                tsv_path = OUTDIR / f"{base}.tsv"
                with tsv_path.open("w", newline="") as f:
                    w = csv.writer(f, delimiter="\t")
                    w.writerow(["subject", "event"] + [f"v{k}" for k in range(T)])
                    w.writerows(rows)

            print(f"[OK] {cond}/{mask_tag}: saved {base}.npy (shape={data.shape})"
                  f"{' and .mat' if HAVE_SCIPY else ''}{' and .tsv' if WRITE_TSV else ''}")

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "HRF_SHIFT_TRS", help="float"
    )
    parser.add_argument(
        "SHIFT_ROUND", help="'nearest' | 'ceil' | 'floor'"
    )
    parser.add_argument("BRAIN_SPINE", help="'BRAIN' | 'SPINE'")
    parser.add_argument("MASKS", help="str")
    args = parser.parse_args()
    main(args.HRF_SHIFT_TRS, args.SHIFT_ROUND, args.BRAIN_SPINE, args.MASKS)
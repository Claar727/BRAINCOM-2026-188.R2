# Note that ChatGPT has been used to organize and improve the documentation of these
# scripts.

"""
Utility functions for the manuscript-specific first- and second-level fMRI
workflows.

These functions are intentionally tailored to the analyses reported in the
manuscript. Some logic is hard-coded to reflect the exact preprocessing,
confound strategy, and file organization used for those analyses.
"""

from pathlib import Path
from typing import Union, Optional, cast

import numpy as np
from numpy.typing import NDArray
from scipy.stats import t as tdist
from scipy.stats import false_discovery_control
from scipy.io import loadmat
from nibabel.nifti1 import Nifti1Image, Nifti1Header
from nibabel.spatialimages import SpatialImage
from nibabel.loadsave import load


# ============================================================================
# MANUSCRIPT-SPECIFIC PATH SETTINGS
# ============================================================================

# Root directory containing CONN-derived QC outputs used during first-level
# model setup. CONN denoising parameters were imported into the nipype workflow
# to ensure data was denoised using the same regressors. Passing denoised data
# directly to nipype could cause mismatches with degrees of freedom between
# activation and functional connectivity analyses.
CONN_DERIVATIVES_DIR = Path("/path/to/derivatives/conn")

# Root directory where participant-level outlier text files will be written.
FMRIPREP_SUBJECT_DIR = Path("/path/to/fmriprep")


# ============================================================================
# HELPERS
# ============================================================================

def _resolve_single_nifti_path(file_input, label: str) -> Path:
    """
    Resolve a NIfTI input that may be either:
    1. a single path string, or
    2. a two-element list containing both zipped and unzipped versions
       of the same file.

    Parameters
    ----------
    file_input : str | list[str]
        Path or paths returned by DataGrabber.
    label : str
        Descriptive name used in error messages.

    Returns
    -------
    Path
        Path to the unzipped NIfTI file. If only a .gz file is present, it is
        unzipped in place and the uncompressed path is returned.
    """
    import gzip
    import shutil

    if isinstance(file_input, list):
        if len(file_input) != 2:
            raise ValueError(
                f"{label} contains {len(file_input)} paths. Expected either "
                "one path or two paths referring to the zipped and unzipped "
                "versions of the same file."
            )

        resolved_paths = []
        for path_str in file_input:
            path = Path(path_str)
            if path.suffix == ".gz":
                resolved_paths.append(path.parent / path.stem)
            else:
                resolved_paths.append(path)

        if resolved_paths[0] != resolved_paths[1]:
            raise ValueError(
                f"{label} contains two paths that do not resolve to the same "
                f"file: {file_input}"
            )

        return resolved_paths[0]

    path = Path(file_input)

    if path.suffix != ".gz":
        print(f"{label} is already unzipped: {path}")
        return path

    unzipped_path = path.parent / path.stem
    print(f"Unzipping {label}: {path}")

    with gzip.open(path, "rb") as src, open(unzipped_path, "wb") as dst:
        shutil.copyfileobj(src, dst)

    return unzipped_path


# ============================================================================
# FILE PREPARATION
# ============================================================================

def unzip_functional_images(func: Union[str, list], mask: Union[str, list]):
    """
    Ensure that functional and mask NIfTI files are unzipped before passing
    them to SPM.

    Parameters
    ----------
    func : str | list
        Path(s) to the functional image.
    mask : str | list
        Path(s) to the functional mask.

    Returns
    -------
    tuple
        ([[unzipped_func]], unzipped_mask)

    Notes
    -----
    The nested list structure for the functional image is preserved to match
    the expectations of the existing Nipype workflow.
    """
    unzipped_func = _resolve_single_nifti_path(func, label="func")
    unzipped_mask = _resolve_single_nifti_path(mask, label="mask")

    return [[unzipped_func]], unzipped_mask


# ============================================================================
# FIRST-LEVEL MODEL INPUTS
# ============================================================================

def get_subject_info(events, confounds):
    """
    Create the subject_info Bunch passed to Nipype's SpecifyModel and generate
    motion/outlier text files for the manuscript's first-level analyses.

    Parameters
    ----------
    events : str
        Path to a participant's events TSV file.
    confounds : str
        Path to a participant's confounds TSV file.

    Returns
    -------
    tuple
        (subject_info, outlier_file_paths)

    Notes
    -----
    This function intentionally hard-codes the confound strategy and the use of
    CONN-derived scrubbing / non-steady-state / cosine regressors because those
    reflect the exact manuscript analyses.
    """
    import numpy as np
    import pandas as pd
    from nipype.interfaces.base import Bunch
    from scipy.io import loadmat

    # -------------------------------------------------------------------------
    # Task conditions from events.tsv
    # -------------------------------------------------------------------------
    events_tsv = pd.read_table(events)

    conditions = []
    onsets = []
    durations = []

    for trial_type, group_df in events_tsv.groupby("trial_type"):
        conditions.append(trial_type)
        onsets.append(group_df["onset"].tolist())
        durations.append(group_df["duration"].tolist())

    # -------------------------------------------------------------------------
    # Confounds from confounds.tsv
    # -------------------------------------------------------------------------
    # Hard-coded to match the manuscript analyses and the CONN preprocessing
    # strategy used in the paper.
    num_comp_cor_comps = 10
    c_comp_cor_cols = [f"c_comp_cor_0{i}" for i in range(num_comp_cor_comps)]
    w_comp_cor_cols = [f"w_comp_cor_0{i}" for i in range(num_comp_cor_comps)]

    realignment_cols = [
        "trans_x", "trans_x_derivative1",
        "trans_y", "trans_y_derivative1",
        "trans_z", "trans_z_derivative1",
        "rot_x", "rot_x_derivative1",
        "rot_y", "rot_y_derivative1",
        "rot_z", "rot_z_derivative1",
    ]

    confound_names = c_comp_cor_cols + w_comp_cor_cols + realignment_cols

    confounds_tsv_df = pd.read_table(confounds, usecols=confound_names)

    # The first derivative values are NaN in the first row; replace with zero.
    realign_deriv_names = [
        col for col in realignment_cols if "derivative1" in col
    ]
    for realign_col in realign_deriv_names:
        confounds_tsv_df.loc[
            confounds_tsv_df[realign_col].isna(),
            realign_col,
        ] = 0

    confound_values = confounds_tsv_df.T.values.tolist()

    # -------------------------------------------------------------------------
    # Subject ID extraction
    # -------------------------------------------------------------------------
    subject_id = Path(confounds).stem.removesuffix(
        "_task-emotion_desc-confounds_timeseries"
    )

    # -------------------------------------------------------------------------
    # CONN-derived scrubbing regressors
    # -------------------------------------------------------------------------
    conn_subject_func_dir = CONN_DERIVATIVES_DIR / subject_id / "func"

    scrubbing_mat_path = (
        conn_subject_func_dir
        / (
            "scrubbing_"
            f"{subject_id}_task-emotion_"
            "space-MNI152NLin2009cAsym_res-2_desc-preproc_bold.nii."
            "QC_timeseries.mat"
        )
    )
    scrubbing_mat = loadmat(
        scrubbing_mat_path,
        squeeze_me=True,
        struct_as_record=False,
    )["R"]
    scrub_idxs = np.where(scrubbing_mat == 1)[0]

    # Non-steady-state outlier files have appeared with two naming patterns.
    nonsteady_state_mat_path_1 = (
        conn_subject_func_dir
        / (
            f"{subject_id}_task-emotion_"
            "space-MNI152NLin2009cAsym_res-2_desc-preproc_bold."
            "QC_non_steady_state_outlier.mat"
        )
    )
    nonsteady_state_mat_path_2 = (
        conn_subject_func_dir
        / (
            f"{subject_id}_task-emotion_"
            "space-MNI152NLin2009cAsym_res-2_desc-preproc_bold.nii."
            "QC_non_steady_state_outlier.mat"
        )
    )

    if nonsteady_state_mat_path_1.exists():
        nonsteady_state_mat_path = nonsteady_state_mat_path_1
    elif nonsteady_state_mat_path_2.exists():
        nonsteady_state_mat_path = nonsteady_state_mat_path_2
    else:
        raise FileNotFoundError(
            "Could not find a non-steady-state outlier MAT file for "
            f"{subject_id} in {conn_subject_func_dir}"
        )

    nonsteady_state_mat = loadmat(
        nonsteady_state_mat_path,
        squeeze_me=True,
        struct_as_record=False,
    )["R"]
    nonsteady_state_outlier_idxs = np.where(nonsteady_state_mat == 1)[0]

    outlier_idxs = np.array(
        sorted(set(nonsteady_state_outlier_idxs) | set(scrub_idxs))
    )

    subject_output_dir = FMRIPREP_SUBJECT_DIR / subject_id
    subject_output_dir.mkdir(parents=True, exist_ok=True)

    outlier_file_path = (
        subject_output_dir / f"{subject_id}_task-emotion_outliers.txt"
    )
    np.savetxt(outlier_file_path, outlier_idxs.astype(int), fmt="%d")

    outlier_file_paths = [str(outlier_file_path)]

    # -------------------------------------------------------------------------
    # CONN band-pass cosine regressors
    # -------------------------------------------------------------------------
    cosine_paths = [
        path for path in conn_subject_func_dir.iterdir()
        if "cosine" in path.name and "emotion" in path.name
    ]

    if len(cosine_paths) != 1:
        raise ValueError(
            "Expected exactly one cosine MAT file for "
            f"{subject_id}, found {len(cosine_paths)} in "
            f"{conn_subject_func_dir}"
        )

    bpf_cosine_mat = loadmat(
        cosine_paths[0],
        squeeze_me=True,
        struct_as_record=False,
    )["R"]

    bpf_cosine_term_names = []
    bpf_cosine_term_values = []

    for term_idx in range(bpf_cosine_mat.shape[1]):
        bpf_cosine_term_names.append(f"cosine_{term_idx}")
        bpf_cosine_term_values.append(bpf_cosine_mat[:, term_idx].tolist())

    # -------------------------------------------------------------------------
    # Build subject_info Bunch
    # -------------------------------------------------------------------------
    subject_info = [
        Bunch(
            conditions=conditions,
            onsets=onsets,
            durations=durations,
            regressors=bpf_cosine_term_values + confound_values,
            regressor_names=bpf_cosine_term_names + confound_names,
        )
    ]

    return subject_info, outlier_file_paths


# ============================================================================
# SECOND-LEVEL UTILITIES
# ============================================================================

def rm_contrast_niis(contrast_niis: list, subs_w_missing_data: set):
    """
    Remove first-level contrast images belonging to participants with missing
    second-level covariate data.

    Parameters
    ----------
    contrast_niis : list
        List of contrast image paths.
    subs_w_missing_data : set
        Set of participant IDs to exclude.

    Returns
    -------
    list
        Filtered list of contrast image paths.
    """
    missing_sub_dirs = [
        f"_subject_id_{sub_id}" for sub_id in subs_w_missing_data
    ]

    con_niis_w_covar_data = []

    for nii in contrast_niis:
        if not any(
            sub_dir in Path(nii).parts for sub_dir in missing_sub_dirs
        ):
            con_niis_w_covar_data.append(nii)
        else:
            print(f"Removing contrast nifti {nii}")

    return con_niis_w_covar_data


def create_covars_list(
    l2_covars_dir: Union[str, Path],
    l2_covars: list,
    subject_ids: list,
):
    """
    Build the list of covariate dictionaries required by
    spm.MultipleRegressionDesign and identify subjects with missing data.

    Parameters
    ----------
    l2_covars_dir : str | Path
        Directory containing covariate text files and record_id.txt.
    l2_covars : list
        Covariate names to include in the second-level model.
    subject_ids : list
        Ordered participant IDs matching the first-level contrast images.

    Returns
    -------
    tuple
        (covar_dicts_list, subs_w_missing_data)

    Notes
    -----
    Missing values must be explicitly handled before passing data to SPM,
    because SPM does not automatically reconcile NaNs with the image list.
    """
    import sys

    if len(l2_covars) == 1 and l2_covars[0] == "mean":
        return [], set()

    l2_covars_path = Path(l2_covars_dir)
    record_id_path = l2_covars_path / "record_id.txt"

    if not record_id_path.exists():
        print(
            f"File {record_id_path} does not exist. Run the manuscript's "
            "analysis preparation step to create the required covariate text "
            "files."
        )
        sys.exit(1)

    with open(record_id_path, "r", encoding="utf-8") as f:
        record_ids = [val for val in f.read().split("\n") if val != ""]

    if not set(subject_ids).issubset(set(record_ids)):
        sub_min_rec = set(subject_ids) - set(record_ids)
        sys.exit(
            "Set of subject IDs is not a subset of record IDs, which means "
            "at least one subject has imaging data present but their "
            "covariate data was not added to the covariate text files.\n"
            f"Difference between subject IDs and record IDs: {sub_min_rec}"
        )

    subs_w_missing_data = set()
    covar_dicts_list = []

    for covar in l2_covars:
        covar_txt_path = l2_covars_path / f"{covar}.txt"

        if not covar_txt_path.exists():
            sys.exit(
                f"File {covar_txt_path} does not exist. Run the manuscript's "
                "analysis preparation step to create the required covariate "
                "text files."
            )

        with open(covar_txt_path, "r", encoding="utf-8") as f:
            covar_values_str = [val for val in f.read().split("\n") if val != ""]

        covar_values = []

        for sub_id in subject_ids:
            sub_idx = record_ids.index(sub_id)
            covar_value_str = covar_values_str[sub_idx]

            if covar_value_str == "NaN":
                subs_w_missing_data.add(sub_id)
                covar_values.append("NaN")
            else:
                covar_values.append(float(covar_value_str))

        covar_dicts_list.append(
            {
                "name": covar,
                "vector": covar_values,
            }
        )

    subs_w_missing_data_idxs = [
        subject_ids.index(sub_id) for sub_id in subs_w_missing_data
    ]

    for covar_dict in covar_dicts_list:
        covar_dict["vector"] = [
            covar_dict["vector"][i]
            for i in range(len(subject_ids))
            if i not in subs_w_missing_data_idxs
        ]

    return covar_dicts_list, subs_w_missing_data

# ============================================================================
# TWO-SIDED TEST UTILITIES
# ============================================================================

def load_spmT_and_dof(
        t_path: Union[Path, str],
        spm_mat_path: Union[Path, str]
        ) -> tuple[SpatialImage, NDArray, float]:
    """
    Load a T-map NIfTI and its SPM.mat to obtain erdf.

    Returns
    -------
    img : nibabel.Nifti1Image
    data : np.ndarray
    df : float
    """
    # nib.load(...) is typed (in stubs) to return FileBasedImage, which doesn’t
    # declare .get_fdata().
    # At runtime, for NIfTI files it returns a SpatialImage (usually a
    # Nifti1Image) which does have .get_fdata().    
    # Cast as SpatialImage to make type checkers happy.
    img = cast(SpatialImage, load(str(t_path)))
    data = nib_img_to_array(img)
    spm = loadmat(str(spm_mat_path), squeeze_me=True,
                  struct_as_record=False)['SPM']
    df = float(spm.xX.erdf)
    
    return img, data, df


def spmT_neq_zero(t_map: np.ndarray, df: float) -> np.ndarray:
    """
    Two-sided p-values from a single signed T map: p = 2 * sf(|t|).
    I.e., p-values associated with null hypothesis T = 0 and alternative
    T != 0
    """
    
    # Create a single p map by comparing each voxel and taking two times the p-values.
    # The probability of seeing a test statistic as extreme as that observed in either 
    # direction is the probability in the more extreme tail, doubled to cover both sides symmetrically.      
    p = 2.0 * tdist.sf(np.abs(t_map), df)

    # Ensure values above 1 are cipped down to 1 and potential floating point roundings that could be 
    # negative are clipped to 0.    
    p = np.clip(p, 0.0, 1.0)
    
    return p


def spmT1_neq_spmT2(t_pos: np.ndarray, df_pos: float,
                    t_neg: np.ndarray, df_neg: float) -> tuple[np.ndarray, 
                                                               np.ndarray, 
                                                               np.ndarray]:
    """
    Two-sided p = 2 * min(p_pos, p_neg) from paired one-sided maps.
    Returns the combined p, plus p_pos and p_neg for sign decisions.
    I.e., p-values associated with null hypothesis T1 = T2 and alternative
    T1 != T2    
    """
    
    # Convert T-score maps to p-value maps
    p_pos = tdist.sf(t_pos, df_pos)
    p_neg = tdist.sf(t_neg, df_neg)
    
    # Create a single p map by comparing each voxel and taking two times the smaller of the two p-values
    # For example, considering a single voxel, if T is large and positive in Tpos then p_pos would be small
    # and p_neg would be large. The probability of seeing a test statistic as extreme as that observed in 
    # either direction is the probability in the more extreme tail, doubled to cover both sides symmetrically.    
    p_comb = 2.0 * np.minimum(p_pos, p_neg)
    
    # Ensure values above 1 are cipped down to 1 and potential floating point roundings that could be 
    # negative are clipped to 0.      
    p_comb = np.clip(p_comb, 0.0, 1.0)
    
    return p_comb, p_pos, p_neg

def nib_img_to_array(img: SpatialImage) -> np.ndarray:
    """Get data array from nibabel.SpatialImage while preserving on-disk dtype."""

    # Array with dtype matching the on-disk dtype
    # applies scale (no-op for slope=1, inter=0)
    arr = np.asarray(img.dataobj)                     
    
    # ensure exact dtype
    arr = arr.astype(img.get_data_dtype(), copy=False)  

    return arr

def array_to_nifti(template_img: SpatialImage,
                   data: np.ndarray,
                   dtype: Union[np.dtype, type, str]) -> Nifti1Image:
    """Pack a numpy array into a NIfTI using template affine/header."""

    # Copy header from template image and explicitly set data type because otherwise
    # it may retain the data type of the template image which may not be what we want.
    hdr = Nifti1Header.from_header(template_img.header)
    hdr.set_data_dtype(dtype)

    # These two fields define linear rescaling between the bits stored on disk
    # and the values we intend those bits to represent. 
    # I.e., value_we_want = scl_slope * value_in_file + scl_inter
    # Therefore by setting these to 1 and 0 respectively we are saying that the values
    # in the file are the values we want.
    # Nifti1 images use float32 for these fields so we will do the same.
    hdr['scl_slope'] = np.float32(1.0) 
    hdr['scl_inter'] = np.float32(0.0)
    return Nifti1Image(np.asarray(data, dtype=dtype), template_img.affine, hdr)


def build_fdr_sig_mask(p_map: np.ndarray, init_pthr: float,
                       q_thr: float, template_img: SpatialImage, 
                       save_dir_path: Path) -> np.ndarray:
    """
    Build a 3D boolean mask of voxels surviving BH-FDR after an initial
    uncorrected p threshold.
    """
    
    # Conduct initial thresholding. Check if voxels are finite to be safe
    init_mask = (p_map < init_pthr) & np.isfinite(p_map)
    
    # If there are no finite elements that pass then return all zeros.
    if not np.any(init_mask):
        return np.zeros_like(p_map, dtype=bool)
    
    # Get p-values passing initial thresholding
    p_subset = p_map[init_mask]
    
    # Run FDR-correction on these voxels
    q_vals = false_discovery_control(p_subset, method='bh')
    
    # Initialize significance mask
    sig_mask = np.zeros_like(p_map, dtype=bool)
    
    # Make those elements passing initial thresholding that also passed
    # FDR thresholding True and the rest False
    sig_mask[init_mask] = (q_vals < q_thr)

    # Convert mask array to image
    sig_mask_img = array_to_nifti(template_img, 
                                  sig_mask.astype(np.int16), 
                                  dtype=np.int16)    

    # Save significance mask to file
    sig_mask_img.to_filename(save_dir_path / "spmT_two_sided_fdr_thr_mask.nii")
    
    return sig_mask


def spmT_two_sided_t_test(
    init_pthr: float,
    p_fdr_thr: float,
    save_dir: Union[Path, str],
    # Note that a bare * is a separator indicating args before it can be
    # passed positionally or by keyword and args after it must be given by name.
    *,
    # single-map mode (cond != 0)
    T_path: Optional[Union[Path, str]] = None,
    SPM_mat_path: Optional[Union[Path, str]] = None,
    # dual-map mode (cond1 != cond2)
    Tpos_path: Optional[Union[Path, str]] = None,
    Tneg_path: Optional[Union[Path, str]] = None,
    Tpos_SPM_mat_path: Optional[Union[Path, str]] = None,
    Tneg_SPM_mat_path: Optional[Union[Path, str]] = None,
) -> Path:
    """
    Two-sided voxelwise test with initial p-thresholding and BH-FDR,
    supporting both single-map (cond != 0) and dual-map (cond1 != cond2).

    Use cases
    ---------
    1) Single condition vs 0 (two-sided):
       Pass `T_path` and `SPM_mat_path`. The output retains the sign of
       the input T at FDR-significant voxels; zeros elsewhere.

    2) Contrast cond1 != cond2 from dual one-sided maps:
       Pass `Tpos_path`, `Tneg_path`, `Tpos_SPM_mat_path`, and
       `Tneg_SPM_mat_path`. The output carries the signed T: positive
       where p_pos <= p_neg (take Tpos), negative otherwise (take -Tneg);
       zeros elsewhere.

    Parameters
    ----------
    init_pthr : float
        Initial uncorrected two-sided p threshold (e.g., 0.001).
    p_fdr_thr : float
        BH-FDR q-value threshold (e.g., 0.05).
    save_dir : Union[Path, str]
        Directory to save output NIfTI and significant cluster mask.
    T_path, SPM_mat_path : optional
        Inputs for single-map mode (condition != 0).
    Tpos_path, Tneg_path, Tpos_SPM_mat_path, Tneg_SPM_mat_path : optional
        Inputs for dual-map mode (cond1 != cond2).

    Returns
    -------
    pathlib.Path
        Path to thresholded SPM T-score map NIfTI 

    Raises
    ------
    ValueError
        If neither a valid single-map nor dual-map specification is given.
    """
    
    # Convert save_dir to a pathlib Path
    save_dir_path = Path(save_dir)

    # Check which use case we are in
    single_ok = (T_path is not None) and (SPM_mat_path is not None)
    dual_ok = all(v is not None for v in
                  (Tpos_path, Tneg_path, Tpos_SPM_mat_path,
                   Tneg_SPM_mat_path))
    
    # In neither are satisfied throw an error
    if not (single_ok or dual_ok):
        raise ValueError("Provide either (T_path, SPM_mat_path) for single "
                         "condition, or (Tpos_path, Tneg_path, "
                         "Tpos_SPM_mat_path, Tneg_SPM_mat_path) for dual.")
    
    # -------- single-map: cond != 0 (two-sided) --------
    if single_ok and not dual_ok:
        
        # Narrow Optionals -> non-Optional for Pylance type checks
        assert T_path is not None and SPM_mat_path is not None

        # Load spmT image, associated array, and degrees of freedom
        img, t_map, df = load_spmT_and_dof(T_path, SPM_mat_path)
        
        # Convert T-score map to p-value map
        p_map = spmT_neq_zero(t_map, df)
        
        # Build mask indicating which voxels passed both thresholding procedures
        sig_mask = build_fdr_sig_mask(p_map, init_pthr, p_fdr_thr, img, save_dir_path)
        
        # Initialize the output image
        t_out = np.zeros_like(t_map, dtype=np.float32)
        
        # Set T-scores for voxels that passed all thresholding
        t_out[sig_mask] = t_map[sig_mask]
        
        # Convert array back to nifti
        out_img = array_to_nifti(img, t_out, dtype=np.float32)

    # -------- dual-map: cond1 != cond2 (two-sided) --------
    else:

        # Narrow Optionals -> non-Optional for Pylance type checks
        assert (Tpos_path is not None and Tneg_path is not None and
                Tpos_SPM_mat_path is not None and Tneg_SPM_mat_path is not None)

        # Load spmT image, associated array, and degrees of freedom for both conditions
        img_pos, t_pos, df_pos = load_spmT_and_dof(Tpos_path, Tpos_SPM_mat_path)
        img_neg, t_neg, df_neg = load_spmT_and_dof(Tneg_path, Tneg_SPM_mat_path)
        
        # Confirm shapes of images match and affines are close.
        if t_pos.shape != t_neg.shape:
            raise ValueError("Tpos and Tneg shapes differ.")
        aff_pos = np.array(img_pos.header.get_best_affine(), dtype=float, copy=False)
        aff_neg = np.array(img_neg.header.get_best_affine(), dtype=float, copy=False)
        if not np.allclose(aff_pos, aff_neg, rtol=1e-5, atol=1e-6):
            raise ValueError("Tpos and Tneg affines differ.")

        # Create combined p-value map from both spmT maps
        p_comb, p_pos, p_neg = spmT1_neq_spmT2(t_pos, df_pos,
                                            t_neg, df_neg)
        
        # Build mask indicating which voxels passed both thresholding procedures
        sig_mask = build_fdr_sig_mask(p_comb, init_pthr, p_fdr_thr, img_pos, save_dir_path)
        
        # Construct mask indicating which voxels came from which spmT map to 
        # know which will have positive or negative T-scores in the final image
        mask_tpos = (p_pos <= p_neg)
        
        # Initialize the output image
        t_signed = np.zeros_like(p_comb, dtype=np.float32)
        
        # Set T-scores for voxels that passed all thresholding
        t_signed[sig_mask & mask_tpos] = t_pos[sig_mask & mask_tpos]
        t_signed[sig_mask & ~mask_tpos] = -t_neg[sig_mask & ~mask_tpos]
    
        # Convert array back to nifti
        out_img = array_to_nifti(img_pos, t_signed, dtype=np.float32)

    # Save final map
    out_img.to_filename(save_dir_path / "spmT_two_sided_fdr_thr.nii")
        
    return save_dir_path / "spmT_two_sided_fdr_thr.nii"

"""
First-level fMRI analysis workflow using Nipype and standalone SPM12.
Data is assumed to have been organized using BIDScoin version 3.6.3 
and BIDS version 1.6.0.
See Nipype SPM interface docs for more information on workflow nodes
https://nipype.readthedocs.io/en/latest/api/generated/nipype.interfaces.spm.html

This script:
1. Locates preprocessed functional images, events files, confounds files,
   and brain masks for each participant.
2. Builds a first-level GLM for each participant.
3. Optionally includes outlier regressors and spatial smoothing.
4. Estimates user-defined contrasts.
5. Saves contrast images with human-readable names.

Before running:
- Update the settings in the USER SETTINGS section below.
- Confirm that file naming patterns match your dataset.
- Confirm that the contrast definitions match your task design.
"""

from datetime import datetime
from pathlib import Path

import nipype
import nipype.algorithms.modelgen as model
import nipype.interfaces.spm as spm
from nipype import IdentityInterface, DataGrabber, DataSink
from nipype import config as niconfig
from nipype.interfaces.utility import Function
from nipype.pipeline import Node, Workflow
import numpy as np

from utils import (
    get_subject_info,
    unzip_functional_images,
)


# ============================================================================
# USER SETTINGS
# ============================================================================

# ----------------------------------------------------------------------------
# Dataset locations
# ----------------------------------------------------------------------------
# Root directory containing the preprocessed input data organized by subject.
INPUT_DATA_DIR = Path("/path/to/input_data")

# Directory where first-level analysis outputs will be written.
L1_ANALYSIS_DIR = Path("/path/to/l1_analysis")

# Directory for Nipype log files.
LOGS_DIR = Path("/path/to/logs")

# Directory for Nipype crash reports.
CRASH_DIR = Path("/path/to/crash")


# ----------------------------------------------------------------------------
# SPM / MATLAB Runtime settings
# ----------------------------------------------------------------------------
# Path to the standalone SPM12 run script.
SPM_RUN_PATH = Path("/path/to/run_spm12.sh")

# Path to the MATLAB Compiler Runtime used by standalone SPM.
MCR_PATH = Path("/path/to/mcr/v97")

# Directory containing any custom SPM defaults.
SPM_DEFAULTS_PATH = Path(
    "/path/to/directory/containing/my_spm_defaults"
)


# ----------------------------------------------------------------------------
# Workflow identity
# ----------------------------------------------------------------------------
# Unique string used to name the workflow. This can be a timestamp or other
# run identifier, but should not begin with a number once prefixed by "l1_".
RUN_ID = "1700000000"


# ----------------------------------------------------------------------------
# Participants and task
# ----------------------------------------------------------------------------
# Participant IDs without the "sub-" prefix.
SUBJECT_IDS = [
    "001",
    "002",
    "003",
]

# Task label used in file naming.
TASK_NAME = "mytask"

# ----------------------------------------------------------------------------
# Contrast settings
# ----------------------------------------------------------------------------
# List of first-level contrasts to estimate.
# Replace these placeholder values with your real contrasts.
L1_CONTRAST_LIST = [
    # Example:
    # ("negative_gt_neutral", "T", ["Negative", "Neutral"], [1, -1]),
]

# Human-readable names for the contrast images saved by DataSink.
# Must match L1_CONTRAST_LIST in order and length.
L1_CONTRAST_NAMES = [
    # Example:
    # "negative_gt_neutral",
]


# ----------------------------------------------------------------------------
# Cluster / SLURM settings
# ----------------------------------------------------------------------------
MAX_JOBS = len(SUBJECT_IDS)

SBATCH_ARGS = (
    "--time <job time limit> "
    "--cpus-per-task 8 "
    "--account <account name> "
    "--qos <qos name> "
    "--mem <GB RAM per job> "
    "--export=ALL"
)


# ============================================================================
# START ANALYSIS
# ============================================================================

start_time = datetime.now()

config_dict = {
    "execution": {
        "crashdump_dir": str(CRASH_DIR),
        "crashfile_format": "txt",
        "remove_unnecessary_outputs": True,
        "keep_inputs": True,
        "keep_outputs": True,
        "stop_on_first_crash": True,
        "hash_method": "content",
    },
    "logging": {
        "log_directory": str(LOGS_DIR),
        "log_to_file": True,
    },
}
niconfig.update_config(config_dict)

# Configure standalone SPM12.
matlab_cmd = f"{str(SPM_RUN_PATH)} {str(MCR_PATH)} script"
spm.SPMCommand.set_mlab_paths(
    matlab_cmd=matlab_cmd,
    use_mcr=True,
    paths=[str(SPM_DEFAULTS_PATH)],
)

print(f"Running SPM version: {spm.SPMCommand().version}")
print(f"Using Nipype version: {nipype.__version__}")

# Create overall workflow.
l1_analyses = Workflow(name=f"l1_{RUN_ID}")
l1_analyses.base_dir = L1_ANALYSIS_DIR.parent


# ============================================================================
# SUBJECT ITERATION AND FILE GRABBING
# ============================================================================

subject_iterator = Node(
    IdentityInterface(fields=["subject_id"]),
    name="subject_iterator",
)
subject_iterator.iterables = ("subject_id", SUBJECT_IDS)
subject_iterator.inputs.subject_id = SUBJECT_IDS

imagegrabber = Node(
    DataGrabber(
        infields=["subject_id", "task", "desc"],
        outfields=["func", "events", "confounds", "mask"],
    ),
    name="imagegrabber",
)
imagegrabber.inputs.template = "*"

func_pattern = (
    INPUT_DATA_DIR
    / "sub-%s"
    / "func"
    / (
        f"sub-%s_task-%s_"
        "space-MNI152NLin2009cAsym_res-2_desc-%s_bold.nii*"
    )
)
events_pattern = (
    INPUT_DATA_DIR
    / "sub-%s"
    / "func"
    / "sub-%s_task-%s_events.tsv"
)
confounds_pattern = (
    INPUT_DATA_DIR
    / "sub-%s"
    / "func"
    / "sub-%s_task-%s_desc-confounds_timeseries.tsv"
)
mask_pattern = (
    INPUT_DATA_DIR
    / "sub-%s"
    / "func"
    / "sub-%s_task-%s_space-MNI152NLin2009cAsym_res-2_desc-brain_mask.nii*"
)

imagegrabber.inputs.template_args = {
    "func": [["subject_id", "subject_id", "task", "desc"]],
    "events": [["subject_id", "subject_id", "task"]],
    "confounds": [["subject_id", "subject_id", "task"]],
    "mask": [["subject_id", "subject_id", "task"]],
}

imagegrabber.inputs.field_template = {
    "func": str(func_pattern),
    "events": str(events_pattern),
    "confounds": str(confounds_pattern),
    "mask": str(mask_pattern),
}

imagegrabber.inputs.subject_id = SUBJECT_IDS
imagegrabber.inputs.task = TASK_NAME
imagegrabber.inputs.desc = "preproc"
imagegrabber.inputs.sort_filelist = True

l1_analyses.connect(subject_iterator, "subject_id", imagegrabber, "subject_id")


# ============================================================================
# INPUT PREPARATION
# ============================================================================

gunzip_funcs = Node(
    Function(
        input_names=["func", "mask"],
        output_names=["unzipped_func", "unzipped_mask"],  # type: ignore
        function=unzip_functional_images,
    ),
    name="gunzip_funcs",
)

l1_analyses.connect(
    [
        (
            imagegrabber,
            gunzip_funcs,
            [("func", "func"), ("mask", "mask")],
        )
    ]
)

get_subjectinfo = Node(
    Function(
        input_names=["events", "confounds"],
        output_names=["subject_info", "outlier_file_paths"],  # type: ignore
        function=get_subject_info,
    ),
    name="get_subjectinfo",
)

l1_analyses.connect(
    [
        (
            imagegrabber,
            get_subjectinfo,
            [("events", "events"), ("confounds", "confounds")],
        )
    ]
)


# ============================================================================
# MODEL SPECIFICATION
# ============================================================================

l1_specify_model = Node(
    interface=model.SpecifyModel(),
    name="l1_specify_model",
)
l1_specify_model.inputs.input_units = "secs"
l1_specify_model.inputs.time_repetition = 0.8
l1_specify_model.inputs.high_pass_filter_cutoff = -np.inf

l1_analyses.connect(
    [
        (
            get_subjectinfo,
            l1_specify_model,
            [
                ("subject_info", "subject_info"),
                ("outlier_file_paths", "outlier_files"),
            ],
        )
    ]
)

# Smooth data with 6 mm Gaussian kernel
smooth = Node(interface=spm.Smooth(), name="smooth")
smooth.inputs.fwhm = 6
l1_analyses.connect(gunzip_funcs, "unzipped_func", smooth, "in_files")
l1_analyses.connect(
    smooth,
    "out_file",
    l1_specify_model,
    "functional_runs",
)


# ============================================================================
# FIRST-LEVEL DESIGN AND ESTIMATION
# ============================================================================

l1_design = Node(interface=spm.Level1Design(), name="l1_design")
l1_design.inputs.bases = {"hrf": {"derivs": [0, 0]}}
l1_design.inputs.timing_units = "secs"
l1_design.inputs.interscan_interval = 0.8
l1_design.inputs.model_serial_correlations = "FAST"
l1_design.inputs.mask_threshold = "-Inf" # note that this is the default
l1_analyses.connect(gunzip_funcs, "unzipped_mask", l1_design, "mask_image")
l1_analyses.connect(l1_specify_model, "session_info", l1_design, "session_info")

l1_model_estimate = Node(
    interface=spm.EstimateModel(),
    name="l1_model_estimate",
)
l1_model_estimate.inputs.estimation_method = {"Classical": 1}
l1_model_estimate.inputs.write_residuals = False

l1_analyses.connect(
    l1_design,
    "spm_mat_file",
    l1_model_estimate,
    "spm_mat_file",
)


# ============================================================================
# CONTRAST ESTIMATION AND OUTPUTS
# ============================================================================

l1_contrast_estimate = Node(
    interface=spm.EstimateContrast(group_contrast=False),
    name="l1_contrast_estimate",
)
l1_contrast_estimate.inputs.contrasts = L1_CONTRAST_LIST

l1_analyses.connect(
    [
        (
            l1_model_estimate,
            l1_contrast_estimate,
            [
                ("spm_mat_file", "spm_mat_file"),
                ("beta_images", "beta_images"),
                ("residual_image", "residual_image"),
            ],
        )
    ]
)

l1_contrast_datasink = Node(DataSink(), name="datasink")
l1_contrast_datasink.inputs.base_directory = str(L1_ANALYSIS_DIR)

contrast_idxs = [idx + 1 for idx in range(len(L1_CONTRAST_LIST))]
substitutions = []

for idx, name in zip(contrast_idxs, L1_CONTRAST_NAMES):
    substitutions.append((f"con_{idx:04d}", name))

l1_contrast_datasink.inputs.substitutions = substitutions

l1_analyses.connect(
    l1_contrast_estimate,
    "con_images",
    l1_contrast_datasink,
    "con_images",
)


# ============================================================================
# WORKFLOW GRAPHING AND EXECUTION
# ============================================================================

print("Workflow constructed. Writing graphs.")

hier_graph_path = f"{L1_ANALYSIS_DIR}/l1_wf_graph_hierarchical.dot"
exec_graph_path = f"{L1_ANALYSIS_DIR}/l1_wf_graph_exec.dot"

l1_analyses.write_graph(
    graph2use="hierarchical",
    dotfilename=hier_graph_path,
)
l1_analyses.write_graph(
    graph2use="exec",
    dotfilename=exec_graph_path,
)

plugin_args = {
    "max_jobs": MAX_JOBS,
    "sbatch_args": SBATCH_ARGS,
}

print("Running workflow.")
l1_analyses.run(plugin="SLURM", plugin_args=plugin_args)

end_time = datetime.now()
print(f"Runtime: {(end_time - start_time).total_seconds()} seconds.")


"""
Second-level fMRI analysis workflow using Nipype and standalone SPM12.
Data is assumed to have been organized using BIDScoin version 3.6.3 
and BIDS version 1.6.0.
See Nipype SPM interface docs for more information on workflow nodes
https://nipype.readthedocs.io/en/latest/api/generated/nipype.interfaces.spm.html

This script:
1. Collects first-level contrast images for all participants.
2. Removes participants missing required second-level covariate data.
3. Builds a second-level multiple regression model.
4. Estimates a user-defined second-level contrast.

Before running:
- Update the settings in the USER SETTINGS section below.
- Confirm that first-level outputs are stored in the expected directory
  structure.
- Confirm that the second-level contrast and covariates match the intended
  analysis.
"""

from datetime import datetime
from pathlib import Path

import nipype
import nipype.interfaces.spm as spm
from nipype import IdentityInterface, DataGrabber
from nipype import config as niconfig
from nipype.interfaces.utility import Function
from nipype.pipeline import Node, Workflow

from utils import create_covars_list, rm_contrast_niis


# ============================================================================
# USER SETTINGS
# ============================================================================

# ----------------------------------------------------------------------------
# Analysis locations
# ----------------------------------------------------------------------------
# Directory where this second-level analysis will be written.
L2_ANALYSIS_DIR = Path("/path/to/l2_analysis")

# Directory containing Nipype log files.
LOGS_DIR = Path("/path/to/logs")

# Directory containing Nipype crash reports.
CRASH_DIR = Path("/path/to/crash")

# Directory containing first-level contrast images written by the level-one
# workflow datasink. This is the directory that contains per-subject folders.
L1_CON_IMGS_DIR = Path("/path/to/l1_contrast_images")

# Directory containing covariate txt files for second-level analyses.
L2_COVARS_DIR = Path("/path/to/l2_covariates")


# ----------------------------------------------------------------------------
# SPM / MATLAB Runtime settings
# ----------------------------------------------------------------------------
# Path to the standalone SPM12 run script.
SPM_RUN_PATH = Path("/path/to/run_spm12.sh")

# Path to the MATLAB Compiler Runtime used by standalone SPM.
MCR_PATH = Path("/path/to/mcr/v97")

# Directory containing any custom SPM defaults.
SPM_DEFAULTS_PATH = Path(
    "/path/to/directory/containing/my_spm_defaults"
)


# ----------------------------------------------------------------------------
# Participants and task metadata
# ----------------------------------------------------------------------------
# Participant IDs without the "sub-" prefix.
SUBJECT_IDS = [
    "001",
    "002",
    "003",
]


# ----------------------------------------------------------------------------
# First-level output settings
# ----------------------------------------------------------------------------
# Human-readable first-level contrast names produced by the level-one script.
# These should match the files written by the level-one datasink.
L1_CONTRAST_NAMES = [
    "contrast_1",
    "contrast_2",
]


# ----------------------------------------------------------------------------
# Second-level model settings
# ----------------------------------------------------------------------------

# User-defined second-level contrast to estimate.
# Standard SPM/Nipype contrast format:
# (name, stat_type, covariate_names, weights)
L2_CONTRAST = (
    "l2_contrast_name",
    "T",
    ["covariate_name"],
    [1],
)

# The covariate names required for this model. These are passed to
# create_covars_list and should generally correspond to L2_CONTRAST[2].
L2_COVARIATE_NAMES = L2_CONTRAST[2]


# ----------------------------------------------------------------------------
# Cluster / SLURM settings
# ----------------------------------------------------------------------------
SBATCH_ARGS = (
    "--time <job time limit> "
    "--cpus-per-task 8 "
    "--account <account name> "
    "--qos <qos name> "
    "--mem <GB RAM per job> "
    "--export=ALL"
)

MAX_JOBS = 1


# ============================================================================
# START ANALYSIS
# ============================================================================

start_time = datetime.now()

config_dict = {
    "execution": {
        "crashdump_dir": str(CRASH_DIR),
        "crashfile_format": "txt",
        "remove_unnecessary_outputs": True,
        "keep_inputs": True,
        "keep_outputs": True,
        "hash_method": "content",
        "stop_on_first_crash": True,
    },
    "logging": {
        "log_directory": str(LOGS_DIR),
        "log_to_file": True,
    },
}
niconfig.update_config(config_dict)

# Configure standalone SPM12.
matlab_cmd = f"{str(SPM_RUN_PATH)} {str(MCR_PATH)} script"
spm.SPMCommand.set_mlab_paths(
    matlab_cmd=matlab_cmd,
    use_mcr=True,
    paths=[str(SPM_DEFAULTS_PATH)],
)

print(f"Running SPM version: {spm.SPMCommand().version}")
print(f"Using Nipype version: {nipype.__version__}")

# Create workflow for second-level analyses. Use the contrast name so that
# different second-level models can be run without name collisions.
l2_analyses = Workflow(name=L2_CONTRAST[0])
l2_analyses.base_dir = L2_ANALYSIS_DIR
print(f"Results will be written to {l2_analyses.base_dir}")


# ============================================================================
# COLLECT FIRST-LEVEL CONTRAST IMAGES
# ============================================================================

l2_contrast_iterator = Node(
    IdentityInterface(fields=["contrast_name"]),
    name="l2_contrast_iterator",
)
l2_contrast_iterator.iterables = ("contrast_name", L1_CONTRAST_NAMES)
l2_contrast_iterator.inputs.contrast_name = L1_CONTRAST_NAMES

datagrabber = Node(
    DataGrabber(
        infields=["subject_id", "contrast_name"],
        outfields=["contrast_niis"],
    ),
    name="datagrabber",
)
datagrabber.inputs.base_directory = str(L1_CON_IMGS_DIR)
datagrabber.inputs.subject_id = SUBJECT_IDS
datagrabber.inputs.sort_filelist = True

# Example expected path:
# _subject_id_001/contrast_name.nii
dg_template = Path("_subject_id_%s") / "%s.nii"
datagrabber.inputs.template = str(dg_template)

l2_analyses.connect(
    l2_contrast_iterator,
    "contrast_name",
    datagrabber,
    "contrast_name",
)


# ============================================================================
# COVARIATE HANDLING
# ============================================================================

l2_covar_dicts, subs_w_missing_data = create_covars_list(
    L2_COVARS_DIR,
    L2_COVARIATE_NAMES,
    SUBJECT_IDS,
)

print(f"Subs with missing covariate data: {subs_w_missing_data}")

# Remove contrast images from subjects missing required covariate data.
# This avoids dimension mismatches in the second-level model.
rm_con_niis = Node(
    Function(
        input_names=["contrast_niis", "subs_w_missing_data"],
        output_names=["con_niis_w_covar_data"],  # type: ignore
        function=rm_contrast_niis,
    ),
    name="rm_con_niis",
)
rm_con_niis.inputs.subs_w_missing_data = subs_w_missing_data

l2_analyses.connect(datagrabber, "contrast_niis", rm_con_niis, "contrast_niis")


# ============================================================================
# SECOND-LEVEL MODEL SPECIFICATION
# ============================================================================

l2_multiple_reg = Node(
    spm.MultipleRegressionDesign(),
    name="multiple_reg",
)
l2_multiple_reg.inputs.covariates = l2_covar_dicts
l2_analyses.connect(
    rm_con_niis,
    "con_niis_w_covar_data",
    l2_multiple_reg,
    "in_files",
)


# ============================================================================
# MODEL ESTIMATION
# ============================================================================

l2_model_estimate = Node(
    spm.EstimateModel(estimation_method={"Classical": 1}),
    name="l2_model_estimate",
)

l2_analyses.connect(
    l2_multiple_reg,
    "spm_mat_file",
    l2_model_estimate,
    "spm_mat_file",
)


# ============================================================================
# CONTRAST ESTIMATION
# ============================================================================

# Note that "group_contrast" here refers to second-level contrast estimation
# generally and does not necessarily imply a two-group comparison.
l2_contrast_estimate = Node(
    spm.EstimateContrast(group_contrast=True),
    name="l2_contrast_estimate",
)
l2_contrast_estimate.inputs.contrasts = [L2_CONTRAST]

l2_analyses.connect(
    [
        (
            l2_model_estimate,
            l2_contrast_estimate,
            [
                ("spm_mat_file", "spm_mat_file"),
                ("beta_images", "beta_images"),
                ("residual_image", "residual_image"),
            ],
        )
    ]
)


# ============================================================================
# WORKFLOW GRAPHING AND EXECUTION
# ============================================================================

print("Workflow constructed. Writing graphs.")
hier_graph_path = f"{L2_ANALYSIS_DIR}/wf_graph_hierarchical.dot"
exec_graph_path = f"{L2_ANALYSIS_DIR}/wf_graph_exec.dot"

l2_analyses.write_graph(
    graph2use="hierarchical",
    dotfilename=hier_graph_path,
)
l2_analyses.write_graph(
    graph2use="exec",
    dotfilename=exec_graph_path,
)

plugin_args = {
    "max_jobs": MAX_JOBS,
    "sbatch_args": SBATCH_ARGS,
}

print("Running workflow.")
l2_analyses.run(plugin="SLURM", plugin_args=plugin_args)

end_time = datetime.now()
print(f"Runtime: {(end_time - start_time).total_seconds()} seconds.")
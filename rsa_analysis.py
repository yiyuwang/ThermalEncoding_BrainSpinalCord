#!/usr/bin/env python

'''
functions for running RSA analysis

V1 -  2025/03/27
V2 - 2026/12/03
Yiyu Wang

V2: Updated: behavioral (temperature / pain) RSMs can now be built directly from the
behavioral CSVs with `load_behavioral_data`, in the same subject and trial order
as the neural data, without first computing brain-spinal cord correlations.
'''

import os

import glob
import nibabel as nib
import numpy as np
import pandas as pd
import copy

import nilearn
from nilearn.masking import apply_mask
from nilearn import plotting
from nilearn.image import math_img
from nilearn.masking import apply_mask
from nilearn.input_data import NiftiMasker
from scipy.stats import norm

from scipy import stats
from scipy.spatial.distance import pdist, squareform
import statsmodels.formula.api as smf

import seaborn as sns
import matplotlib.pyplot as plt
import pickle
from functools import lru_cache
from sklearn.preprocessing import StandardScaler

PAIN_RATING_CSV = 'Data/pain_ratings_trialwise.csv'
TEMPERATURE_CSV = 'Data/temperature_trials_order.csv'


@lru_cache(maxsize=None)
def _read_csv_cached(path):
    # behavioral CSVs are small and read many times; read each one once
    return pd.read_csv(path)


# load up pain rating
def extract_pain_rating(s, trial_num):
    pain_rating_df = _read_csv_cached(PAIN_RATING_CSV)
    pain_rating = pain_rating_df.loc[trial_num-1, s]
    
    return pain_rating

def scale_ratings(row):
    return row['pain_rating'] / 10


def tertile_pain_rating(rating):
    """
    Convert pain rating (0-10) into three groups:
    0-3 -> 1
    4-6 -> 2
    7-10 -> 3
    """
    if 0 <= rating <= 3:
        return 1
    elif 4 <= rating <= 6:
        return 2
    elif 7 <= rating <= 10:
        return 3
    else:
        raise ValueError("Rating must be between 0 and 10")


def load_behavioral_data(subjects_list, n_trials=24,
                         pain_csv=PAIN_RATING_CSV, temperature_csv=TEMPERATURE_CSV):
    """
    Build a trial-level behavioral table (subject, trial, temperature, pain_rating)
    directly from the behavioral CSVs.

    Rows are ordered exactly as `subjects_list` x trials 1..n_trials, i.e. the same
    order used to build neural RSMs (e.g. f"{s}_trial-{trial}.csv"). Pass the result
    to get_temperature_RSMs / get_pain_RSMs so that RSM i belongs to subjects_list[i]
    and row/column j of every RSM is trial j+1.

    This replaces the use of `preprocess_connectivity_data(brain, spine)` when only
    the behavioral RSMs are needed: no brain/spinal cord files are read and no
    correlations are computed.
    """
    pain_df = pd.read_csv(pain_csv)
    temp_df = pd.read_csv(temperature_csv)

    missing = [s for s in subjects_list if s not in pain_df.columns]
    if missing:
        raise KeyError(f'Subjects not found in {pain_csv}: {missing}')
    if len(pain_df) < n_trials:
        raise ValueError(f'{pain_csv} has {len(pain_df)} rows, expected at least {n_trials}')
    if len(temp_df) < n_trials:
        raise ValueError(f'{temperature_csv} has {len(temp_df)} rows, expected at least {n_trials}')

    rows = []
    for s in subjects_list:
        for trial in range(1, n_trials + 1):
            rows.append({'subject': s,
                         'trial': trial,
                         'temperature': temp_df.loc[trial - 1, 'trial'],
                         'pain_rating': pain_df.loc[trial - 1, s]})
    behav = pd.DataFrame(rows)

    n_missing = behav['pain_rating'].isna().sum()
    if n_missing:
        print(f'Warning: {n_missing} missing pain ratings '
              f'({behav.loc[behav.pain_rating.isna(), ["subject", "trial"]].values.tolist()})')
    return behav


def _subject_order(roi_data, subjects):
    """Subjects to loop over: the given list if provided, else order of appearance."""
    if subjects is None:
        return list(roi_data.subject.unique())
    missing = [s for s in subjects if s not in set(roi_data.subject)]
    if missing:
        raise KeyError(f'Subjects not found in data: {missing}')
    return list(subjects)


def get_activity_RSMs(roi_data):
    activity_RSMs = []
    for s in roi_data.subject.unique():
        sub_data = roi_data[roi_data.subject == s]
        sub_data.drop(columns=['subject', 'temperature', 'trial', 'pain_rating'], inplace=True)
        # similarity trial-wise activity patterns
        activity_RSMs.append(sub_data.transpose().corr())
    return activity_RSMs

def get_temperature_RSMs(roi_data, which_diff='categorical', subjects=None):
    temperature_RSMs = []
    for s in _subject_order(roi_data, subjects):
        sub_data = roi_data[roi_data.subject == s]
        if which_diff == 'categorical':
            temperature_RSM = 1 - (squareform(pdist(sub_data[['temperature']]) > 0).astype(np.int_))
        elif which_diff == 'continuous': # scale to 0, 0.5, 1
            temperature_RSM = 1 - (squareform(pdist(sub_data[['temperature']])))/2
        else:
            raise ValueError(f"which_diff must be 'categorical' or 'continuous', got {which_diff!r}")
        temperature_RSMs.append(temperature_RSM)
        
    return temperature_RSMs 


def get_pain_RSMs(roi_data, metric='euclidean', scale = '01', subjects=None):
    pain_RSMs = []
    for s in _subject_order(roi_data, subjects):
        sub_data = roi_data[roi_data.subject == s].copy()
        if scale == 'raw':
            sub_data.loc[:,'pain_rating'] = sub_data['pain_rating']
            pain_RSM = 10 - (squareform(pdist(sub_data[['pain_rating']], metric=metric)))
        elif scale == '01':
            sub_data.loc[:,'pain_rating'] = sub_data.apply(scale_ratings, axis=1)
            pain_RSM = 1 - (squareform(pdist(sub_data[['pain_rating']], metric=metric)))
        elif scale == 'tertile':
            sub_data.loc[:,'pain_rating'] = sub_data['pain_rating'].apply(tertile_pain_rating)
            pain_RSM = 1 - (squareform(pdist(sub_data[['pain_rating']], metric=metric)))/2    
        else:
            raise ValueError(f"scale must be 'raw', '01' or 'tertile', got {scale!r}")
        
        pain_RSMs.append(pain_RSM) 
    return pain_RSMs


# load up condition (temperature)
def extract_temperature(trial_num):
    condition_df = _read_csv_cached(TEMPERATURE_CSV)
    temperature = condition_df.loc[trial_num-1, 'trial']
    return temperature


def process_roi(i, roi, atlas_img, subjects_list, firstlevel_dir, save_dir):
    print(f'Processing {i} {roi}...')
    roi_mask = math_img(f'img == {i+1}', img=atlas_img)

    df_list = []
    for s in subjects_list:
        for func_path in sorted(glob.glob(f"{firstlevel_dir}/*{s}*stat-z*.nii.gz")):
            reg = func_path.split('reg-')[-1].split('.nii')[0]
            pain_rating = extract_pain_rating(s, int(reg))
            temperature = extract_temperature(int(reg))

            func_img = nib.load(func_path)

            # apply roi mask to func_img
            roi_masked_data = apply_mask(func_img, roi_mask)
            # reduce integer size to be more memory efficient
            roi_masked_data = roi_masked_data.astype(np.float16)
            # create df such that each column is a voxel
            roi_masked_df = pd.DataFrame(roi_masked_data).T
            roi_masked_df.columns = [f'{roi}_{c}' for c in range(len(roi_masked_data))]
            # add the behavioral information
            roi_masked_df['subject'] = s
            roi_masked_df['trial'] = reg
            roi_masked_df['pain_rating'] = pain_rating
            roi_masked_df['temperature'] = temperature
            df_list.append(roi_masked_df)
 
    roi_masked_data_df = pd.concat(df_list, axis=0, ignore_index=True)
    
    # save
    roi_masked_data_df.to_csv(f'{save_dir}/roi-{roi}_data.csv', index=False)


def plot_RSMs(roi_name, save_dir, which_temp_difference='categorical', group=False, rating_scale='tertile'):

    roi_data = pd.read_csv(f'{save_dir}/roi-{roi_name}_data.csv')
    activity_RSMs = get_activity_RSMs(roi_data)
    temperature_RSMs = get_temperature_RSMs(roi_data, which_diff=which_temp_difference)
    pain_RSMs = get_pain_RSMs(roi_data, scale=rating_scale)

    if group:
        this_activity_RSM = np.mean(activity_RSMs, axis=0)
        this_pain_RSM = np.mean(pain_RSMs, axis=0)
        this_temperature_RSM = np.mean(temperature_RSMs, axis=0)
    else:
        this_activity_RSM = activity_RSMs[-2]
        this_pain_RSM = pain_RSMs[-2]
        this_temperature_RSM = temperature_RSMs[-2]

    fig, axes = plt.subplots(1, 3, figsize=(12,3), gridspec_kw={'wspace':0.2})

    for count in [0, 1, 2]:
        if count == 0: 
            sub_RSM, title = this_temperature_RSM, 'Temperature'
        elif count == 1: 
            sub_RSM, title = this_pain_RSM, 'Pain Rating'
        elif count == 2:    
            sub_RSM, title = this_activity_RSM, 'Neural Activity'               

        plt.axes(axes[count])
        sns.heatmap(sub_RSM, square=True, cmap="mako")
        plt.ylim(24,0)
        plt.title(title, fontsize=20)
    # save
    plt.savefig(f'{save_dir}/temperature-{which_temp_difference}_{roi_name}_RSMs.png', bbox_inches='tight')
    plt.show()

def rsa(df, subjects_list, which_temp_difference='categorical', which_fmri = 'beta', metric='euclidean', save_dir = None, roi = "b'7Networks_LH_SomMot_1'", rating_scale='raw'):
    if which_fmri == 'beta':
        roi_data = pd.read_csv(f'{save_dir}/roi-{roi}_data.csv')
        activity_RSMs = get_activity_RSMs(roi_data)
        temperature_RSMs = get_temperature_RSMs(roi_data, which_diff=which_temp_difference)
        pain_RSMs = get_pain_RSMs(roi_data, metric=metric, scale=rating_scale)
    elif which_fmri == 'connectivity':
        activity_RSMs = get_connectivity_RSMs(df, metric=metric)
        temperature_RSMs = get_temperature_RSMs(df, which_diff=which_temp_difference)
        pain_RSMs = get_pain_RSMs(df, metric=metric, scale=rating_scale)


    rsa_df = pd.DataFrame(columns=['subject', 'predictor', 'beta', 'std_beta', 'r_squared'])
    row_idx = 0

    for s_idx, s in enumerate(subjects_list):
        sub_activity = np.array(activity_RSMs[s_idx])
        l_idx = np.tril_indices(sub_activity.shape[0], k=-1)
        sub_activity = sub_activity[l_idx]

        # model RSMs
        sub_temperature = np.array(temperature_RSMs[s_idx][l_idx])
        sub_pain = np.array(pain_RSMs[s_idx][l_idx])

        # run multiple regression
        model_data_raw = pd.DataFrame({'y':sub_activity,
                                  'temperature':sub_temperature,
                                  'pain':sub_pain})
        
        model_raw = smf.ols('y ~ temperature*pain', data=model_data_raw).fit()
        beta_temp_raw = model_raw.params['temperature']
        beta_pain_raw = model_raw.params['pain']
        beta_interaction_raw = model_raw.params['temperature:pain']

        # Standardize predictors
        scaler = StandardScaler()
        model_data_std = model_data_raw.copy()
        model_data_std[['temperature', 'pain']] = scaler.fit_transform(model_data_std[['temperature', 'pain']])

        # Standardized beta and R^2
        model_std = smf.ols('y ~ temperature*pain', data=model_data_std).fit()
        beta_temp_std = model_std.params['temperature']
        r2_temp = model_std.rsquared

        beta_pain_std = model_std.params['pain']
        r2_pain = model_std.rsquared

        beta_interaction_std = model_std.params['temperature:pain']
        r2_interaction = model_std.rsquared

        # Save
        rsa_df.loc[row_idx] = [s, 'temperature', beta_temp_raw, beta_temp_std, r2_temp]
        row_idx += 1

        rsa_df.loc[row_idx] = [s, 'pain', beta_pain_raw, beta_pain_std, r2_pain]
        row_idx += 1

        rsa_df.loc[row_idx] = [s, 'temperature:pain', beta_interaction_raw, beta_interaction_std, r2_interaction]
        row_idx += 1
        

        
    rsa_df.beta = rsa_df.beta.astype('float')
    if which_fmri == 'beta':
        rsa_df['roi'] = f"{roi}"



    return rsa_df


def rsa_mixedlm(df, subjects_list, save_dir, which_temp_difference='categorical', which_fmri = 'beta', metric='euclidean', connectivity_type = 'positive'):
    if which_fmri == 'beta':
        # roi_data = pd.read_csv(f'{save_dir}/roi-{roi}_data.csv')
        roi_data = df
        activity_RSMs = get_activity_RSMs(roi_data)
        temperature_RSMs = get_temperature_RSMs(roi_data, which_diff=which_temp_difference)
        pain_RSMs = get_pain_RSMs(roi_data, metric=metric)
    elif which_fmri == 'connectivity':
        activity_RSMs = get_connectivity_RSMs(df, metric=metric)
        temperature_RSMs = get_temperature_RSMs(df, which_diff=which_temp_difference)
        pain_RSMs = get_pain_RSMs(df, metric=metric)



    model_data_list = []
    for s_idx, s in enumerate(subjects_list):
        sub_activity = np.array(activity_RSMs[s_idx])
        l_idx = np.tril_indices(sub_activity.shape[0], k=-1)
        sub_activity = sub_activity[l_idx]

        # model RSMs
        sub_temperature = np.array(temperature_RSMs[s_idx][l_idx])
        sub_pain = np.array(pain_RSMs[s_idx][l_idx])

        # run multiple regression
        model_data = pd.DataFrame({'y':sub_activity,
                                  'temperature':sub_temperature,
                                  'pain':sub_pain,
                                  'subject': s})
        model_data_list.append(model_data)
    rsa_df = pd.concat(model_data_list)
    results = smf.mixedlm(formula='y ~ temperature*pain', data=rsa_df, groups=rsa_df['subject']).fit()

    return rsa_df, results

def rsa_simple_model_comparison(df, subjects_list, which_temp_difference='categorical', which_fmri = 'beta', metric='euclidean', save_dir = None, roi = "b'7Networks_LH_SomMot_1'", rating_scale='tertile'):
    if which_fmri == 'beta':
        roi_data = pd.read_csv(f'{save_dir}/roi-{roi}_data.csv')
        activity_RSMs = get_activity_RSMs(roi_data)
        temperature_RSMs = get_temperature_RSMs(roi_data, which_diff=which_temp_difference)
        pain_RSMs = get_pain_RSMs(roi_data, metric=metric, scale=rating_scale)
    elif which_fmri == 'connectivity':
        activity_RSMs = get_connectivity_RSMs(df, metric=metric)
        temperature_RSMs = get_temperature_RSMs(df, which_diff=which_temp_difference)
        pain_RSMs = get_pain_RSMs(df, metric=metric, scale=rating_scale)


    # Initialize dataframe
    rsa_df = pd.DataFrame(columns=['subject', 'predictor', 'beta', 'std_beta', 'r_squared'])
    row_idx = 0

    for s_idx, s in enumerate(subjects_list):
        # Dependent variable: lower triangle of subject's activity RSM
        sub_activity = np.array(activity_RSMs[s_idx])
        l_idx = np.tril_indices(sub_activity.shape[0], k=-1)
        sub_activity = sub_activity[l_idx]

        # Independent variables
        sub_temperature = np.array(temperature_RSMs[s_idx][l_idx])
        sub_pain = np.array(pain_RSMs[s_idx][l_idx])

        # dataframe
        model_data_raw = pd.DataFrame({
            'y': sub_activity,
            'temperature': sub_temperature,
            'pain': sub_pain
        })

        # Temperature predictor
        # Raw beta
        model_temp_raw = smf.ols('y ~ temperature', data=model_data_raw).fit()
        beta_temp_raw = model_temp_raw.params['temperature']

        # Standardize predictors
        scaler = StandardScaler()
        model_data_std = model_data_raw.copy()
        model_data_std[['temperature', 'pain']] = scaler.fit_transform(model_data_std[['temperature', 'pain']])

        # Standardized beta and R^2
        model_temp_std = smf.ols('y ~ temperature', data=model_data_std).fit()
        beta_temp_std = model_temp_std.params['temperature']
        r2_temp = model_temp_std.rsquared

        # Save
        rsa_df.loc[row_idx] = [s, 'temperature', beta_temp_raw, beta_temp_std, r2_temp]
        row_idx += 1

        # Pain predictor
        # Raw beta
        model_pain_raw = smf.ols('y ~ pain', data=model_data_raw).fit()
        beta_pain_raw = model_pain_raw.params['pain']

        # Standardized beta and R^2
        model_pain_std = smf.ols('y ~ pain', data=model_data_std).fit()
        beta_pain_std = model_pain_std.params['pain']
        r2_pain = model_pain_std.rsquared

        # Save
        rsa_df.loc[row_idx] = [s, 'pain', beta_pain_raw, beta_pain_std, r2_pain]
        row_idx += 1


    rsa_df.beta = rsa_df.beta.astype('float')
    if which_fmri == 'beta':
        rsa_df['roi'] = f"{roi}"

    return rsa_df

# post hoc t-test
def significant_ttest_df_to_nii(significant_rois, nroi, predictor, which_temp_difference, save_dir):
    if nroi == 4:
        atlas = pickle.load(open(f'masks/spinalcord_quadrant_merged.pkl', 'rb'))
    else:
        atlas = pickle.load(open(f'masks/schaefer{nroi}_network-17_pauli_merged.pkl', 'rb'))
    reformated_labels = [f"{l}" for l in atlas['labels']]
    significant_rois = significant_rois.roi.tolist()
    print(f'Plotting {len(significant_rois)} significant ROIs...')
    roi_idex = [reformated_labels.index(roi) for roi in significant_rois]
    print(roi_idex)
    sig_mask = atlas['map']
    # select significant rois using roi_index
    sig_mask_data = sig_mask.get_fdata()
    sig_mask_data[~np.isin(sig_mask_data, roi_idex)] = 0
    sig_mask_data[sig_mask_data > 0] = 1
    sig_mask = nib.Nifti1Image(sig_mask_data, sig_mask.affine)
    # save 
    nib.save(sig_mask, f'{save_dir}/group_rsa_mask_task-{predictor}_temperature-{which_temp_difference}.nii.gz')
    plotting.plot_roi(sig_mask, draw_cross=False, colorbar=True, title=f'Significant ROIs for {predictor}',view_type='contours')
    plt.show()

    return sig_mask

def make_bar_plot_roi(plot_df, tests, which_temp_difference, my_roi, save_dir, which_p = 'p-bonf', which_beta = 'std_beta', my_color_two=None):
    import matplotlib
    if my_color_two is None:
        my_color_two = ["#E96E6E","#A563D7"]
    
    plt.figure(figsize=(5.5,2.5))
    plt.axvline(x=0, color='k')
    sns.barplot(data=plot_df, y='predictor', x=which_beta, 
                palette=my_color_two,alpha=.8)
    sns.stripplot(data=plot_df, y='predictor', x=which_beta, 
               palette=my_color_two,zorder=0,alpha=.6)
    plt.title(f'{my_roi}', fontsize=18, y=1.05)
    plt.ylabel('')
    plt.xlabel('Beta',fontsize=16)
    plt.yticks(fontsize=13)
    plt.xticks(fontsize=12)

    # add '*'
    # using plot_df values for location of *
    for i in range(tests.shape[0]):
        symbol=''
        if tests[which_p][i] < .05:
            symbol = '*'
        predictor = tests.loc[i, 'predictor']
        max_beta = np.max(plot_df[which_beta])
        plt.text(max_beta + .05, i+.2, symbol, 
                size=20, ha="center", weight='semibold')
    # save
    plt.savefig(f'{save_dir}/group_rsa_temperature-{which_temp_difference}_roi-{my_roi}.png', bbox_inches='tight')
    plt.show()



def preprocess_connectivity_data(brain, spine, connectivity_type = 'positive'):
    # correlate the v0, v1, v2, v3, v4 between brain and spine for each row
    df = pd.DataFrame(columns=['subject', 'event', 'correlation', 'temperature', 'pain_rating'])

    for s in spine.subject.unique():
        spine_sub = spine[spine.subject == s]
        brain_sub = brain[brain.subject == s]

        for e in spine_sub.event.unique(): 
            corr = np.corrcoef(spine_sub.loc[spine_sub.event==e, ['v0', 'v1', 'v2', 'v3', 'v4']], brain_sub.loc[brain_sub.event==e, ['v0', 'v1', 'v2', 'v3', 'v4']])[0, 1]
            if connectivity_type == 'positive':
            # if connectivity is negative, set to 0
                if corr < 0:
                    corr = float(0)
            new_row = {'subject': s, 'event': e, 'correlation': corr}
            df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)


    df['event'] = df['event']+1
    df['temperature']= df['event'].apply(extract_temperature)
    df['pain_rating'] = df[['subject','event']].apply(lambda x: extract_pain_rating(x['subject'], x['event']), axis=1)
    # rename event to trial
    df = df.rename(columns={'event': 'trial'})
    return df

def get_connectivity_RSMs(roi_data, metric = 'euclidean'):
    corr_RSMs = []
    for s in roi_data.subject.unique():
        sub_data = roi_data[roi_data.subject == s]
        corr_RSM = 1- squareform(pdist(sub_data[['correlation']], metric=metric))
        corr_RSMs.append(corr_RSM) 
    return corr_RSMs

def plot_RSMs_withConnectivity(df, save_dir, which_temp_difference='categorical', group=False, id =0, rating_scale='raw'):
    activity_RSMs = get_connectivity_RSMs(df)
    temperature_RSMs = get_temperature_RSMs(df, which_diff=which_temp_difference)
    pain_RSMs = get_pain_RSMs(df, scale=rating_scale)

    if group:
        this_activity_RSM = np.mean(activity_RSMs, axis=0)
        this_pain_RSM = np.mean(pain_RSMs, axis=0)
        this_temperature_RSM = np.mean(temperature_RSMs, axis=0)
    else:
        this_activity_RSM = activity_RSMs[id]
        this_pain_RSM = pain_RSMs[id]
        this_temperature_RSM = temperature_RSMs[id]

    fig, axes = plt.subplots(1, 3, figsize=(12,3), gridspec_kw={'wspace':0.2})

    for count in [0, 1, 2]:
        if count == 0: 
            sub_RSM, title = this_pain_RSM, 'Pain Rating'
        elif count == 1: 
            sub_RSM, title = this_temperature_RSM, 'Temperature'
        elif count == 2:    
            sub_RSM, title = this_activity_RSM, 'brain-spinal cord connectivity'

        plt.axes(axes[count])
        sns.heatmap(sub_RSM, square=True, cmap="mako")
        plt.ylim(24,0)
        plt.title(title, fontsize=20)
    # save
    plt.savefig(f'{save_dir}/temperature-{which_temp_difference}_brain_sc_connectivity_RSMs.png', bbox_inches='tight')
    plt.show()


def make_bar_plot(rsa_df, tests):
    plot_df = rsa_df.copy()
    plt.figure(figsize=(5.5,2.5))
    plt.axvline(x=0, color='k')
    sns.barplot(data=plot_df, y='predictor', x='beta', 
                palette='Set2',alpha=.8)
    sns.stripplot(data=plot_df, y='predictor', x='beta', 
                palette='Set2',zorder=0,alpha=.6)
    plt.title(f'connectivity', fontsize=18, y=1.05)
    plt.ylabel('')
    plt.xlabel('Beta',fontsize=16)
    plt.yticks(fontsize=13)
    plt.xticks(fontsize=12)

    # add '*'
    # using plot_df values for location of *
    for i in range(tests.shape[0]):
        symbol=''
        if tests['p-val'][i] < .05:
            symbol = '*'
        predictor = tests.loc[i, 'predictor']
        max_beta = np.max(plot_df['beta'])
        plt.text(max_beta + .05, i+.2, symbol, 
                size=20, ha="center", weight='semibold')
    # save
    # plt.savefig(f'{save_dir}/group_rsa_temperature-{which_temp_difference}_roi-{my_roi}.png', bbox_inches='tight')
    plt.show()

def parcellate_timeseries(s, masker, brain_res4d_dir, save_dir):
    fmri_data = nib.load(brain_res4d_dir.format(sub=s))
    parcellated_data = masker.fit_transform(fmri_data)
    time_series = pd.DataFrame(parcellated_data, columns=masker.labels)
    time_series.to_csv(f"{save_dir}/{s}_time_series.csv", index=False)
from dataframe_maker import DataFrameMaker
import glob
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import os

"""

    Contents of the data file:
    'global_features', 'cpf_features', 'npf_features', 'vtx_features', 'truth', 'process', 'weight'

"""

# ---------------- Helper Function ---------------- #
def get_valid_bounds(feature, default=None):
    """Get min/max of feature, excluding default values."""
    mask = np.ones_like(feature, dtype=bool)
    if default is not None:
        mask &= (feature != default)
    return float(np.min(feature[mask])), float(np.max(feature[mask]))

# Define epsilon once
epsilon = 0.000
eps_str = f"{epsilon:.3f}"
print("eps: ", eps_str)
epsilon_values = [epsilon]

df_maker = DataFrameMaker()
data_root = "/net/data_cms3a-2/ckuo/DeepJet/FGSM_50/data/large_5_restrict_50files/"

dfs = {}
for eps in epsilon_values:
    print("Make dataframe...")
    paths = sorted(glob.glob(os.path.join(data_root, f"train/{eps_str}", "*.npz")))
    dfs[f"{eps:.3f}"] = df_maker.make_dataframes(paths, trained=True)
    # print(f"eps: {eps:.3f}")
    # print(dfs[f"{eps:.3f}"]['global_features'].tail(5))
    # print(dfs[f"{eps:.3f}"]['global_features'].head(5))

glb = dfs["0.000"]["global_features"]
cpf = dfs["0.000"]["cpf_features"]
npf = dfs["0.000"]["npf_features"]
vtx = dfs["0.000"]["vtx_features"]

results = []

# name of attacked features
global_features_attacked = {
    "jet_pt": 0, "jet_eta": 1,
    "TagVarCSV_trackSumJetEtRatio": 6,
    "TagVarCSV_trackSumJetDeltaR": 7,
    "TagVarCSV_trackSip2dValAboveCharm": 9,
    "TagVarCSV_trackSip2dSigAboveCharm": 10,
    "TagVarCSV_trackSip3dValAboveCharm": 11,
    "TagVarCSV_trackSip3dSigAboveCharm": 12
}

cpf_feature_attacked = {
    "Cpfcan_BtagPf_trackEtaRel": 16, "Cpfcan_BtagPf_trackPtRel": 17, "Cpfcan_BtagPf_trackPPar": 18,
    "Cpfcan_BtagPf_trackDeltaR": 19, "Cpfcan_BtagPf_trackPParRatio": 20, "Cpfcan_BtagPf_trackSip2dVal": 21,
    "Cpfcan_BtagPf_trackSip2dSig": 22, "Cpfcan_BtagPf_trackSip3dVal": 23, "Cpfcan_BtagPf_trackSip3dSig": 24,
    "Cpfcan_BtagPf_trackJetDistVal": 25, "Cpfcan_ptrel": 26, "Cpfcan_drminsv": 27
}

npf_feature_attacked = {
    "Npfcan_ptrel": 416, "Npfcan_deltaR": 417, "Npfcan_drminsv": 420
}

vtx_feature_attacked = {
    "sv_pt": 566, "sv_deltaR": 567, "sv_mass": 568, "sv_dxy": 572, "sv_dxysig": 573, 
    "sv_d3d": 574, "sv_d3dsig": 575, "sv_costhetasvpv": 576, "sv_enratio": 577
}

# ---------------- Process Global ---------------- #
for name, idx in global_features_attacked.items():
    feature = glb[name]
    if name not in ["jet_pt", "jet_eta"]:
        lower, upper = get_valid_bounds(feature, -999)
    else:
        lower, upper = get_valid_bounds(feature, None)
    results.append((idx, lower, upper))

# ---------------- Process CPF/NPF/VTX ---------------- #
def process_candidate_features(block, feature_names, num_features):
    for name, idx in feature_names.items():
        feature_lists = block[name]
        num_candidate = len(block[name][0])
        # flatten candidate
        for i in range(num_candidate):
            feature = np.array([x[i] for x in feature_lists])
            lower, upper = get_valid_bounds(feature, None)
            # print(idx + i*num_features, lower, upper)
            results.append((idx + i*num_features, lower, upper))

# Call processors with proper base indices
process_candidate_features(cpf, cpf_feature_attacked, 16)
process_candidate_features(npf, npf_feature_attacked, 6)
process_candidate_features(vtx, vtx_feature_attacked, 12)

df_bounds = pd.DataFrame(results, columns=["feature_index", "lower_bound", "upper_bound"])
df_bounds.to_csv(data_root+"train_bounds.csv", index=False)
print("Saved to nominal_bounds.csv")

# print(f"precentage out of bound 1: {(np.min(feature1[mask_valid1])/threshold1_1-1)*100}, {(np.max(feature1[mask_valid1])/threshold1_2-1)*100}")
# print(f"precentage out of bound 2: {(np.min(feature2[mask_valid2])/threshold2_1-1)*100}, {(np.max(feature2[mask_valid2])/threshold2_2-1)*100}")
# # print(f"precentage out of bound 3: {(np.min(feature3[mask_valid3])/threshold3_1-1)*100}, {(np.max(feature3[mask_valid3])/threshold3_2-1)*100}")

# # Additional mask for values below threshold, after removing -999
# mask_out_range1 = (feature1 != -999) & ((feature1 < threshold1_1) | (feature1 > threshold1_2))
# mask_out_range2 = (feature2 != -999) & ((feature2 < threshold2_1) | (feature2 > threshold2_2))
# # mask_out_range3 = (feature3 != -999) & ((feature3 < threshold3_1) | (feature3 > threshold3_2))

# # Count values below threshold
# # print(f"Number of {feature1_name} values < {threshold1_1} (excluding default):", np.sum(mask_out_range1))
# # print(f"Number of {feature2_name} values < {threshold2_1} (excluding default):", np.sum(mask_out_range2))
# print("percentage out of bound samples 1: ", np.sum(mask_out_range1)/feature1.shape[0]*100)
# print("percentage out of bound samples 2: ", np.sum(mask_out_range2)/feature2.shape[0]*100)
# # print("percentage out of bound samples 3: ", np.sum(mask_out_range3)/feature3.shape[0]*100)


# check values of dataset, others (lists for candidates)
# Access the relevant columns
# feature1_name = "TagVarCSV_trackSip3dValAboveCharm"
# feature2_name = "TagVarCSV_trackSip3dSigAboveCharm"
# feature1 = dfs["1.000"]["cpf_features"][feature1_name]
# feature2 = dfs["1.000"]["cpf_features"][feature2_name]
# # Flatten all values and stack into one array
# all_vals1 = np.concatenate([arr for arr in feature1 if arr is not None])
# all_vals2 = np.concatenate([arr for arr in feature2 if arr is not None])
# print(feature1.shape)
# print(all_vals1.shape)
# # Compute min and max
# print(f"{feature1_name} min (excluding -999):", np.min(all_vals1))
# print(f"{feature1_name} max (excluding -999):", np.max(all_vals1))

# print(f"{feature2_name} min (excluding -999):", np.min(all_vals2))
# print(f"{feature2_name} max (excluding -999):", np.max(all_vals2))
    

    


# Global features 
global_features = [
    "jet_pt", # 0
    "jet_eta",
    "n_Cpfcand",
    "n_Npfcand",
    "nsv",
    "npv",
    "TagVarCSV_trackSumJetEtRatio",
    "TagVarCSV_trackSumJetDeltaR",
    "TagVarCSV_vertexCategory",
    "TagVarCSV_trackSip2dValAboveCharm",
    "TagVarCSV_trackSip2dSigAboveCharm",
    "TagVarCSV_trackSip3dValAboveCharm",
    "TagVarCSV_trackSip3dSigAboveCharm",
    "TagVarCSV_jetNSelectedTracks",
    "TagVarCSV_jetNTracksEtaRel",
    "class" # 15
]

# CPF features (25 candidates, 16 features each)
cpf_feature_names = [
    f"{feat}_{i}" for i in range(25) for feat in [
        "Cpfcan_BtagPf_trackEtaRel", # 16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256, 272, 288, 304, 320, 336, 352, 368, 384, 400
        "Cpfcan_BtagPf_trackPtRel",
        "Cpfcan_BtagPf_trackPPar",
        "Cpfcan_BtagPf_trackDeltaR",
        "Cpfcan_BtagPf_trackPParRatio",
        "Cpfcan_BtagPf_trackSip2dVal",
        "Cpfcan_BtagPf_trackSip2dSig",
        "Cpfcan_BtagPf_trackSip3dVal",
        "Cpfcan_BtagPf_trackSip3dSig",
        "Cpfcan_BtagPf_trackJetDistVal",
        "Cpfcan_ptrel",
        "Cpfcan_drminsv",
        "Cpfcan_VTX_ass",
        "Cpfcan_puppiw",
        "Cpfcan_chi2",
        "Cpfcan_quality",
    ]
]

# NPF features (25 candidates, 6 features each)
npf_feature_names = [
    f"{feat}_{i}" for i in range(25) for feat in [
        "Npfcan_ptrel", # 416
        "Npfcan_deltaR",
        "Npfcan_isGamma",
        "Npfcan_HadFrac",
        "Npfcan_drminsv",
        "Npfcan_puppiw",
    ]
]

# SV features (5 candidates, 12 features each)
vtx_feature_names = [
    f"{feat}_{i}" for i in range(5) for feat in [
        "sv_pt", # 566
        "sv_deltaR",
        "sv_mass",
        "sv_ntracks",
        "sv_chi2",
        "sv_normchi2",
        "sv_dxy",
        "sv_dxysig",
        "sv_d3d",
        "sv_d3dsig",
        "sv_costhetasvpv",
        "sv_enratio",
    ]
]

# Combine all features into a single list
all_feature_names = global_features + cpf_feature_names + npf_feature_names + vtx_feature_names

# Global features 
global_features = [
    "jet_pt", # 0 r"$p_{T}\,[\text{GeV}]$"
    "jet_eta", # r"$\eta$"
    "n_Cpfcand",# r"$N_{\text{CPF}}$"
    "n_Npfcand", # r"$N_{\text{NPF}}$"
    "nsv", # r"$N_{\text{SV}}$"
    "npv", # r"$N_{\text{PV}}$"
    "gb_trackSumJetEtRatio", # r"$\frac{E_{T,\text{tracks}}}{E_{\text{jet}}}$"
    "gb_trackSumJetDeltaR", # r"$\Delta R(\text{tracks}, \text{jet})$"
    "gb_vertexCategory", # r"$\text{SV category}$"
    "gb_Sip2dVal", # r"$\text{2D SIP [cm] (above charm)}$"
    "gb_Sip2dSig", # r"$\text{2D SIP significance (above charm)}$"
    "gb_Sip3dVal", # r"$\text{3D SIP [cm] (above charm)}$"
    "gb_Sip3dSig", # r"$\text{3D SIP significance (above charm)}$"
    "gb_NSelectedTracks", # r"$N_{\text{tracks(selected)}}$"
    "gb_NTracksEtaRel", # r"$N_{\text{tracks}(\eta_{\text{rel}})}$"
    "class" # 15
]

# CPF features (25 candidates, 16 features each)
cpf_feature_names = [
    f"{feat}_{i}" for i in range(25) for feat in [
        "Cpf_trackEtaRel", # 16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256, 272, 288, 304, 320, 336, 352, 368, 384, 400
        # r"$\eta_{\text{rel}}(\text{track}, \text{jet})\;(\text{CPF 1})$"
        "Cpf_trackPtRel", # r"$p_{T,\text{rel}}(\text{track}, \text{jet})\,[\text{GeV}]\;(\text{CPF 1})$"
        "Cpf_trackPPar", # r"$\hat{p}_{\text{jet}} \cdot \vec{p}_{\text{track}}\,[\text{GeV}]\;(\text{CPF 1})$"
        "Cpf_trackDeltaR", # r"$\Delta R(\text{track}, \text{jet})\;(\text{CPF 1})$"    
        "Cpfcan_BtagPf_trackPParRatio", # r"$\frac{\vec{p}_{\text{track}} \cdot \hat{p}_{\text{jet}}}{|\vec{p}_{\text{track}}|}$ (CPF 3)"
        "Cpf_trackSip2dVal", # r"$\text{2D SIP [cm] (CPF 1)}$"
        "Cpf_trackSip2dSig", # r"$\text{2D SIP significance (CPF 1)}$"
        "Cpf_trackSip3dVal", # r"$\text{3D SIP [cm] (CPF 1)}$"
        "Cpf_trackSip3dSig", # r"$\text{3D SIP significance (CPF 1)}$"
        "Cpf_trackJetDistVal", # r"$\text{distance(track,jet) [cm] (CPF 1)}$"
        "Cpf_ptrel", # r"$\frac{p_{T,\text{track}}}{p_{T,\text{jet}}}$ (CPF 1)"
        "Cpf_drminsv", # r"$\Delta R(\text{track}, \text{SV})$ (CPF 1)"
        "Cpf_VTX_ass", # r"$\text{PV association (CPF 1)}$"
        "Cpf_puppiw",# r"$\text{PUPPI weight (CPF 1)}$"
        "Cpf_chi2", # r"$\chi^2$ of track fit (CPF 1)"
        "Cpf_quality", # r"$\text{quality of track fit (CPF 1)}$"
    ]
]

# NPF features (25 candidates, 6 features each)
npf_feature_names = [
    f"{feat}_{i}" for i in range(25) for feat in [
        "Npf_ptrel", # 416, 422 r"$\frac{p_{T,\text{NPF}}}{p_{T,\text{jet}}} \ (\text{NPF 1})$"
        "Npf_deltaR", # r'$\Delta R(\mathrm{NPF}, \mathrm{jet})\ \mathrm{(NPF~1)}$'
        "Npf_isGamma", # r"$\text{photon identity (NPF 1)}$"
        "Npf_HadFrac", # r'$\frac{E_{\mathrm{HCAL}}}{E}\ \mathrm{(NPF~1)}$'
        "Npf_drminsv", # r'$\Delta R(\mathrm{NPF}, \mathrm{SV})\ \mathrm{(NPF~1)}$'
        "Npf_puppiw", # r"$\text{PUPPI weight (NPF 1)}$"
    ]
]

# SV features (5 candidates, 12 features each)
vtx_feature_names = [
    f"{feat}_{i}" for i in range(5) for feat in [
        "sv_pt", # 566 r"$p_{T,\text{SV}}\,[\text{GeV}] \; (\text{SV 1})$"
        "sv_deltaR", # r'$\Delta R(\mathrm{SV}, \mathrm{jet}) \; (\mathrm{SV}\,1)$'
        "sv_mass", # r'$m_{\mathrm{SV}} \; [\mathrm{GeV}] \; (\mathrm{SV}\,1)$'
        "sv_ntracks", # r'$N_{\mathrm{tracks}, \mathrm{SV}} \; (\mathrm{SV}\,1)$'
        "sv_chi2", # r'$\chi^{2} \; \mathrm{of\; SV\; fit} \; (\mathrm{SV}\,1)$'
        "sv_normchi2", # r'$\frac{\chi^{2}}{\mathrm{dof}} \; \mathrm{of\; SV\; fit} \; (\mathrm{SV}\,1)$'
        "sv_dxy", # r"$\text{2D flight distance [cm] (SV 1)}$"
        "sv_dxysig", # r"$\text{2D flight distance significance (SV 1)}$"
        "sv_d3d", # r"$\text{3D flight distance [cm] (SV 1)}$"
        "sv_d3dsig", # r"$\text{3D flight distance significance (SV 1)}$"
        "sv_costhetasvpv", # r"$\cos\theta(\vec{p}_{SV}, \vec{r}_{PV\to SV})$ (SV 1)"
        "sv_enratio", # r"$\frac{E_{SV}}{E_{jet}}$ (SV 1)"
    ]
]

# Combine all features into a single list
all_feature_names = global_features + cpf_feature_names + npf_feature_names + vtx_feature_names

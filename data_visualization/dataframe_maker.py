import pandas as pd
import numpy as np

class DataFrameMaker:

    def __init__(self):
        
        self.feature_columns = {
            'global_features': [
                "jet_pt",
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
            ],
            'cpf_features': [
                "Cpfcan_BtagPf_trackEtaRel",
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
            ],
            'npf_features': [
                "Npfcan_ptrel",
                "Npfcan_deltaR",
                "Npfcan_isGamma",
                "Npfcan_HadFrac",
                "Npfcan_drminsv",
                "Npfcan_puppiw",
            ],
            'vtx_features': [
                "sv_pt",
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
            ],
            'truth': [
                "class"
            ]

        }

    def make_dataframes(self, file_paths, trained=False):

        if not trained:

            dfs = {
            'global_features': pd.DataFrame(),
            'cpf_arr': pd.DataFrame(),
            'npf_arr': pd.DataFrame(),
            'vtx_arr': pd.DataFrame(),
            'truth': pd.DataFrame(),
            }


            for file_path in file_paths:

                data = np.load(file_path)
                
                df_file = pd.DataFrame(data['global_features'])  
                dfs['global_features'] = pd.concat([dfs['global_features'], df_file], ignore_index=True)

                first_candidate_data = {field: data['cpf_arr'][field][:, 0] for field in data['cpf_arr'].dtype.names}
                df_file = pd.DataFrame(first_candidate_data)
                dfs['cpf_arr'] = pd.concat([dfs['cpf_arr'], df_file], ignore_index=True)

                first_candidate_data = {field: data['npf_arr'][field][:, 0] for field in data['npf_arr'].dtype.names}
                df_file = pd.DataFrame(first_candidate_data)
                dfs['npf_arr'] = pd.concat([dfs['npf_arr'], df_file], ignore_index=True)

                first_candidate_data = {field: data['vtx_arr'][field][:, 0] for field in data['vtx_arr'].dtype.names}
                df_file = pd.DataFrame(first_candidate_data)
                dfs['vtx_arr'] = pd.concat([dfs['vtx_arr'], df_file], ignore_index=True)

                df_file = pd.DataFrame(data['truth'])  
                dfs['truth'] = pd.concat([dfs['truth'], df_file], ignore_index=True)

            return dfs

        else:

            dfs = {key: pd.DataFrame() for key in self.feature_columns}

            for file_path in file_paths:
                data = np.load(file_path)

                for feature_name, columns in self.feature_columns.items():
                    if feature_name == 'global_features' or feature_name == 'truth':
                        
                        df_file = pd.DataFrame(data[feature_name], columns=columns)
                    else:
                        # For cpf, npf, and vtx features, extract the first candidate
                        # print(feature_name)
        
                        feature_data = data[feature_name][:, :, :]
                        df_file = pd.DataFrame({col: feature_data[:, :, i].tolist() for i, col in enumerate(columns)})
                    
                    dfs[feature_name] = pd.concat([dfs[feature_name], df_file], ignore_index=True)

            # merge the class into global feature
            dfs['global_features']['class'] = dfs['truth']
            del dfs['truth']

            return dfs




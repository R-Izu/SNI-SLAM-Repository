#!/bin/bash
# R67 §3-5 の 1：本研究の参照の作り方で、CRASLAB の IFC 全体のキャッシュを作る（config は r67_trial.py config が書く。sni-slam → bim-ifc）。**回す前に commit する。**
source /opt/miniconda/3/etc/profile.d/conda.sh
cd ~/rizu/SNI-SLAM
conda activate sni-slam && python -W ignore Registration/scripts/r67/r67_trial.py config
conda activate bim-ifc && python -W ignore Registration/scripts/ifc_export.py --ifc ~/rizu/craslab/craslabbim.ifc --config ~/rizu/craslab/r67_config.yaml --out ~/rizu/craslab/craslab_ifc_ref.npz

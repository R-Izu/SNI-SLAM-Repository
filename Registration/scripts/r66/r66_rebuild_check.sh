#!/bin/bash
# R66 §3-2：既定（--frame-start-frac 0.0、--frame-end-frac 1.0）で m3_cor_b を作り直し、今のメッシュと一致するかを確かめる（R52 §2 と同じ）。**回す前に commit する。**
# 引数は run_tsdf_bigscenes.sh・R52 と同じ（TSDF --voxel 0.04 --frame-stride 2、投影 --frame-stride 8）。出力 ~/rizu/r66_data/rebuild_m3_cor_b/
source /opt/miniconda/3/etc/profile.d/conda.sh && conda activate sni-slam
cd ~/rizu/SNI-SLAM; s=m3_cor_b; o=~/rizu/r66_data/rebuild_$s; mkdir -p $o
python -W ignore tools/realdata/tsdf_fusion.py --scene-dir data/realdata/$s --config configs/RealData/_D/$s.yaml --out $o/final_mesh_semantic.ply --voxel 0.04 --frame-stride 2 2>&1 | tail -1
python -W ignore tools/realdata/project_labels_to_mesh.py --mesh $o/final_mesh_semantic.ply --scene-dir data/realdata/$s --config configs/RealData/_D/$s.yaml --out $o/final_mesh_semantic_projected.ply --frame-stride 8 2>&1 | tail -1
python - <<PY
import open3d as o3d, numpy as np
for name in ("final_mesh_semantic.ply", "final_mesh_semantic_projected.ply"):
    a = o3d.io.read_triangle_mesh("output/RealData/_TSDF/$s/run1/mesh/" + name); b = o3d.io.read_triangle_mesh("$o/" + name)
    for k in ("vertices", "triangles", "vertex_colors", "vertex_normals"):
        A, B = np.asarray(getattr(a, k)), np.asarray(getattr(b, k))
        print(name, k, A.shape, B.shape, "equal" if A.shape == B.shape and np.array_equal(A, B) else ("max|diff| %.3e" % np.abs(A - B).max() if A.shape == B.shape else "shape differs"))
PY

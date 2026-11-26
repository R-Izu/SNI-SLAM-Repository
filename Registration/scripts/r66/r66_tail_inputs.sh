#!/bin/bash
# R66 §3-2：実データ 4 スキャン × 撮影の後半の f = 0.2・0.4・0.6・0.8 の入力を作る（sni-slam の環境）。**回す前に commit する。**
# R52 と同じ引数（① TSDF --voxel 0.04 --frame-stride 2、② 投影 --frame-stride 8）に、--frame-start-frac s（s = 1 − f を 10 進の文字列で渡す：0.8・0.6・0.4・0.2）だけ足す。
# 使うフレームは range(floor(n s), n, stride)。出力：output/RealData/_TSDF/<scene>/r66_tail_f<f>/mesh/final_mesh_semantic{,_projected}.ply と *_report.json
# 使い方：bash r66_tail_inputs.sh <scene>（スキャンごとに別のプロセスで回す）
source /opt/miniconda/3/etc/profile.d/conda.sh && conda activate sni-slam
cd ~/rizu/SNI-SLAM; s=$1
for pair in 0.2:0.8 0.4:0.6 0.6:0.4 0.8:0.2; do
  f=${pair%%:*}; st=${pair##*:}; tag=$(echo $f | tr . p); o=output/RealData/_TSDF/$s/r66_tail_f$tag/mesh
  [ -f $o/final_mesh_semantic_projected.ply ] && continue
  mkdir -p $o
  python -W ignore tools/realdata/tsdf_fusion.py --scene-dir data/realdata/$s --config configs/RealData/_D/$s.yaml \
      --out $o/final_mesh_semantic.ply --voxel 0.04 --frame-stride 2 --frame-start-frac $st 2>&1 | tail -1
  python -W ignore tools/realdata/project_labels_to_mesh.py --mesh $o/final_mesh_semantic.ply --scene-dir data/realdata/$s \
      --config configs/RealData/_D/$s.yaml --out $o/final_mesh_semantic_projected.ply --frame-stride 8 --frame-start-frac $st 2>&1 | tail -1
  echo "$s f$tag done"
done
echo "$s inputs done"

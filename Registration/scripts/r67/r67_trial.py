"""R67 §3-5：IFC ローダで読み、1 試行を通す（sni-slam の環境、ブランチ `exp/r67`）。**回す前に commit する。方式のパラメータ・既定は変えない。**

- 参照：R49 の完全な方式の config（`r49_run.config("real", "m3_cor_a__E2", "full")`）の reference の指定のうち、path を `craslabbim.ifc`、cache_path を
  `~/rizu/craslab/craslab_ifc_ref.npz`、spaces・storeys を空（IFC 全体）にしたもの。keep_classes・inner_only・n_points・space_margin_m は R49 のまま。
  キャッシュは bim-ifc の環境で `ifc_export.py --ifc … --config <この config> --out <cache_path>` が作る（本研究の参照の作り方。`r67_ref_cache.sh`）
- 読み込み：`io_utils.load_reference_cloud(cfg)`。クラスごとの点の数。エラーはそのまま写す（§4 S4）
- 点群のクラスの写し（名前が一致するものだけ）：CRASLAB 3 wall→壁、2 floor→床、1 ceiling→天井、4 door→扉、5 window→窓、それ以外→背景
- 1 試行：source は §3-2 の 2 cm の間引き（`craslab_v2cm.ply`）から `np.random.default_rng(0).choice(n, 200000, replace=False)`。
  クラスの色（`labels.LABEL_COLORS`）で `points_ply` に書き、R49 の source の読み込み（`points_ply`）で読む。参照は上の IFC 全体。
  方式は R49 の完全（`proposed`、config はこのまま、source と reference だけ差し替え）、P は単位行列（条件 B）
- 出すもの：最終の変換、e_R（単位行列との回転の差）、点の誤差（source の点 x で sqrt(mean |T x − x|²)）、経過の時間、各段階の候補の数（gen・short・after_icp）
出力：`~/rizu/craslab/r67_trial.json`
使い方：python r67_trial.py config（キャッシュを作るための config を書く）／ run
"""
import copy, json, os, sys, time, traceback
import numpy as np
import yaml

REPO = os.path.expanduser("~/rizu/SNI-SLAM")
for p in ("Registration", "Registration/scripts", "Registration/scripts/r49"):
    sys.path.insert(0, os.path.join(REPO, p))
os.chdir(REPO)
import r49_run as RR                                            # noqa: E402

C = os.path.expanduser("~/rizu/craslab")
MAP = {3: "wall", 2: "floor", 1: "ceiling", 4: "door", 5: "window"}
NAMES = {0: "unassigned", 6: "desk", 7: "chair", 8: "cabinet", 9: "mobile cabinet", 10: "shelf", 11: "vents", 12: "water tank", 13: "bin", 14: "box", 15: "board",
         16: "computer", 17: "screen", 18: "printer", 19: "vest", 20: "switch", 21: "paper dispenser", 22: "alcohol dispenser", 23: "cable", 24: "phone",
         25: "robot", 26: "water kettle", 27: "stairs", 28: "ladder", 29: "oil heater", 30: "divider", 31: "hanger", 32: "fan", 33: "water dispenser"}


def cfg():
    c = copy.deepcopy(RR.config("real", "m3_cor_a__E2", "full"))
    c["reference"] = dict(c["reference"], path=C + "/craslabbim.ifc", cache_path=C + "/craslab_ifc_ref.npz", spaces=[], storeys=[])
    c["source"] = {"type": "points_ply", "mesh_path": C + "/craslab_src200k.ply"}
    return c


def write_config():
    yaml.safe_dump(cfg(), open(C + "/r67_config.yaml", "w"), sort_keys=False, allow_unicode=True); print(C + "/r67_config.yaml")


def run():
    from regbim import io_utils, metrics
    from regbim.labels import LABEL_COLORS, NAME_TO_ID
    from regbim.methods import get_method
    sys.path.insert(0, os.path.join(REPO, "Registration/scripts/r67"))
    from r67_align import read_ply
    import open3d as o3d
    c = cfg(); res = {"reference_spec": c["reference"]}
    try:
        dst = io_utils.load_reference_cloud(c)
    except Exception:
        res["loader_error"] = traceback.format_exc(); json.dump(res, open(C + "/r67_trial.json", "w"), indent=1); print(res["loader_error"]); return
    res["reference_by_class"] = {k: int((dst.labels == v).sum()) for k, v in NAME_TO_ID.items()}; res["reference_n"] = int(len(dst.points))
    P, L = read_ply()
    lab = np.array([NAME_TO_ID[MAP[x]] if x in MAP else NAME_TO_ID["background"] for x in range(64)])[L]
    res["not_mapped"] = {"%d %s" % (k, NAMES.get(k, "?")): int((L == k).sum()) for k in np.unique(L) if k not in MAP}
    res["mapped"] = {"%d→%s" % (k, MAP[k]): int((L == k).sum()) for k in MAP}
    idx = np.random.default_rng(0).choice(len(P), 200000, replace=False)
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P[idx])); pc.colors = o3d.utility.Vector3dVector(LABEL_COLORS[lab[idx]] / 255.0)
    o3d.io.write_point_cloud(c["source"]["mesh_path"], pc)
    src = io_utils.load_source_cloud(c)
    res["source_by_class"] = {k: int((src.labels == v).sum()) for k, v in NAME_TO_ID.items()}
    meth = get_method("proposed"); t0 = time.perf_counter()
    T = np.asarray(meth.register(src, dst, c), dtype=np.float64); dt = time.perf_counter() - t0
    R, t, s = metrics.decompose_sim3(T)
    y = metrics.apply_sim3(T, src.points)
    pd_, yd = meth.last_plan_diag, meth.last_yaw_diag
    res.update(T_est=T.tolist(), scale=float(s), eR_deg=float(metrics.rotation_error_deg(R, np.eye(3))), point_rms_m=float(np.sqrt(((y - src.points) ** 2).sum(1).mean())),
               time_s=dt, n_gen=len(pd_["stage_candidates"]), n_short=len(pd_["stage_candidates"]), n_after_icp=len(yd["candidate_T"]), scores=yd["candidate_scores"],
               diag={"gen": [x["T_gen"] for x in pd_["stage_candidates"]], "short": [x["T_short"] for x in pd_["stage_candidates"]], "after_icp": yd["candidate_T"]})
    json.dump(res, open(C + "/r67_trial.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "diag"}, indent=1))


if __name__ == "__main__":
    {"config": write_config, "run": run}[sys.argv[1]]()

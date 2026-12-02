"""R67 §3-3・§3-4 の 1：CRASLAB の IFC の中身と、面から点への標本化（bim-ifc の環境、ブランチ `exp/r67`）。**回す前に commit する。位置合わせは回さない。**

- 中身：スキーマ、長さの単位（`ifc_export.length_scale_to_m`）、作成ソフト（`IfcApplication` と、ファイルの見出しの FILE_NAME）、
  実体の数（全種類と、指示書の 9 種類。`IfcSlab`・`IfcCovering` は PredefinedType 別）、階（名前・標高。標高はファイルの単位のまま）、
  `IfcSpace`（Name・LongName・階・床面積。床面積は数量（`IfcElementQuantity` の面積）があればその値、無ければ `ifc_export.space_records` の占有セルの面積）
- 標本化：R63 と同じ `ifc_export.build_ifc_cloud(IFC, class_map, 5,000,000, seed 0, keep_classes = 壁・床・天井・扉・窓)`。
  class_map は R49 の config の `classes.ifc_class_map` と同じもの（`~/rizu/conslam/out/class_map.json`）
- 図用に、`IfcSpace` の占有セルの重心も書く
出力：`~/rizu/craslab/ifc_info.json`、`~/rizu/craslab/craslab_ifc_dense5m_n.npz`（points・labels・normals）
"""
import json, os, sys
from collections import Counter
import numpy as np

REPO = os.path.expanduser("~/rizu/SNI-SLAM")
sys.path.insert(0, os.path.join(REPO, "Registration", "scripts"))
import ifcopenshell                                             # noqa: E402
import ifc_export as X                                          # noqa: E402

C = os.path.expanduser("~/rizu/craslab"); IFC = C + "/craslabbim.ifc"


def area_quantity(sp):
    for rel in getattr(sp, "IsDefinedBy", []) or []:
        if rel.is_a("IfcRelDefinesByProperties"):
            pd = rel.RelatingPropertyDefinition
            if pd.is_a("IfcElementQuantity"):
                for q in pd.Quantities:
                    if q.is_a("IfcQuantityArea") and "Floor" in (q.Name or ""):
                        return {"name": q.Name, "value": float(q.AreaValue)}
    return None


def main():
    f = ifcopenshell.open(IFC)
    info = {"schema": f.schema, "unit": X.length_scale_to_m(f),
            "applications": [{"name": a.ApplicationFullName, "version": a.Version, "identifier": a.ApplicationIdentifier} for a in f.by_type("IfcApplication")],
            "header_file_name": {k: getattr(f.header.file_name, k, None) for k in ("name", "originating_system", "preprocessor_version", "time_stamp")}}
    info["products_by_type"] = dict(Counter(p.is_a() for p in f.by_type("IfcProduct")))
    want = ["IfcWall", "IfcWallStandardCase", "IfcSlab", "IfcCovering", "IfcDoor", "IfcWindow", "IfcColumn", "IfcSpace", "IfcBuildingStorey"]
    info["counts"] = {}
    for t in want:
        try:
            els = [e for e in f.by_type(t) if e.is_a() == t]
        except RuntimeError:
            els = []
        info["counts"][t] = len(els)
        if t in ("IfcSlab", "IfcCovering"):
            info["counts"][t + "_by_PredefinedType"] = dict(Counter(str(getattr(e, "PredefinedType", None)) for e in els))
    info["storeys"] = [{"name": s.Name, "elevation_file_unit": (float(s.Elevation) if s.Elevation is not None else None)} for s in f.by_type("IfcBuildingStorey")]
    st = X.storey_of(f)
    recs = X.space_records(f); spaces = []
    for r in recs:
        sp = f.by_id(r["id"])
        e = {"id": r["id"], "Name": r.get("Name"), "LongName": r.get("LongName"), "storey": st.get(r["id"]), "quantity_area": area_quantity(sp),
             "footprint_area_m2": r.get("footprint_area_m2"), "extent_m": r.get("extent_m"), "z_range_m": r.get("z_range_m"), "error": r.get("error")}
        if "_cells" in r:
            e["centroid_xy"] = ((r["_cells"].mean(0) + 0.5) * r["_cell_size"]).tolist()
        spaces.append(e)
    info["spaces"] = spaces
    cm = json.load(open(os.path.expanduser("~/rizu/conslam/out/class_map.json")))
    res = X.build_ifc_cloud(IFC, cm, 5000000, spaces=None, storeys=None, seed=0, keep_classes=["wall", "floor", "ceiling", "door", "window"])
    np.savez_compressed(C + "/craslab_ifc_dense5m_n.npz", points=np.asarray(res["points"], dtype=np.float32), labels=np.asarray(res["labels"]),
                        normals=np.asarray(res["normals"], dtype=np.float32))
    info["dense"] = {"n_points": int(len(res["points"])), "by_class": {int(k): int(v) for k, v in zip(*np.unique(res["labels"], return_counts=True))},
                     "bbox_min": np.asarray(res["points"]).min(0).tolist(), "bbox_max": np.asarray(res["points"]).max(0).tolist()}
    json.dump(info, open(C + "/ifc_info.json", "w"), indent=1, ensure_ascii=False, default=str)
    print(json.dumps({k: v for k, v in info.items() if k not in ("spaces",)}, indent=1, ensure_ascii=False, default=str)[:4000])
    print("spaces", len(spaces), [(s["Name"], s["LongName"], s["storey"], s["footprint_area_m2"]) for s in spaces][:40])


if __name__ == "__main__":
    main()

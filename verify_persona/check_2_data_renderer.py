"""Tier 2: Yelp data files load and the renderer maps ids correctly.

No heavy deps (only json/pickle). Confirms the feature-id space the env uses
(kg.G['feature'], 0..589) matches the renderer's label map, and that item cards
round-trip from the same feature_index the kg stores.
"""

import json
import os
import pickle

from _common import setup, check, summarize


def run():
    root = setup()
    print("[check_2] data files & renderer")
    from persona.card_renderer import get_renderer
    from utils import DATA_DIR, TMP_DIR, YELP_STAR

    data_dir = DATA_DIR[YELP_STAR]
    gen = os.path.join(data_dir, "Graph_generate_data")
    renderer = {}
    kg_box = {}

    def files_load():
        for fn in ("second-layer_oringinal_tag_map.json", "item_dict-original_tag.json"):
            with open(os.path.join(gen, fn), encoding="utf-8") as f:
                json.load(f)
        assert os.path.exists(os.path.join(TMP_DIR[YELP_STAR], "kg.pkl")), "kg.pkl missing"

    def id_space_matches():
        renderer["r"] = get_renderer(YELP_STAR, data_dir)
        with open(os.path.join(TMP_DIR[YELP_STAR], "kg.pkl"), "rb") as f:
            kg_box["kg"] = pickle.load(f)
        n_feat = len(kg_box["kg"].G["feature"])
        n_label = len(renderer["r"].id_to_label)
        print(f"        kg features={n_feat}, renderer labels={n_label}")
        assert n_feat == n_label == 590, (n_feat, n_label)

    def labels_correct():
        r = renderer["r"]
        assert r.feature_card(583) == {"id": 583, "label": "Piano Bars", "type": "category"}
        assert r.feature_card(217)["label"] == "4 stars" and r.feature_card(217)["type"] == "stars"
        assert r.feature_card(220)["type"] == "price"
        assert r.feature_card(0)["type"] == "city"

    def item_roundtrip():
        r = renderer["r"]
        kg = kg_box["kg"]
        with open(os.path.join(gen, "item_dict-original_tag.json"), encoding="utf-8") as f:
            item_dict = json.load(f)
        checked = 0
        for iid in list(kg.G["item"].keys())[:25]:
            fidx = item_dict[str(iid)]["feature_index"]
            assert sorted(kg.G["item"][iid]["belong_to"]) == sorted(fidx), iid
            cats = [r.feature_card(f)["label"] for f in fidx
                    if r.feature_card(f)["type"] == "category"]
            assert r.item_card(iid)["attributes"] == cats, iid
            checked += 1
        print(f"        round-tripped {checked} items")

    results = [
        ("yelp files load", check("yelp files load", files_load)),
        ("id space == 590", check("id space == 590", id_space_matches)),
        ("feature labels", check("feature labels", labels_correct)),
        ("item card round-trip", check("item card round-trip", item_roundtrip)),
    ]
    return summarize(results, "check_2 data/renderer")


if __name__ == "__main__":
    import sys
    sys.exit(run())

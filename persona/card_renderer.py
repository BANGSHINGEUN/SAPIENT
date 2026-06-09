"""Render feature/item ids into human-readable cards for the LLM persona.

The cards are the *only* item/feature information the LLM persona ever sees.
They deliberately contain no notion of "target item" — just labels, types and
plain metadata, so the LLM has to judge from preference, not from oracle access.

YELP_STAR mapping (verified against the data):
  - feature id space (0..589) == reverse of
    ``Graph_generate_data/second-layer_oringinal_tag_map.json``
    e.g. 0->"city_0", 217->"star_4", 220->"price_2", 223->"category_Tours".
    This is the same id space as ``kg.G['item'][i]['belong_to']``.
  - item id (str key) -> ``feature_index`` list in
    ``Graph_generate_data/item_dict-original_tag.json`` (identical to the kg
    belong_to list), from which we derive attributes / city / stars / price.
"""

import json
import os


class YelpCardRenderer:
    """Renders YELP_STAR feature/item ids into readable dicts."""

    def __init__(self, data_dir):
        gen = os.path.join(data_dir, "Graph_generate_data")
        with open(os.path.join(gen, "second-layer_oringinal_tag_map.json"), encoding="utf-8") as f:
            label_to_id = json.load(f)
        # feature id -> raw label ("category_Tours", "star_4", ...)
        self.id_to_label = {int(v): k for k, v in label_to_id.items()}
        with open(os.path.join(gen, "first-layer_merged_tag_map.json"), encoding="utf-8") as f:
            large_label_to_id = json.load(f)
        # large (first-layer) feature id -> raw category name ("price", "Nightlife", ...)
        self.large_id_to_name = {int(v): k for k, v in large_label_to_id.items()}
        with open(os.path.join(gen, "item_dict-original_tag.json"), encoding="utf-8") as f:
            item_dict = json.load(f)
        # item id (int) -> feature_index list
        self.item_features = {int(k): v.get("feature_index", []) for k, v in item_dict.items()}

    # -- label helpers -------------------------------------------------
    @staticmethod
    def _split(raw):
        """Return (type, pretty) from a raw label like 'category_Tours'."""
        if raw is None:
            return "unknown", "unknown"
        if raw.startswith("category_"):
            return "category", raw[len("category_"):]
        if raw.startswith("city_"):
            return "city", "city " + raw[len("city_"):]
        if raw.startswith("star_"):
            return "stars", raw[len("star_"):] + " stars"
        if raw.startswith("price_"):
            return "price", "price level " + raw[len("price_"):]
        return "other", raw

    def label(self, feature_id):
        return self._split(self.id_to_label.get(int(feature_id)))[1]

    # large/first-layer categories that are structural axes rather than cuisines
    _LARGE_PRETTY = {
        "price": "price level",
        "stars": "star rating",
        "city": "city / location",
    }

    def large_label(self, large_feature_id):
        """Human-readable name for a first-layer (broad category) feature id.

        Ids without a first-layer parent in the taxonomy land in the env's
        ``other_feature`` catch-all bucket (not present in the first-layer map),
        so they fall through to a generic "other categories" label.
        """
        raw = self.large_id_to_name.get(int(large_feature_id))
        if raw is None:
            return "other / miscellaneous categories"
        if raw in self._LARGE_PRETTY:
            return self._LARGE_PRETTY[raw]
        return raw.replace("_", " & ")

    # -- public card API ----------------------------------------------
    def feature_card(self, feature_id):
        ftype, pretty = self._split(self.id_to_label.get(int(feature_id)))
        return {"id": int(feature_id), "label": pretty, "type": ftype}

    def item_card(self, item_id):
        attributes, city, stars, price = [], None, None, None
        for fid in self.item_features.get(int(item_id), []):
            ftype, pretty = self._split(self.id_to_label.get(int(fid)))
            if ftype == "category":
                attributes.append(pretty)
            elif ftype == "city":
                city = pretty
            elif ftype == "stars":
                stars = pretty
            elif ftype == "price":
                price = pretty
        return {
            "id": int(item_id),
            "attributes": attributes,
            "city": city,
            "stars": stars,
            "price": price,
        }


# Dataset-keyed registry. Only YELP_STAR is implemented for now; book/movie/
# lastfm can register their own renderers here later.
RENDERER_REGISTRY = {
    "YELP_STAR": YelpCardRenderer,
}


def get_renderer(data_name, data_dir):
    if data_name not in RENDERER_REGISTRY:
        raise NotImplementedError(
            f"No persona card renderer for {data_name}; only "
            f"{list(RENDERER_REGISTRY)} are supported."
        )
    return RENDERER_REGISTRY[data_name](data_dir)

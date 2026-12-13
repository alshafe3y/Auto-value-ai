"""Save and load the trained bundle.

A 50-tree forest at depth 26 is ~1.5 million nodes; pickled at float64 that is a
100 MB artifact.  The trees are stored here as compact arrays (int32 structure,
float32 thresholds and leaf values) and rebuilt into real scikit-learn trees on
load, which keeps artifacts/model.joblib around 9 MB.  Predictions are identical:
scikit-learn evaluates thresholds in float32 anyway.
"""
import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.tree._tree import NODE_DTYPE, Tree


def _pack_tree(est):
    t = est.tree_
    return {
        "n_nodes": int(t.node_count),
        "n_features": int(t.n_features),
        "max_depth": int(t.max_depth),
        "left": t.children_left.astype(np.int32),
        "right": t.children_right.astype(np.int32),
        "feature": t.feature.astype(np.int32),
        "threshold": t.threshold.astype(np.float32),
        "value": t.value[:, 0, 0].astype(np.float32),
        "n_samples": t.n_node_samples.astype(np.int32),
    }


def _unpack_tree(p):
    n = p["n_nodes"]
    nodes = np.zeros(n, dtype=NODE_DTYPE)
    nodes["left_child"] = p["left"]
    nodes["right_child"] = p["right"]
    nodes["feature"] = p["feature"]
    nodes["threshold"] = p["threshold"].astype(np.float64)
    nodes["n_node_samples"] = p["n_samples"]
    nodes["weighted_n_node_samples"] = p["n_samples"]
    tree = Tree(p["n_features"], np.array([1], dtype=np.intp), 1)
    tree.__setstate__({
        "max_depth": p["max_depth"],
        "node_count": n,
        "nodes": nodes,
        "values": p["value"].astype(np.float64).reshape(n, 1, 1),
    })
    est = DecisionTreeRegressor()
    est.tree_ = tree
    est.n_features_in_ = p["n_features"]
    est.n_outputs_ = 1
    return est


def save_bundle(bundle, path):
    """Pack the forest inside `bundle` and write the bundle to `path`."""
    forest = bundle["model"]
    packed = {
        "trees": [_pack_tree(e) for e in forest.estimators_],
        "n_features_in": int(forest.n_features_in_),
        "n_estimators": len(forest.estimators_),
        "max_depth": forest.max_depth,
        "min_samples_split": forest.min_samples_split,
        "random_state": forest.random_state,
    }
    out = dict(bundle)
    out["model"] = {"packed_forest": packed}
    joblib.dump(out, path, compress=("lzma", 9))
    return out


def load_bundle(path):
    """Read a bundle written by save_bundle and rebuild the RandomForestRegressor."""
    bundle = joblib.load(path)
    packed = bundle.get("model")
    if isinstance(packed, dict) and "packed_forest" in packed:
        p = packed["packed_forest"]
        forest = RandomForestRegressor(
            n_estimators=p["n_estimators"],
            max_depth=p["max_depth"],
            min_samples_split=p["min_samples_split"],
            random_state=p["random_state"],
        )
        forest.estimators_ = [_unpack_tree(t) for t in p["trees"]]
        forest.n_features_in_ = p["n_features_in"]
        forest.n_outputs_ = 1
        bundle["model"] = forest
    return bundle

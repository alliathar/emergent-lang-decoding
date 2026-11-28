"""VisA (Visual Attributes for Concepts, Silberer et al. 2013): the symbolic input of Study 1
in Lazaridou et al. 2018.

Each concept (cat, sofa, car, ...) is a list of human-written attributes (has_tail, is_black,
has_wheels, ...). An agent sees a concept as a binary vector with one entry per attribute.
There are no images: the speaker and listener read these vectors with a one-layer MLP
(models/vision.py, encoder "mlp").

Data: the 16 *_structured_final.us.xml files, in data/raw/visa/. They come from
http://homepages.inf.ed.ac.uk/s1151656/resources.html (also in the US/ folder of the
reference repo github.com/NickLeoMartin/emergent_comm_rl; its top-level copies are only
Git LFS pointers).

Filtering, and how it differs from the paper
--------------------------------------------
The paper keeps 463 concepts and 573 attributes (~11 per concept) but does not say exactly
how. Our copy has 510 concepts and 683 attributes. We:
- drop homonyms: every concept whose name has a "(sense)" suffix, e.g. bat_(animal), and any
  bare concept sharing a base name with one (23 concepts);
- by default drop attributes the annotators tagged <no_evidence/> (14% of annotations).
That leaves 487 concepts, 626 attributes and 13.1 attributes per concept, the closest we
can get to the paper's numbers.

Splits
------
- train: all concepts not in test (387). val is the same concepts: Study 1 has no separate
  validation set, so the per-epoch "val" accuracy is greedy accuracy on training concepts.
- test: `n_test` (100) random concepts never seen in training (paper Table 2, "test data").
- unigram_chimera: made-up objects whose attributes are sampled in proportion to how often
  each attribute occurs in training, which breaks the correlations between attributes.
- uniform_chimera: made-up objects whose attributes are sampled uniformly at random.
For both chimera types, the number of attributes of each object is drawn from the training
concepts' attribute counts. The paper does not specify this detail.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from data.shapes import ShapeSplit

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DIR = PROJECT_ROOT / "data" / "raw" / "visa"


def parse_concepts(data_dir: Path | str = DEFAULT_DIR) -> list[dict]:
    """Every concept in the XML files: {"concept", "category", "attributes": {name: no_evidence}}."""
    files = sorted(Path(data_dir).glob("*_structured_final*.xml"))
    if not files:
        raise FileNotFoundError(f"no VisA *_structured_final*.xml files in {data_dir} (see data/visa.py)")
    concepts = []
    for path in files:
        category = path.name.split("_")[0].lower()
        for node in ET.parse(path).getroot().iter("concept"):
            attributes: dict[str, bool] = {}
            for group in node:  # <behavior>, <anatomy>, ...: one attribute per line of text
                # A <no_evidence/> tag marks the attribute on the line just before it. Text after
                # a tag is that tag's `tail`, so walk the text and the tails in order.
                last = None
                for text, tag in [(group.text, None)] + [(child.tail, child.tag) for child in group]:
                    if tag == "no_evidence" and last is not None:
                        attributes[last] = True
                    for line in (text or "").splitlines():
                        if line.strip():
                            last = line.strip()
                            attributes.setdefault(last, False)
            concepts.append({"concept": node.attrib["name"], "category": category, "attributes": attributes})
    return concepts


def filter_concepts(concepts: list[dict], include_no_evidence: bool = False) -> list[dict]:
    """Drop homonyms and (by default) no-evidence attributes. Returns {"concept", "category", "attributes": set}."""
    base = Counter(c["concept"].split("_(")[0] for c in concepts)
    kept = []
    for c in concepts:
        name = c["concept"]
        if "_(" in name or base[name.split("_(")[0]] > 1:
            continue
        attrs = {a for a, no_evidence in c["attributes"].items() if include_no_evidence or not no_evidence}
        if attrs:
            kept.append({"concept": name, "category": c["category"], "attributes": attrs})
    return kept


def _make_split(name: str, vectors: np.ndarray, info: list[dict[str, str]], attr_names: list[str]) -> ShapeSplit:
    return ShapeSplit(
        name=name,
        images=torch.from_numpy(vectors.astype(np.uint8)),
        attrs=vectors.astype(np.int64),
        attributes={a: ["0", "1"] for a in attr_names},
        value_scale=1.0,
        item_info=info,
    )


def make_chimeras(train_vectors: np.ndarray, n: int, kind: str, rng: np.random.Generator) -> np.ndarray:
    """`n` made-up objects as 0/1 vectors. kind: "unigram" (attribute frequencies) or "uniform"."""
    counts = train_vectors.sum(axis=1)
    if kind == "unigram":
        p = train_vectors.sum(axis=0) / train_vectors.sum()
    elif kind == "uniform":
        p = np.full(train_vectors.shape[1], 1 / train_vectors.shape[1])
    else:
        raise ValueError(f"unknown chimera kind {kind!r}")
    out = np.zeros((n, train_vectors.shape[1]), dtype=np.uint8)
    for i, k in enumerate(rng.choice(counts, size=n)):
        k = min(int(k), int((p > 0).sum()))
        out[i, rng.choice(len(p), size=k, replace=False, p=p)] = 1
    return out


def build_splits(
    n_test: int = 100,
    n_chimeras: int = 100,
    seed: int = 0,
    data_dir: Path | str | None = None,
    include_no_evidence: bool = False,
) -> dict[str, ShapeSplit]:
    """train / val (= train) / test / unigram_chimera / uniform_chimera. Deterministic given the arguments."""
    concepts = filter_concepts(parse_concepts(data_dir or DEFAULT_DIR), include_no_evidence)
    attr_names = sorted(set().union(*(c["attributes"] for c in concepts)))
    column = {a: j for j, a in enumerate(attr_names)}
    vectors = np.zeros((len(concepts), len(attr_names)), dtype=np.uint8)
    for i, c in enumerate(concepts):
        vectors[i, [column[a] for a in c["attributes"]]] = 1
    info = [{"concept": c["concept"], "category": c["category"]} for c in concepts]

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(concepts))
    test_idx, train_idx = np.sort(order[:n_test]), np.sort(order[n_test:])
    train_vectors = vectors[train_idx]
    splits = {
        "train": _make_split("train", train_vectors, [info[i] for i in train_idx], attr_names),
        "val": _make_split("val", train_vectors, [info[i] for i in train_idx], attr_names),
        "test": _make_split("test", vectors[test_idx], [info[i] for i in test_idx], attr_names),
    }
    for kind in ("unigram", "uniform"):
        name = f"{kind}_chimera"
        chimeras = make_chimeras(train_vectors, n_chimeras, kind, rng)
        splits[name] = _make_split(name, chimeras, [{"concept": f"{name}_{i}", "category": name}
                                                    for i in range(n_chimeras)], attr_names)
    return splits

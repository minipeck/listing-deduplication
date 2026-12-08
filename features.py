"""Symmetric features for comparing two marketplace listings."""
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


class PairFeatures:
    def fit(self, items):
        settings = dict(norm="l2", sublinear_tf=True, dtype=np.float32)
        self.words = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", max_features=60000, **settings)
        self.chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=80000, **settings)
        self.words.fit(pd.concat([items.title, items.description]))
        self.chars.fit(items.title)
        return self

    def transform(self, items, pairs):
        left = items.loc[pairs.itemID_1].reset_index(drop=True)
        right = items.loc[pairs.itemID_2].reset_index(drop=True)
        scores = {}
        for name, vectorizer, field in [
            ("title_words", self.words, "title"),
            ("description_words", self.words, "description"),
            ("title_chars", self.chars, "title"),
        ]:
            a = vectorizer.transform(left[field])
            b = vectorizer.transform(right[field])
            scores[name] = np.asarray(a.multiply(b).sum(axis=1)).ravel()
        numbers = lambda text: set(re.findall(r"\d+", text))
        scores["number_overlap"] = [
            len(a & b) / len(a | b) if a or b else np.nan
            for a, b in zip(left.title.map(numbers), right.title.map(numbers))
        ]
        for side in (left, right):
            side["price"] = pd.to_numeric(side.price, errors="coerce").where(lambda x: x >= 0)
        scores["log_price_gap"] = abs(np.log1p(left.price) - np.log1p(right.price))
        return pd.DataFrame(scores)

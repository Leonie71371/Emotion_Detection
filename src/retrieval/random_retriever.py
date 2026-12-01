import numpy as np
import pandas as pd


class RandomRetriever:

    def __init__(self, pools: dict[str, pd.DataFrame], seed: int = 42) -> None:
        self.pools = {}
        for lang, pool in pools.items():
            pool = pool.reset_index(drop=True).copy()
            pool["lang"] = lang
            self.pools[lang] = pool
        self.rng = np.random.default_rng(seed)

    def _sample(self, df: pd.DataFrame, n: int):
        n = min(n, len(df))
        return df.sample(n = n, random_state=self.rng).to_dict("records")

    def random_retrieval(self, query: str | None = None, k_pos: int = 2, k_neg: int = 1) -> dict[str, list[dict]]:
        examples = {}
        for lang, pool in self.pools.items():
            pos = pool[pool["Flag"] == "pos"]
            neg = pool[pool["Flag"] == "neg"]
            picked = self._sample(pos, k_pos) + self._sample(neg, k_neg)
            order = self.rng.permutation(len(picked))
            picked = [picked[i] for i in order]
            examples[lang] = picked

        return examples


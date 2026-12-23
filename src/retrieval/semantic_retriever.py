import pandas as pd

from sentence_transformers import SentenceTransformer

class SemanticRetriever:
    def __init__(self,  pools: dict[str, pd.DataFrame], model_name: str = "intfloat/multilingual-e5-large") -> None:
        self.pools = {}
        for lang, pool in pools.items():
            pool = pool.reset_index(drop=True).copy()
            pool["lang"] = lang
            self.pools[lang] = pool
        self.model = SentenceTransformer(model_name)

    def _encode(self):
         pass
         # add 'query: ' to each text, encode with normalize_embeddings = True

    def _top_k(self):
         pass
         # return the n rows of df with the highest scores

    def semantic_retrieval(self, query: str | None = None, k_pos: int = 2, k_neg: int = 1) -> dict[str, list[dict]]:
        examples = {}
        return examples
        # encode the query
        # per language, store it against the stored embeddings
        # take the top k_pos from "pos" and the top k_neg from "neg"
            
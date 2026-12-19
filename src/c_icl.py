from pathlib import Path

import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent

class C_ICL:
    def __init__(self, lang: str, pool: pd.DataFrame, model, prompting, out_dir: Path = ROOT/ "data"/ "flagged") -> None:
        self.lang = lang
        self.pool = pool.reset_index(drop=True)
        self.model = model
        self.prompting = prompting
        self.out_dir = Path(out_dir)
        self.path = self.out_dir/ f"{lang}_flagged.csv"

    def _flag_row(self, row: pd.Series, answer: str):
        pred = self.prompting.parse_prediction(answer)
        if pred is None:
            return "neg"
        return "pos" if pred == self.prompting.gold_set(row) else "neg"

    def flag_pool(self) -> pd.DataFrame:
        if self.path.exists():
            return pd.read_csv(self.path)

        answers, flags = [], []
        for _, row in tqdm(self.pool.iterrows(), total = len(self.pool), desc=self.lang):
            messages = self.prompting.build_message(row["text"], {})
            answer = self.model.prompt(messages=messages)
            answers.append(answer)
            flags.append(self._flag_row(row, answer))

        flagged = self.pool.copy()
        flagged["prediction"] = answers
        flagged["flag"] = flags

        self.out_dir.mkdir(parents=True, exist_ok=True)
        flagged.to_csv(self.path, index=False)
        self.flagged = flagged
        return flagged

def flag_all(datasets: dict[str, pd.DataFrame], model, prompting):
    results = {}
    for lang, pool in datasets.items():
        results[lang] = C_ICL(lang, pool, model, prompting).flag_pool()
        print(lang, results[lang]["flag"].value_counts().to_dict())
    return results
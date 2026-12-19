from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

class C_ICL:
    def __init__(self, lang: str, pool: pd.DataFrame, model, prompting, evaluate, out_dir: Path = ROOT/ "data"/ "flagged") -> None:
        self.lang = lang
        self.pool = pool.reset_index(drop=True)
        self.model = model
        self.prompting = prompting
        self.evaluate = evaluate
        self.out_dir = Path(out_dir)

        self.path = self.out_dir/ f"{lang}_flagged.csv"

    def add_flag(self, pool: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
        flagged = pool.copy()
        is_correct = (y_true == y_pred).all(axis=1)
        flagged["Flag"] = np.where(is_correct, "pos", "neg")
        return flagged

    def flag_pool(self) -> pd.DataFrame:
        if self.path.exists():
            return pd.read_csv(self.path)

        answers = []
        for i, (_, row) in enumerate(self.pool.iterrows()):
            messages = self.prompting.build_message(row["text"], {})
            answers.append(self.model.prompt(messages=messages))
            print(f"[{self.lang}] flagging {i + 1}/{len(self.pool)} | answer={answers[-1]}", flush=True)

        y_true = self.evaluate.get_y_true(self.pool)
        y_pred = self.evaluate.get_y_pred(answers)

        flagged = self.add_flag(self.pool, y_true, y_pred)
        flagged["prediction"] = answers

        self.out_dir.mkdir(parents=True, exist_ok=True)
        flagged.to_csv(self.path, index=False)
        return flagged
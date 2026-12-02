from pathlib import Path

import pandas as pd

from src.c_icl import C_ICL
from src.evaluation import Evaluate
from src.model import Model
from src.prompting import EMOTIONS, Prompting
from src.retrieval.random_retriever import RandomRetriever

ROOT = Path(__file__).resolve().parent


class Main:
    PROCESSED = ROOT / "data" / "processed"
    RESULTS = ROOT / "results"

    def __init__(
        self,
        test_lang: str,
        src_langs: list[str],
        seeds=(0, 1, 2, 3, 4),
        k_pos: int = 2,
        k_neg: int = 1,
    ) -> None:
        self.test_lang = test_lang
        self.src_langs = src_langs
        self.seeds = seeds
        self.k_pos = k_pos
        self.k_neg = k_neg
        self.dev_df = pd.read_csv(
            self.PROCESSED / f"p_{test_lang}_dev.csv"
        )  # file that is going to be evaluated
        self.evaluate = Evaluate(EMOTIONS)

    def run(self):
        model = Model()
        model.load_model()
        prompting = Prompting()

        pools = {}
        for lang in self.src_langs:
            train = pd.read_csv(self.PROCESSED / f"p_{lang}_train.csv").head(20)
            pools[lang] = C_ICL(
                lang, train, model, prompting, self.evaluate
            ).flag_pool()

        out_dir = self.RESULTS / "random" / f"{self.test_lang}"
        out_dir.mkdir(parents=True, exist_ok=True)

        y_true = self.evaluate.get_y_true(self.dev_df)
        gold = self.dev_df.apply(prompting.labels_to_text, axis=1)
        all_metrics = []

        for seed in self.seeds:
            retriever = RandomRetriever(pools, seed=seed)
            answers = []
            for i, (_, row) in enumerate(self.dev_df.head(5).iterrows()):
                examples = retriever.random_retrieval(
                    k_pos=self.k_pos, k_neg=self.k_neg
                )
                messages = prompting.build_message(row["text"], examples)
                answers.append(model.prompt(messages=messages))
                print(f"[{i}] gold={gold.iloc[i]} | answer={answers[-1]}", flush=True)

            preds = pd.DataFrame(
                {"text": self.dev_df["text"], "answers": answers, "gold": gold}
            )
            preds.to_csv(out_dir / f"run_{seed}_predictions.csv", index=False)

            metrics = self.evaluate.compute_metrics(
                y_true, self.evaluate.get_y_pred(answers)
            )
            all_metrics.append({"seed": seed, **metrics})
            pd.DataFrame(all_metrics).to_csv(out_dir / "runs_metrics.csv", index=False)

        results = pd.DataFrame(all_metrics).drop(columns="seed")
        summary = pd.DataFrame({"mean": results.mean(), "std": results.std(ddof=1)})
        summary.to_csv(out_dir / "summary.csv")


if __name__ == "__main__":
    Main(test_lang="deu", src_langs=["afr", "ron"]).run()
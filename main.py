from pathlib import Path

import pandas as pd

from src.c_icl import C_ICL
from src.evaluation import Evaluate
from src.model import Model
from src.prompting import EMOTIONS, Prompting
from src.retrieval.random_retriever import RandomRetriever

ROOT = Path(__file__).resolve().parents[0]


class Main:
    PROCESSED = ROOT / "data" / "processed"
    RESULTS = ROOT / "results"

    def __init__(
        self,
        test_lang: str,
        src_langs: list[str],
        retrieval: str = "random",
        seeds=(0, 1, 2, 3, 4),
        k_pos: int = 2,
        k_neg: int = 1,
        n_dev=None,
        results_dir=None
    ) -> None:
        self.test_lang = test_lang
        self.src_langs = src_langs
        self.retrieval = retrieval
        self.seeds = seeds
        self.k_pos = k_pos
        self.k_neg = k_neg
        self.dev_df = pd.read_csv(
            self.PROCESSED / f"p_{test_lang}_dev.csv"
        )  # file that is going to be evaluated
        if n_dev:
            self.dev_df = self.dev_df.head(n_dev)
        self.results = Path(results_dir) if results_dir else self.RESULTS
        self.evaluate = Evaluate(EMOTIONS)

    def _get_pools(self, model, prompting, n_rows=None, out_dir=None):
        kwargs = {"out_dir": out_dir} if out_dir else {}
        pools = {}
        for lang in self.src_langs:
            train = pd.read_csv(self.PROCESSED / f"p_{lang}_train.csv")
            if n_rows:
                train = train.head(n_rows)

            c_icl = C_ICL(lang, train, model, prompting, **kwargs)
            if c_icl.path.exists():
                print(f"[{lang}] flagged file found, loading: {c_icl.path}")
            else:
                print(f"[{lang}] no flagged file, flagging now")

            pools[lang] = c_icl.flag_pool()
            print(lang, pools[lang]["flag"].value_counts().to_dict())

        return pools

    def flag_only(self, n_rows=None, out_dir=None):
        model = Model()
        model.load_model()
        return self._get_pools(model, Prompting(), n_rows=n_rows, out_dir=out_dir)

    def make_retriever(self, pools, seed):
        if self.retrieval == "random":
            return RandomRetriever(pools, seed=seed)

    def _retrieve(self, retriever):
        if self.retrieval == "random":
            return retriever.random_retrieval(k_pos=self.k_pos, k_neg=self.k_neg)

    def run(self, n_rows=None, flag_dir=None):
        model = Model()
        model.load_model()
        prompting = Prompting()

        pools = self._get_pools(model, prompting, n_rows=n_rows, out_dir=flag_dir)

        out_dir = self.results / self.retrieval / self.test_lang
        out_dir.mkdir(parents=True, exist_ok=True)

        y_true = self.evaluate.get_y_true(self.dev_df)
        gold = self.dev_df.apply(prompting.labels_to_text, axis=1)
        all_metrics = []

        for seed in self.seeds:
            pred_path = out_dir / f"run_{seed}_predictions.csv" 

            if pred_path.exists():
                answers = pd.read_csv(pred_path)["answers"].fillna("").tolist()
                if len(answers) != len(self.dev_df):
                    raise ValueError(
                        f"{pred_path} has {len(answers)} rows, expected {len(self.dev_df)}"
                    )
                print(f"seed {seed}: predictions found, skipping generation")
                y_pred, valid = self.evaluate.get_y_pred(
                    answers, prompting.parse_prediction
                )
            else:
                retriever = self.make_retriever(pools, seed)
                answers, prompts = [], []
                for _, row in self.dev_df.iterrows():
                    examples = self._retrieve(retriever)
                    messages = prompting.build_message(row["text"], examples)
                    prompts.append(messages[1]["content"])
                    answers.append(model.prompt(messages=messages))

                y_pred, valid = self.evaluate.get_y_pred(answers, prompting.parse_prediction)

                pd.DataFrame(
                    {
                        "text": self.dev_df["text"],
                        "prompt": prompts,
                        "answers": answers,
                        "gold": gold,
                        "valid": valid,
                        "exact": (y_true == y_pred).all(axis=1) & valid,
                    }
                ).to_csv(pred_path, index=False)

            metrics = self.evaluate.compute_metrics(y_true, y_pred, valid)
            all_metrics.append({"seed": seed, **metrics})
            print(f"[{self.retrieval} / {self.test_lang}] seed {seed}: "
                  f"exact={metrics['exact_match']:.3f} sample_f1={metrics['sample_f1']:.3f}")
            pd.DataFrame(all_metrics).to_csv(out_dir / "runs_metrics.csv", index=False)

        results = pd.DataFrame(all_metrics).drop(columns="seed")
        summary = pd.DataFrame({"mean": results.mean(), "std": results.std(ddof=1)})
        summary.to_csv(out_dir / "summary.csv")
        return summary


if __name__ == "__main__": #have to run this again for German, it's on dev file & avg pred labels had a bug
    # small test run
    #Main(
        #test_lang="deu",
        #src_langs=["afr", "ron"],
        #n_dev=20,
        #results_dir= ROOT / "results_test",
    #).run(n_rows=30, flag_dir= ROOT / "data" / "flagged_small")

    # full run
    Main(
        test_lang="deu",
        src_langs=["afr", "ron"],
        seeds=(0, 1, 2, 3, 4),
    ).run()

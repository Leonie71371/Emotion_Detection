from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

class Preprocessing:

    def __init__(self, data_path: Path = ROOT / "data" / "raw") -> None:
        self.langs = ["afr", "deu", "ron"]
        self.splits = ["train", "dev", "test"]
        self.data_path = Path(data_path)
        self.data = self.read_files()

        self.remove_n_multilabels()
        self.remove_surprise_rows()
        self.remove_column(["id", "surprise"])
        self.save_files()

    def read_files(self):
        data = {}
        for lang in self.langs:
            for split in self.splits:
                data[lang, split] = pd.read_csv(self.data_path / f"{lang}_{split}.csv")
        return data

    def remove_n_multilabels(self):
        for (lang, split), df in self.data.items():
            if lang in self.langs:
                n_emotions = df["emotions"].str.count("'") // 2
                self.data[lang, split] = df[n_emotions <= 2]

    def remove_surprise_rows(self):
        for (lang, split), df in self.data.items():
            if lang in self.langs:
                n_emotions = df["emotions"].str.count("'") // 2
                only_surprise = (df["surprise"] == 1) & (n_emotions == 1)
                self.data[lang, split] = df[~only_surprise]

    def remove_column(self, columns: list[str]):
        for key, df in self.data.items():
            self.data[key] = df.drop(columns=columns, errors="ignore")

    def save_files(self, out_path: Path = ROOT/ "data" / "processed"):
        #I think I would like to include a check for whether a processed file with that name already exists
        out_dir = Path(out_path)
        out_dir.mkdir(parents=True, exist_ok=True)
        for (lang, split), df in self.data.items():
            df.to_csv(out_dir / f"p_{lang}_{split}.csv", index=False)

if __name__ == "__main__":
    Preprocessing()
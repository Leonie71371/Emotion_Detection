import re

EMOTIONS = [
        "anger",
        "disgust",
        "fear",
        "joy",
        "sadness",
        #"surprise"
    ]

class Prompting:
    def gold_set(self, record):
        return frozenset(emotion for emotion in EMOTIONS if record[emotion] == 1)

    def labels_to_text(self, record) -> str:
        kept = [emotion for emotion in EMOTIONS if record[emotion] == 1]
        return str(kept)

    def parse_prediction(self, text: str):
        match = re.search(r"\[.*?\]", text or "", re.DOTALL)
        if not match:
            return None
        labels = re.findall(r"['\"]([^'\"]*)['\"]", match.group())
        return frozenset(x.lower() for x in labels)

    def format_example(self, record: dict) -> str:
        gold = self.labels_to_text(record)
        block = f"\nExample ({record['lang']}):\nText: {record['text']}\n"
        if record.get("flag") == "neg":
            parsed = self.parse_prediction(record.get("prediction", ""))
            wrong = "(no valid list)" if parsed is None else str(sorted(parsed))
            block += f"Incorrect answer: {wrong}\nCorrect emotions: {gold}"
        else:
            block += f"Emotions: {gold}"
        return block
    
    def build_message(self, test_text: str, examples: dict[str, list]) -> list[dict]:
        examples = examples or {}
        system_message = (
            "Given the following sentence, identify the emotions expressed.\nPossible emotions are: "
            + ", ".join(EMOTIONS) + "."
            + "\nThe answer should only be a list of emotion names, for example ['fear', 'sadness'], "
            + "or [] if none of the emotions were detected."
            + "\nSome of the examples show an incorrect answer together with the correct emotions, learn from these mistakes."
        )

        user_prompt = ""

        for records in examples.values():
            for example in records:
                user_prompt += self.format_example(example) + "\n\n"

        user_prompt += f"Test_Text: {test_text}.\nEmotions detected:"

        return [
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_prompt}
        ]

#if __name__ == "__main__":
    #p = Prompting()
    #print(repr(p.parse_prediction("['fear', 'joy']")))
    #assert p.parse_prediction("['fear', 'joy']") == frozenset({"fear", "joy"})
    #assert p.parse_prediction("[]") == frozenset()
    #assert p.parse_prediction("I think it's fear") is None
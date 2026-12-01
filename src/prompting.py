EMOTIONS = [
        "anger",
        "disgust",
        "fear",
        "joy",
        "sadness",
        #"surprise"
    ]

class Prompting:
    
    def __init__(self) -> None:
        pass

    def labels_to_text(self, record) -> str:
        kept = [emotion for emotion in EMOTIONS if record[emotion] == 1]

        if not kept:
            label_text = "neutral"
        else:
            label_text = ", ".join(kept)

        return label_text  

    def format_example(self, record: dict) -> str:
        gold = self.labels_to_text(record)
        block = f"Example ({record['lang']}):\nText: {record['text']}\n"
        if record.get("Flag") == "neg":
            block += f"Incorrect answer: {record['prediction']}\nCorrect emotions: {gold}"
        else:
            block += f"Emotions: {gold}"
        return block
    
    def build_message(self, test_text: str, examples: dict[str, list[dict]]) -> list[dict]:
        system_message = (
            "Given the following sentence, identify the emotions expressed.\nPossible emotions are: "
            + ", ".join(EMOTIONS) + "."
            + "\nThe answer should only contain the emotion names, comma-separated in the order they were listed, "
            + "or 'neutral' if none of the emotions were detected."
            + "\nSome of the examples show an incorrect answer together with the correct emotions, learn from these mistakes."
        )

        user_prompt = ""

        for lang, records in examples.items():
            for example in records:
                user_prompt += self.format_example(example) + "\n\n"

        user_prompt += f"Test_Text: {test_text}.\nEmotions detected:"

        return [
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_prompt}
        ]
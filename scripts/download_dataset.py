import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from datasets import load_dataset

ROOT_DIR = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT_DIR / "eval" / "corpus"
DATASET_PATH = ROOT_DIR / "eval" / "dataset.json"

DATASET_ID = "Kyrmasch/sKQuAD"

STOPWORDS = {
    "бұл", "және", "өте", "тек", "ғана", "бар", "жоқ", "емес", "болып",
    "болады", "үшін", "кезде", "арқылы", "деп", "немен", "қалай", "неге",
    "қандай", "қанша", "қай", "кім", "не", "қашан", "қайда", "осы", "сол",
    "оның", "оны", "онда", "мен", "сен", "біз", "сіз", "олар", "оларды",
    "бір", "екі", "болған", "болды", "кейін", "содан", "сондай",
}


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower(), flags=re.UNICODE)


def _answer_keywords(context: str, answer: str, limit: int = 2) -> list[str]:
    """Words present in both `answer` and `context`, longest (most specific) first."""
    context_words = set(_words(context))
    candidates = [
        w
        for w in dict.fromkeys(_words(answer))
        if len(w) > 3 and w not in STOPWORDS and w in context_words
    ]
    candidates.sort(key=len, reverse=True)
    return candidates[:limit]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-passages", type=int, default=400, help="Number of unique passages (contexts) to include, grouped into per-topic documents")
    parser.add_argument("--num-questions", type=int, default=120, help="Number of evaluation questions to sample")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(f"Loading {DATASET_ID} ...")
    ds = load_dataset(DATASET_ID, split="train")

    seen: dict[str, str] = {}  # context -> normalized topic
    for row in ds:
        context = row["context"].strip()
        if context and context not in seen:
            seen[context] = row["topic"].strip().lower()

    contexts = list(seen.items())
    rng = random.Random(args.seed)
    rng.shuffle(contexts)
    selected = contexts[: args.num_passages]
    selected_texts = {context for context, _ in selected}

    by_topic: dict[str, list[str]] = defaultdict(list)
    for context, topic in selected:
        by_topic[topic].append(context)

    if CORPUS_DIR.exists():
        for f in CORPUS_DIR.glob("*.txt"):
            f.unlink()
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)

    for topic, texts in by_topic.items():
        (CORPUS_DIR / f"{topic}.txt").write_text("\n\n".join(texts) + "\n", encoding="utf-8")

    candidates = []
    seen_questions: set[str] = set()
    for row in ds:
        context = row["context"].strip()
        if context not in selected_texts:
            continue
        question = row["question"].strip()
        if question in seen_questions:
            continue
        keywords = _answer_keywords(context, row["answer"])
        if not keywords:
            continue
        seen_questions.add(question)
        candidates.append(
            {
                "question": question,
                "relevant_source": f"{seen[context]}.txt",
                "answer_keywords": keywords,
            }
        )

    rng.shuffle(candidates)
    dataset = candidates[: args.num_questions]
    dataset.sort(key=lambda d: d["relevant_source"])

    DATASET_PATH.write_text(json.dumps(dataset, ensure_ascii=False, indent=2), encoding="utf-8")

    total_chars = sum(len(c) for c in selected_texts)
    print(f"Wrote {len(selected)} passages ({total_chars} chars) across {len(by_topic)} topic documents to {CORPUS_DIR}")
    print(f"Wrote {len(dataset)} questions (from {len(candidates)} candidates) to {DATASET_PATH}")


if __name__ == "__main__":
    main()

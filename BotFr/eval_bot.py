"""Автотест конвейера поиска на размеченных вопросах."""
import json

from config import TEST_QUERIES_PATH, RELEVANCE_THRESHOLD
from bot import retrieve


def run_eval() -> None:
    ok = total = 0
    with open(TEST_QUERIES_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            case = json.loads(line)
            total += 1

            ranked = retrieve(case["q"])
            max_s = max((score for *_, score, _ in ranked), default=0.0)
            predicted_reject = max_s < RELEVANCE_THRESHOLD
            should_reject = case["type"] == "нерелевантный"

            if predicted_reject == should_reject:
                ok += 1
                print(f"✅ [{case['type']}] {case['q']}  (score={max_s:.3f})")
            else:
                print(f"❌ [{case['type']}] {case['q']}  (score={max_s:.3f})")

    print(f"\nAccuracy: {ok}/{total} = {ok/total:.2%}")


if __name__ == "__main__":
    run_eval()
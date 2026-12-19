"""Unified end-to-end M5 inference pipeline comparing Models 1, 2, and 3 side-by-side."""

import argparse
import json
from pathlib import Path
from typing import Any, Dict

from src.data.cleaning import clean_text
from src.data.normalizer import normalize_arabic
from src.data.tokenizer import tokenize


class UnifiedComparisonPipeline:
    """Runs raw -> tokens -> LID -> normalized -> sentiment across available Model 1-3 checkpoints."""

    def __init__(
        self,
        scratch_ckpt: str = "checkpoints/scratch_best.pt",
        hf_lid_dir: str = "checkpoints/hf_lid_best",
        hf_sent_dir: str = "checkpoints/hf_sent_best",
        mt_dir: str = "checkpoints/multitask_best",
    ) -> None:
        self.models: Dict[str, Any] = {}

        if Path(scratch_ckpt).exists():
            from src.inference.scratch_predictor import ScratchPredictor
            self.models["model1_scratch"] = ScratchPredictor(scratch_ckpt, normalize=True)

        if (Path(hf_lid_dir) / "model.pt").exists() or (Path(hf_sent_dir) / "model.pt").exists():
            from src.inference.hf_predictor import HFPredictor
            self.models["model2_xlmr_separate"] = HFPredictor(hf_lid_dir, hf_sent_dir, normalize=True)

        if (Path(mt_dir) / "multitask_model.pt").exists():
            from src.inference.mt_predictor import MultitaskPredictor
            self.models["model3_xlmr_multitask"] = MultitaskPredictor(mt_dir, normalize=True)

    def analyze(self, text: str) -> Dict[str, Any]:
        cleaned = clean_text(text)
        normalized = normalize_arabic(cleaned)
        raw_tokens = tokenize(cleaned)
        norm_tokens = tokenize(normalized)

        outputs = {}
        for key, predictor in self.models.items():
            outputs[key] = predictor.predict(cleaned).to_dict()

        return {
            "raw_text": text,
            "cleaned_text": cleaned,
            "normalized_text": normalized,
            "raw_tokens": raw_tokens,
            "normalized_tokens": norm_tokens,
            "models": outputs,
        }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run unified M5 side-by-side inference across Models 1-3")
    ap.add_argument("--text", type=str, required=True)
    args = ap.parse_args()
    pipe = UnifiedComparisonPipeline()
    print(json.dumps(pipe.analyze(args.text), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

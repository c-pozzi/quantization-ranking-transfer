"""
AWQ W4 — activation-aware weight quantization (4-bit weights).
Requires calibration data: 512 samples from C4 (first English shard only;
naming "allenai/c4" without data_files would resolve the full dataset).
"""
import argparse
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.modifiers.transform.awq import AWQModifier


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="meta-llama/Llama-3.2-1B")
    parser.add_argument("--output_dir", type=str, default="checkpoints/Llama-3.2-1B-AWQ-W4A16")
    parser.add_argument("--num_samples", type=int, default=512)
    parser.add_argument("--max_seq_length", type=int, default=512)
    args = parser.parse_args()

    model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype="auto")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)

    ds = load_dataset(
        "allenai/c4",
        data_files="en/c4-train.00000-of-01024.json.gz",
        split=f"train[:{args.num_samples}]",
    )
    ds = ds.map(
        lambda ex: tokenizer(ex["text"], max_length=args.max_seq_length, truncation=True,
                             add_special_tokens=False),
        remove_columns=ds.column_names,
    )

    recipe = [
        AWQModifier(),
        QuantizationModifier(
            targets="Linear",
            scheme="W4A16",
            ignore=["lm_head"],
        ),
    ]

    oneshot(
        model=model,
        recipe=recipe,
        dataset=ds,
        max_seq_length=args.max_seq_length,
        num_calibration_samples=args.num_samples,
    )

    model.save_pretrained(args.output_dir, save_compressed=True)
    tokenizer.save_pretrained(args.output_dir)
    print(f"AWQ W4 model saved to {args.output_dir}")


if __name__ == "__main__":
    main()

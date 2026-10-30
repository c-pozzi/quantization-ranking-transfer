"""
FP8 block-scaled W8A8 quantization.
Block-wise scaling on weights and activations. No calibration data needed.
"""
import argparse
from transformers import AutoModelForCausalLM, AutoTokenizer
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="meta-llama/Llama-3.2-1B")
    parser.add_argument("--output_dir", type=str, default="checkpoints/Llama-3.2-1B-FP8-BLOCK")
    args = parser.parse_args()

    model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype="auto")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)

    recipe = QuantizationModifier(
        targets="Linear",
        scheme="FP8_BLOCK",
        ignore=["lm_head"],
    )

    oneshot(model=model, recipe=recipe)

    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"FP8 block-scaled model saved to {args.output_dir}")


if __name__ == "__main__":
    main()

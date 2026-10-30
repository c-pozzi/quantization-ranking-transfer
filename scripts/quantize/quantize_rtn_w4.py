"""
RTN W4 group-128 weight quantization (round-to-nearest), no calibration.
Control for AWQ: same scheme as quantize_awq_w4.py without the AWQ smoothing,
so the AWQ gain can be measured.
"""
import argparse
from transformers import AutoModelForCausalLM, AutoTokenizer
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="meta-llama/Llama-3.2-1B")
    parser.add_argument("--output_dir", type=str, default="checkpoints/Llama-3.2-1B-W4A16-RTN")
    args = parser.parse_args()

    model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype="auto")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)

    recipe = QuantizationModifier(
        targets="Linear",
        scheme="W4A16",
        ignore=["lm_head"],
    )

    oneshot(model=model, recipe=recipe)

    model.save_pretrained(args.output_dir, save_compressed=True)
    tokenizer.save_pretrained(args.output_dir)
    print(f"RTN W4 model saved to {args.output_dir}")


if __name__ == "__main__":
    main()

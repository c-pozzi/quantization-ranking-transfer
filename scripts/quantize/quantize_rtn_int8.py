"""
RTN INT8 per-channel weight quantization (round-to-nearest).
This is the baseline — no calibration data needed.
"""
import argparse
from transformers import AutoModelForCausalLM, AutoTokenizer
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="meta-llama/Llama-3.2-1B")
    parser.add_argument("--output_dir", type=str, default="checkpoints/Llama-3.2-1B-W8A16-RTN")
    args = parser.parse_args()

    model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype="auto")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)

    # Explicit scheme: the "W8A16" preset is group-128 in llmcompressor 0.14,
    # not per-channel.
    recipe = QuantizationModifier(
        config_groups={
            "group_0": QuantizationScheme(
                targets=["Linear"],
                weights=QuantizationArgs(num_bits=8, type="int", symmetric=True, strategy="channel"),
            )
        },
        ignore=["lm_head"],
    )

    oneshot(model=model, recipe=recipe)

    model.save_pretrained(args.output_dir, save_compressed=True)
    tokenizer.save_pretrained(args.output_dir)
    print(f"RTN INT8 model saved to {args.output_dir}")


if __name__ == "__main__":
    main()

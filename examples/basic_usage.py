"""
Basic usage example of ouro-cache-fix

This example shows how to use the custom cache with Ouro-1.4B for inference.
"""

from transformers import AutoModelForCausalLM, AutoTokenizer
from ouro_cache_fix import UniversalTransformerCache
import torch


def main():
    print("=" * 80)
    print("Ouro Cache Fix - Basic Usage Example")
    print("=" * 80)

    # Load model and tokenizer
    print("\n1. Loading Ouro-1.4B model...")
    model = AutoModelForCausalLM.from_pretrained(
        "ByteDance/Ouro-1.4B", torch_dtype=torch.float16, device_map="auto", trust_remote_code=True
    )
    tokenizer = AutoTokenizer.from_pretrained("ByteDance/Ouro-1.4B", trust_remote_code=True)
    print("   Model loaded successfully")

    # Prepare input
    prompt = "What are the main causes of Type 2 Diabetes?"
    print(f"\n2. Input prompt: {prompt}")

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    # Create custom cache
    print("\n3. Creating UniversalTransformerCache...")
    cache = UniversalTransformerCache()
    print("   Cache created")

    # Generate with cache
    print("\n4. Generating response with cache enabled...")
    outputs = model.generate(
        **inputs,
        past_key_values=cache,  # Use custom cache
        use_cache=True,  # Enable caching
        max_new_tokens=100,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        pad_token_id=tokenizer.eos_token_id,
    )
    print("   Generation complete")

    # Decode response
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    print("\n5. Response:")
    print("-" * 80)
    print(response)
    print("-" * 80)

    # Cache statistics
    print("\n6. Cache statistics:")
    print(f"   - Cache indices used: {len(cache.key_cache)}")
    print("   - Expected for Ouro: 96 (4 UT steps × 24 layers)")

    print("\n" + "=" * 80)
    print("Example completed successfully!")
    print("=" * 80)


if __name__ == "__main__":
    try:
        main()
    except ImportError as e:
        print(f"\nImport Error: {e}")
        print("\nMake sure you have installed the required packages:")
        print("  pip install ouro-cache-fix torch transformers")
        exit(1)
    except RuntimeError as e:
        if "out of memory" in str(e).lower() or "oom" in str(e).lower():
            print(f"\nGPU Out of Memory: {e}")
            print("\nTry these solutions:")
            print("  1. Close other GPU applications")
            print("  2. Reduce max_new_tokens")
            print("  3. Use CPU: device_map='cpu' (slower)")
        else:
            print(f"\nRuntime Error: {e}")
        exit(1)
    except Exception as e:
        print(f"\nUnexpected Error: {e}")
        print("\nThis might be due to:")
        print("  - Missing model files (download may have failed)")
        print("  - Incompatible transformers version")
        print("  - Network connectivity issues")
        print("\nFor help, see: https://github.com/Antizana/ouro-cache-fix/issues")
        raise

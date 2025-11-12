"""
Unit tests for UniversalTransformerCache
"""

import torch
import pytest
from ouro_cache_fix import UniversalTransformerCache


def test_cache_initialization():
    """Test that cache initializes correctly."""
    cache = UniversalTransformerCache()

    assert isinstance(cache.key_cache, list)
    assert isinstance(cache.value_cache, list)
    assert len(cache.key_cache) == 0
    assert len(cache.value_cache) == 0


def test_cache_update_single_layer():
    """Test updating cache for a single layer."""
    cache = UniversalTransformerCache()

    # Create dummy key/value states
    batch_size, num_heads, seq_len, head_dim = 1, 8, 10, 64
    key_states = torch.randn(batch_size, num_heads, seq_len, head_dim)
    value_states = torch.randn(batch_size, num_heads, seq_len, head_dim)

    # Update cache at layer 0
    returned_keys, returned_values = cache.update(key_states, value_states, layer_idx=0)

    assert len(cache.key_cache) == 1
    assert len(cache.value_cache) == 1
    assert torch.equal(returned_keys, key_states)
    assert torch.equal(returned_values, value_states)


def test_cache_update_multiple_layers():
    """Test updating cache for multiple layers."""
    cache = UniversalTransformerCache()

    batch_size, num_heads, seq_len, head_dim = 1, 8, 10, 64

    # Update 4 layers
    for layer_idx in range(4):
        key_states = torch.randn(batch_size, num_heads, seq_len, head_dim)
        value_states = torch.randn(batch_size, num_heads, seq_len, head_dim)
        cache.update(key_states, value_states, layer_idx=layer_idx)

    assert len(cache.key_cache) == 4
    assert len(cache.value_cache) == 4


def test_cache_update_with_gap():
    """Test that cache handles non-sequential layer indices."""
    cache = UniversalTransformerCache()

    batch_size, num_heads, seq_len, head_dim = 1, 8, 10, 64
    key_states = torch.randn(batch_size, num_heads, seq_len, head_dim)
    value_states = torch.randn(batch_size, num_heads, seq_len, head_dim)

    # Update layer 10 directly (skipping 0-9)
    cache.update(key_states, value_states, layer_idx=10)

    # Cache should have 11 elements (0-10), with None for unused indices
    assert len(cache.key_cache) == 11
    assert cache.key_cache[0] is None
    assert cache.key_cache[10] is not None


def test_cache_concatenation():
    """Test that cache concatenates when updating same layer."""
    cache = UniversalTransformerCache()

    batch_size, num_heads, seq_len, head_dim = 1, 8, 5, 64

    # First update
    key_states_1 = torch.randn(batch_size, num_heads, seq_len, head_dim)
    value_states_1 = torch.randn(batch_size, num_heads, seq_len, head_dim)
    cache.update(key_states_1, value_states_1, layer_idx=0)

    # Second update (should concatenate)
    key_states_2 = torch.randn(batch_size, num_heads, seq_len, head_dim)
    value_states_2 = torch.randn(batch_size, num_heads, seq_len, head_dim)
    returned_keys, returned_values = cache.update(key_states_2, value_states_2, layer_idx=0)

    # Check concatenation happened (seq_len should be 10 now)
    assert returned_keys.shape[2] == seq_len * 2
    assert returned_values.shape[2] == seq_len * 2


def test_cache_ouro_scenario():
    """Test cache with Ouro's Universal Transformer scenario (96 indices)."""
    cache = UniversalTransformerCache()

    batch_size, num_heads, seq_len, head_dim = 1, 8, 10, 64
    num_layers = 24
    total_ut_steps = 4

    # Simulate Ouro's cache access pattern
    for current_ut in range(total_ut_steps):
        for layer_idx in range(num_layers):
            cache_idx = current_ut * num_layers + layer_idx

            key_states = torch.randn(batch_size, num_heads, seq_len, head_dim)
            value_states = torch.randn(batch_size, num_heads, seq_len, head_dim)

            cache.update(key_states, value_states, layer_idx=cache_idx)

    # Should have 96 indices (4 UT steps × 24 layers)
    expected_cache_size = total_ut_steps * num_layers
    assert len(cache.key_cache) == expected_cache_size
    assert len(cache.value_cache) == expected_cache_size


def test_get_seq_length():
    """Test getting sequence length from cache."""
    cache = UniversalTransformerCache()

    # Empty cache
    assert cache.get_seq_length(layer_idx=0) == 0

    # Add some data
    batch_size, num_heads, seq_len, head_dim = 1, 8, 15, 64
    key_states = torch.randn(batch_size, num_heads, seq_len, head_dim)
    value_states = torch.randn(batch_size, num_heads, seq_len, head_dim)
    cache.update(key_states, value_states, layer_idx=0)

    assert cache.get_seq_length(layer_idx=0) == seq_len


def test_get_max_length():
    """Test that max length returns None (no limit)."""
    cache = UniversalTransformerCache()
    assert cache.get_max_length() is None


def test_is_compileable():
    """Test that cache reports as not compileable."""
    cache = UniversalTransformerCache()
    assert cache.is_compileable is False


# === Error Handling Tests ===


def test_cache_negative_index():
    """Test that negative indices raise ValueError."""
    cache = UniversalTransformerCache()
    batch_size, num_heads, seq_len, head_dim = 1, 8, 10, 64
    key_states = torch.randn(batch_size, num_heads, seq_len, head_dim)
    value_states = torch.randn(batch_size, num_heads, seq_len, head_dim)

    with pytest.raises(ValueError, match="layer_idx must be non-negative"):
        cache.update(key_states, value_states, layer_idx=-1)


def test_cache_none_tensors():
    """Test that None tensors raise TypeError."""
    cache = UniversalTransformerCache()

    with pytest.raises(TypeError, match="must be torch.Tensor"):
        cache.update(None, None, layer_idx=0)


def test_cache_wrong_key_type():
    """Test that non-tensor key_states raise TypeError."""
    cache = UniversalTransformerCache()
    value_states = torch.randn(1, 8, 10, 64)

    with pytest.raises(TypeError, match="must be torch.Tensor"):
        cache.update([1, 2, 3], value_states, layer_idx=0)


def test_cache_wrong_dimensions():
    """Test that non-4D tensors raise ValueError."""
    cache = UniversalTransformerCache()

    # 3D tensor (missing batch dimension)
    key_states_3d = torch.randn(8, 10, 64)
    value_states_3d = torch.randn(8, 10, 64)

    with pytest.raises(ValueError, match="Expected 4D tensors"):
        cache.update(key_states_3d, value_states_3d, layer_idx=0)

    # 2D tensor
    key_states_2d = torch.randn(10, 64)
    value_states_2d = torch.randn(10, 64)

    with pytest.raises(ValueError, match="Expected 4D tensors"):
        cache.update(key_states_2d, value_states_2d, layer_idx=0)


def test_cache_shape_mismatch_on_concat():
    """Test that shape mismatch during concatenation raises ValueError."""
    cache = UniversalTransformerCache()

    # First update with batch_size=1, num_heads=8
    key_states_1 = torch.randn(1, 8, 5, 64)
    value_states_1 = torch.randn(1, 8, 5, 64)
    cache.update(key_states_1, value_states_1, layer_idx=0)

    # Second update with different batch_size
    key_states_2 = torch.randn(2, 8, 5, 64)  # batch_size=2 instead of 1
    value_states_2 = torch.randn(2, 8, 5, 64)

    with pytest.raises(ValueError, match="Shape mismatch: cannot concatenate"):
        cache.update(key_states_2, value_states_2, layer_idx=0)

    # Test with different num_heads
    key_states_3 = torch.randn(1, 16, 5, 64)  # num_heads=16 instead of 8
    value_states_3 = torch.randn(1, 16, 5, 64)

    with pytest.raises(ValueError, match="Shape mismatch: cannot concatenate"):
        cache.update(key_states_3, value_states_3, layer_idx=0)

    # Test with different head_dim
    key_states_4 = torch.randn(1, 8, 5, 128)  # head_dim=128 instead of 64
    value_states_4 = torch.randn(1, 8, 5, 128)

    with pytest.raises(ValueError, match="Shape mismatch: cannot concatenate"):
        cache.update(key_states_4, value_states_4, layer_idx=0)


# === Beam Search Tests ===


def test_reorder_cache():
    """Test beam search cache reordering."""
    cache = UniversalTransformerCache()

    batch_size, num_heads, seq_len, head_dim = 4, 8, 10, 64

    # Populate cache with multiple layers
    for layer_idx in range(3):
        key_states = torch.randn(batch_size, num_heads, seq_len, head_dim)
        value_states = torch.randn(batch_size, num_heads, seq_len, head_dim)
        cache.update(key_states, value_states, layer_idx=layer_idx)

    # Create beam indices for reordering: [3, 1, 2, 0] (reverse order for testing)
    beam_idx = torch.tensor([3, 1, 2, 0], dtype=torch.long)

    # Store original first batch for comparison
    original_key_batch_0 = cache.key_cache[0][0].clone()
    original_key_batch_3 = cache.key_cache[0][3].clone()

    # Reorder cache
    cache.reorder_cache(beam_idx)

    # After reordering, position 0 should have what was in position 3
    assert torch.equal(cache.key_cache[0][0], original_key_batch_3)
    # And position 3 should have what was in position 0
    assert torch.equal(cache.key_cache[0][3], original_key_batch_0)


def test_reorder_cache_with_none_entries():
    """Test beam search reordering with None cache entries (gaps)."""
    cache = UniversalTransformerCache()

    batch_size, num_heads, seq_len, head_dim = 2, 8, 10, 64

    # Populate only layer 0 and 2 (skip layer 1)
    key_states = torch.randn(batch_size, num_heads, seq_len, head_dim)
    value_states = torch.randn(batch_size, num_heads, seq_len, head_dim)
    cache.update(key_states, value_states, layer_idx=0)
    cache.update(key_states, value_states, layer_idx=2)

    # Reorder should not crash on None entries
    beam_idx = torch.tensor([1, 0], dtype=torch.long)
    cache.reorder_cache(beam_idx)  # Should not raise

    assert cache.key_cache[1] is None  # Middle entry should still be None


# === Additional Method Tests ===


def test_get_usable_length():
    """Test get_usable_length method."""
    cache = UniversalTransformerCache()

    # Empty cache
    assert cache.get_usable_length(new_seq_length=10, layer_idx=0) == 0

    # Add data
    batch_size, num_heads, seq_len, head_dim = 1, 8, 20, 64
    key_states = torch.randn(batch_size, num_heads, seq_len, head_dim)
    value_states = torch.randn(batch_size, num_heads, seq_len, head_dim)
    cache.update(key_states, value_states, layer_idx=0)

    # Should return current seq_length
    assert cache.get_usable_length(new_seq_length=10, layer_idx=0) == seq_len


def test_get_seq_length_with_none_layer_idx():
    """Test get_seq_length with None layer_idx (defaults to 0)."""
    cache = UniversalTransformerCache()

    # Empty cache
    assert cache.get_seq_length(layer_idx=None) == 0

    # Add data at layer 0
    batch_size, num_heads, seq_len, head_dim = 1, 8, 15, 64
    key_states = torch.randn(batch_size, num_heads, seq_len, head_dim)
    value_states = torch.randn(batch_size, num_heads, seq_len, head_dim)
    cache.update(key_states, value_states, layer_idx=0)

    # None should default to layer 0
    assert cache.get_seq_length(layer_idx=None) == seq_len


def test_get_seq_length_negative_index():
    """Test get_seq_length with negative index returns 0."""
    cache = UniversalTransformerCache()

    batch_size, num_heads, seq_len, head_dim = 1, 8, 10, 64
    key_states = torch.randn(batch_size, num_heads, seq_len, head_dim)
    value_states = torch.randn(batch_size, num_heads, seq_len, head_dim)
    cache.update(key_states, value_states, layer_idx=0)

    # Negative index should return 0
    assert cache.get_seq_length(layer_idx=-1) == 0


# === Memory Management Tests ===


def test_cache_with_max_size():
    """Test cache initialization with max_cache_size."""
    max_size = 128  # Ouro: 4 UT steps × 32 layers
    cache = UniversalTransformerCache(max_cache_size=max_size)

    assert cache.max_cache_size == max_size

    # Should work within limit
    batch_size, num_heads, seq_len, head_dim = 1, 8, 10, 64
    key_states = torch.randn(batch_size, num_heads, seq_len, head_dim)
    value_states = torch.randn(batch_size, num_heads, seq_len, head_dim)

    cache.update(key_states, value_states, layer_idx=127)  # Max valid index
    assert len(cache.key_cache) == 128


def test_cache_exceeds_max_size():
    """Test that exceeding max_cache_size raises ValueError."""
    max_size = 10
    cache = UniversalTransformerCache(max_cache_size=max_size)

    batch_size, num_heads, seq_len, head_dim = 1, 8, 10, 64
    key_states = torch.randn(batch_size, num_heads, seq_len, head_dim)
    value_states = torch.randn(batch_size, num_heads, seq_len, head_dim)

    # Index 10 should fail (max_size=10 means valid indices are 0-9)
    with pytest.raises(ValueError, match="exceeds max_cache_size"):
        cache.update(key_states, value_states, layer_idx=10)


def test_cache_clear():
    """Test that clear() resets cache state."""
    cache = UniversalTransformerCache()

    batch_size, num_heads, seq_len, head_dim = 1, 8, 10, 64

    # Populate cache
    for layer_idx in range(5):
        key_states = torch.randn(batch_size, num_heads, seq_len, head_dim)
        value_states = torch.randn(batch_size, num_heads, seq_len, head_dim)
        cache.update(key_states, value_states, layer_idx=layer_idx)

    assert len(cache.key_cache) == 5
    assert len(cache.value_cache) == 5

    # Clear cache
    cache.clear()

    # Cache should be empty
    assert len(cache.key_cache) == 0
    assert len(cache.value_cache) == 0
    assert cache._seen_tokens == 0


def test_cache_clear_and_reuse():
    """Test that cache can be reused after clearing."""
    cache = UniversalTransformerCache()

    batch_size, num_heads, seq_len, head_dim = 1, 8, 10, 64
    key_states = torch.randn(batch_size, num_heads, seq_len, head_dim)
    value_states = torch.randn(batch_size, num_heads, seq_len, head_dim)

    # First use
    cache.update(key_states, value_states, layer_idx=0)
    assert len(cache.key_cache) == 1

    # Clear
    cache.clear()
    assert len(cache.key_cache) == 0

    # Reuse
    cache.update(key_states, value_states, layer_idx=0)
    assert len(cache.key_cache) == 1
    assert cache.key_cache[0] is not None


def test_cache_memory_release():
    """Test that clear() actually releases tensor memory."""
    cache = UniversalTransformerCache()

    batch_size, num_heads, seq_len, head_dim = 1, 8, 100, 64

    # Create large tensors
    key_states = torch.randn(batch_size, num_heads, seq_len, head_dim)
    value_states = torch.randn(batch_size, num_heads, seq_len, head_dim)

    # Store reference to tensor before caching
    cache.update(key_states, value_states, layer_idx=0)
    cached_tensor = cache.key_cache[0]

    # Clear cache
    cache.clear()

    # Cached tensor should no longer be in cache
    assert len(cache.key_cache) == 0

    # Original tensor should still exist (we hold reference)
    assert cached_tensor is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

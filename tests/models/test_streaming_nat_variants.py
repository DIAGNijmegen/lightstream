"""Synthetic model checks with the explicit CUDA NATTEN backend."""

import os

import pytest
import torch

pytestmark = [pytest.mark.cuda, pytest.mark.cuda_integration, pytest.mark.natten]


@pytest.fixture
def factories(variant):
    """Load both layouts only after the owner opts in and CUDA is available."""
    if os.environ.get("LIGHTSTREAM_REQUIRE_NATTEN") != "1":
        pytest.skip("Set LIGHTSTREAM_REQUIRE_NATTEN=1 on the NATTEN host")
    if not torch.cuda.is_available():
        pytest.fail("The synthetic NAT checks require CUDA")

    from lightstream.models import nat

    reference = getattr(nat, "nat_" + variant)
    nchw = getattr(nat, "nchw_nat_" + variant)
    with torch.device("cuda"):
        yield reference, nchw


@pytest.mark.parametrize(("variant", "embed_dim"), [("nano", 32), ("pico", 16)])
def test_synthetic_nhwc_factories_match_nchw_configuration(factories, embed_dim):
    reference_factory, nchw_factory = factories
    reference = reference_factory().cuda()
    model = nchw_factory(attention_backend="natten").cuda()

    assert reference.embed_dim == model.embed_dim == embed_dim
    assert reference.mlp_ratio == model.mlp_ratio == 2
    assert [level.depth for level in reference.levels] == [3, 4, 6, 5]
    assert [level.blocks[0].num_heads for level in reference.levels] == [1, 2, 4, 8]
    assert all(
        level.blocks[0].attn.kernel_size in (7, (7, 7)) for level in reference.levels
    )
    assert all(not level.blocks[0].layer_scale for level in reference.levels)
    assert all(
        isinstance(block.drop_path, torch.nn.Identity)
        for level in reference.levels
        for block in level.blocks
    )


@pytest.mark.parametrize("variant", ["nano", "pico"])
def test_synthetic_nhwc_factories_reject_pretrained(factories):
    factory, _ = factories
    with pytest.raises(ValueError, match="no pretrained checkpoint exists"):
        factory(pretrained=True)


@pytest.mark.parametrize(("variant", "embed_dim"), [("nano", 32), ("pico", 16)])
def test_synthetic_nchw_factory_accepts_direct_state_dict(factories, embed_dim):
    _, factory = factories
    torch.manual_seed(7)
    source = factory(attention_backend="natten").cuda().eval()
    restored = factory(attention_backend="natten").cuda().eval()
    assert source.embed_dim == restored.embed_dim == embed_dim
    result = restored.load_state_dict(source.state_dict(), strict=True)
    assert result.missing_keys == []
    assert result.unexpected_keys == []

    # Four stages reduce each axis by 32. The last 7-wide window needs 7 cells.
    inputs = torch.randn(1, 3, 224, 224, device="cuda")
    with torch.no_grad():
        expected = source(inputs)
        actual = restored(inputs)
    assert actual.is_cuda and expected.is_cuda
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

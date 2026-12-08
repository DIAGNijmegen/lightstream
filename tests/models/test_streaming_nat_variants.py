import pytest
import torch

pytest.importorskip("timm")
pytest.importorskip("natten")

from lightstream.models.nat import (
    nchw_nat_nano,
    nchw_nat_pico,
    nat_nano,
    nat_pico,
)


@pytest.mark.parametrize(
    ("reference_factory", "nchw_factory", "embed_dim"),
    [
        (nat_nano, nchw_nat_nano, 32),
        (nat_pico, nchw_nat_pico, 16),
    ],
)
def test_synthetic_nhwc_factories_match_nchw_configuration(
    reference_factory, nchw_factory, embed_dim
):
    reference = reference_factory()
    model = nchw_factory()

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


@pytest.mark.parametrize("factory", [nat_nano, nat_pico])
def test_synthetic_nhwc_factories_reject_pretrained(factory):
    with pytest.raises(ValueError, match="no pretrained checkpoint exists"):
        factory(pretrained=True)


@pytest.mark.parametrize(
    ("factory", "embed_dim"),
    [
        (nchw_nat_nano, 32),
        (nchw_nat_pico, 16),
    ],
)
def test_synthetic_nchw_factory_accepts_direct_state_dict(factory, embed_dim):
    torch.manual_seed(7)
    source = factory().eval()
    restored = factory().eval()
    result = restored.load_state_dict(source.state_dict(), strict=True)
    assert result.missing_keys == []
    assert result.unexpected_keys == []

    inputs = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        expected = source(inputs)
        actual = restored(inputs)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

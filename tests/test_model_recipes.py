import torch

from satscene.model import build_model, recipe_param_groups


def _rates(groups):
    rates = {}
    for group in groups:
        rates.setdefault(group["group_name"].rsplit("_", 1)[0], group["lr"])
    return rates


def test_convnext_layer_decay_groups_stem_stages_and_head():
    model = build_model(
        14, "convnextv2_tiny.fcmae_ft_in1k", pretrained=False, img_size=224
    )
    groups = recipe_param_groups(model, "convnext_llrd", 1.5e-4, 4.5e-4, 1e-4)
    rates = _rates(groups)

    assert abs(rates["backbone_stem"] - 5e-5) < 1e-12
    assert abs(rates["backbone_stage_0"] - 1e-4) < 1e-12
    assert abs(rates["backbone_body"] - 1.5e-4) < 1e-12
    assert abs(rates["head"] - 4.5e-4) < 1e-12


def test_swin_partial_freeze_only_disables_first_two_stages():
    model = build_model(
        14, "swinv2_tiny_window8_256.ms_in1k", pretrained=False, img_size=256
    )
    groups = recipe_param_groups(model, "swin_partial_freeze", 3e-5, 2e-4, 1e-4)

    assert all(not parameter.requires_grad for parameter in model.layers[0].parameters())
    assert all(not parameter.requires_grad for parameter in model.layers[1].parameters())
    assert all(parameter.requires_grad for parameter in model.layers[2].parameters())
    assert all(parameter.requires_grad for parameter in model.layers[3].parameters())
    rates = _rates(groups)
    assert rates["backbone_body"] == 3e-5
    assert rates["head"] == 2e-4


def test_linear_probe_freezes_backbone_and_keeps_classifier_trainable():
    model = build_model(
        14, "vit_small_patch14_dinov2.lvd142m", pretrained=False, img_size=224
    )
    groups = recipe_param_groups(model, "dino_linear_probe", 0.0, 1e-3, 1e-4)

    classifier_ids = {id(parameter) for parameter in model.get_classifier().parameters()}
    assert all(
        parameter.requires_grad == (id(parameter) in classifier_ids)
        for parameter in model.parameters()
    )
    assert all("head_" in group["group_name"] for group in groups)


def test_dino_last_blocks_freezes_early_transformer_and_updates_head():
    model = build_model(
        14, "vit_small_patch14_dinov2.lvd142m", pretrained=False, img_size=224
    )
    groups = recipe_param_groups(model, "dino_last_blocks", 1e-6, 1e-4, 1e-4)

    assert all(
        not parameter.requires_grad
        for block in model.blocks[:-2]
        for parameter in block.parameters()
    )
    assert all(
        parameter.requires_grad
        for block in model.blocks[-2:]
        for parameter in block.parameters()
    )
    assert all(parameter.requires_grad for parameter in model.get_classifier().parameters())
    assert {
        group["group_name"].removesuffix("_no_decay").removesuffix("_decay")
        for group in groups
    } == {
        "backbone_body", "head",
    }

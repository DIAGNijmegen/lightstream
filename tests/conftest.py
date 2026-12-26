"""Conservative device classification pending the full test audit."""

import pytest


_CPU_SAFE = {
    "tests/engine/test_shared_outputs.py::test_nested_output_round_trip_and_compatibility_aliases",
    "tests/engine/test_shared_outputs.py::test_root_tensor_path_and_round_trip",
    "tests/engine/test_shared_outputs.py::test_fx_and_native_mixed_head_paths_match",
    "tests/test_device_selection.py::test_device_classification",
    "tests/test_device_selection.py::test_pytest_marker_selection",
    "tests/preparation/test_registry.py::test_exact_inherited_and_ambiguous",
    "tests/preparation/test_registry.py::test_copy_replacement_and_atomic_bulk",
    "tests/preparation/test_registry.py::test_decorators_and_separate_target_kinds",
    "tests/preparation/test_registry.py::test_identities_distinguish_targets_and_provider_versions",
    "tests/preparation/test_registry.py::test_import_order_does_not_mutate_existing_registry",
    "tests/preparation/test_registry.py::test_function_identity_versions_and_collisions",
    "tests/preparation/test_registry.py::test_invalid_bulk_and_streaming_layer",
    "tests/preparation/test_registry.py::test_function_targets_reject_stateful_callables_and_support_descriptors",
    "tests/engine/test_saliency_diagnostics.py::test_candidate_summary_uses_gradient_tolerance_for_errors",
    "tests/engine/test_saliency_diagnostics.py::test_candidate_with_only_sub_tolerance_zero_noise_passes",
    "tests/engine/test_saliency_diagnostics.py::test_verbose_candidate_summary_includes_complete_mismatch_arrays",
    "tests/engine/test_saliency_diagnostics.py::test_production_disagreement_fails_the_regression",
    "tests/engine/test_saliency_diagnostics.py::test_raw_and_production_must_match_each_other",
    "tests/engine/test_saliency_diagnostics.py::test_missing_additive_writes_are_reported_by_boundary_and_sides",
    "tests/engine/test_saliency_diagnostics.py::test_missing_additive_write_coordinates_are_bounded_unless_verbose",
    "tests/engine/test_saliency_diagnostics.py::test_default_report_is_compact_and_ignores_counterfactual_divergence",
    "tests/layers/test_layers_package.py::test_layers_package_exports_are_same_objects_as_concrete_modules",
    "tests/engine/test_output_structure_forward_backward.py::test_flatten_output_paths_preserve_nested_order_and_names",
    "tests/engine/test_output_structure_forward_backward.py::test_named_output_strides_provides_immutable_path_lookup",
}
_CUDA = {
    "tests/engine/test_engine_config_cache.py::test_backward_replay_uses_autocast_only_for_low_precision",
    "tests/layers/test_natten_gpu_smoke.py::test_direct_engine_real_natten_cuda_forward_backward",
}
_NATTEN = {
    "tests/layers/test_natten_gpu_smoke.py::test_direct_engine_real_natten_cuda_forward_backward",
}


def _device_marks(nodeid):
    """Return audited marks for a test, including parametrized cases."""
    test_id = nodeid.split("[", 1)[0]
    marks = tuple(name for name, ids in (("cpu_safe", _CPU_SAFE), ("cuda", _CUDA),
                                        ("natten", _NATTEN)) if test_id in ids)
    return marks or ("legacy",)


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items):
    """Apply classifications before pytest evaluates its marker expression."""
    for item in items:
        for name in _device_marks(item.nodeid):
            item.add_marker(getattr(pytest.mark, name))

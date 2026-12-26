# Lightstream test inventory

Source snapshot of `refactor` at `e17d3c7`. The 37 test files contain 267 named test functions before pytest expands parameter combinations. This is a reading guide based on source definitions, not a test run or a coverage report. Each link points to the original definition in this checkout.

**How to read the checks.** Forward means computing predictions. Replay means running tiles again to calculate gradients. A head is one model output. A reducer combines spatial values, for example into a single prediction. A mask selects which pixels count. Ownership determines which tile writes an overlapping output. NATTEN is the neighborhood attention backend.

## Where to look

| Area | Files | Functions | What a failure could mean |
|---|---:|---:|---|
| [engine](#engine) | 9 | 69 | Tiles leave gaps, double count pixels, lose gradients or retain old state. |
| [layers](#layers) | 9 | 90 | A specialized layer changes model behavior or mishandles edges. |
| [models](#models) | 4 | 8 | A model factory, checkpoint or downsampling grid changed. |
| [modules](#modules) | 4 | 23 | Public preparation, cache reuse or worker coordination broke. |
| [reducers](#reducers) | 10 | 72 | Pooling or loss calculations differ when data is split across tiles. |
| [examples](#examples) | 1 | 5 | The gradient comparison examples report incorrect results. |

## Migration guidance

Keep checks for observable behavior, including regression cases. Combine repeated model setup and numerical comparisons. For legacy probe, statistics and conversion tests, identify the guarantee first. Move geometry checks to analytical examples, retain restoration and gradient checks, and retire assertions that only exercise deleted machinery. Keep real GPU checks separate from CPU substitutes. Preserve the two-worker failure checks.

This file records the starting point. During migration, maintain a current test guide in `tests/README.md` and record where each check moved, what replaced it or why it was retired. Update links when definitions move.

## engine

### [test_analytical_multi_output.py](tests/engine/test_analytical_multi_output.py) (2)

- [`test_analytical_mixed_stride_outputs_and_reducer`](tests/engine/test_analytical_multi_output.py#L32) — Compare coarse, fine and pooled outputs and gradients with and without a mask.
- [`test_analytical_resampled_gate_module_and_operator_match`](tests/engine/test_analytical_multi_output.py#L88) — Check that a resampled gate behaves the same as a module or an operator.

### [test_constructor_failure_restore.py](tests/engine/test_constructor_failure_restore.py) (7)

- [`test_constructor_restores_model_after_callback_failure`](tests/engine/test_constructor_failure_restore.py#L13) — Undo changes when a preparation callback fails.
- [`test_stale_raw_cache_runs_preprocessing`](tests/engine/test_constructor_failure_restore.py#L32) — Run preprocessing when a supplied cache is stale.
- [`test_compatible_cache_skips_model_copy_and_callbacks`](tests/engine/test_constructor_failure_restore.py#L45) — Skip copying and callbacks for compatible cached geometry.
- [`test_fresh_prepare_uses_current_weights_and_restores_before_after_callback`](tests/engine/test_constructor_failure_restore.py#L73) — Use current weights and restore them before the final callback.
- [`test_failed_partial_conversion_restores_original_model`](tests/engine/test_constructor_failure_restore.py#L112) — Restore the original model after installation fails partway.
- [`test_compatible_constructor_cache_partial_conversion_failure_rolls_back`](tests/engine/test_constructor_failure_restore.py#L157) — Undo a partial installation even when the cache was valid.
- [`test_repeated_saliency_enable_disable_cleans_hooks`](tests/engine/test_constructor_failure_restore.py#L214) — Prevent saliency hooks accumulating across repeated toggles.

### [test_engine_config_cache.py](tests/engine/test_engine_config_cache.py) (10)

- [`test_internal_alignment_combines_input_stride_with_local_pool_stride`](tests/engine/test_engine_config_cache.py#L123) — Include both input and pooling strides when aligning tiles.
- [`test_internal_alignment_uses_lcm_not_numerical_maximum`](tests/engine/test_engine_config_cache.py#L138) — Combine incompatible alignment periods using their least common multiple.
- [`test_backward_replay_uses_autocast_only_for_low_precision`](tests/engine/test_engine_config_cache.py#L162) — Enable autocast during replay only for reduced precision.
- [`test_convert_and_reset_every_supported_layer_type`](tests/engine/test_engine_config_cache.py#L200) — Install and restore every supported specialized layer.
- [`test_forward_statistics_store_and_preserve_dilated_conv2d_dilation`](tests/engine/test_engine_config_cache.py#L243) — Keep convolution dilation in recorded geometry.
- [`test_backward_statistics_use_dilated_effective_kernel_for_overlap`](tests/engine/test_engine_config_cache.py#L291) — Include dilation in the overlap needed for backward.
- [`test_batch_norm_checkpoint_state_is_restored_and_does_not_affect_tile_cache`](tests/engine/test_engine_config_cache.py#L301) — Preserve batch normalization state without tying geometry to checkpoint values.
- [`test_scnn_repeated_forward_backward_cycles_and_cached_statistics_reset_state`](tests/engine/test_engine_config_cache.py#L364) — Clear temporary state between repeated cached passes.
- [`test_single_head_backward_tile_step_rounds_down_to_internal_alignment`](tests/engine/test_engine_config_cache.py#L446) — Round replay steps down to an aligned distance.
- [`test_single_head_backward_alignment_debug_allows_edge_snapped_tiles`](tests/engine/test_engine_config_cache.py#L470) — Accept final tiles shifted to the image edge.

### [test_engine_reducer_integration.py](tests/engine/test_engine_reducer_integration.py) (24)

- [`test_scnn_forward_all_reducer_heads_parity`](tests/engine/test_engine_reducer_integration.py#L218) — Compare outputs when every head is a reducer.
- [`test_scnn_forward_mixed_reducer_non_reducer_heads_parity`](tests/engine/test_engine_reducer_integration.py#L235) — Mix reduced and dense outputs without changing predictions.
- [`test_scnn_forward_border_tiles_parity_small_image_large_tile`](tests/engine/test_engine_reducer_integration.py#L252) — Handle an image smaller than the tile.
- [`test_scnn_backward_reducer_replay_consumed_debug_mode`](tests/engine/test_engine_reducer_integration.py#L267) — Detect unconsumed replay state in debug mode.
- [`test_scnn_backward_structure_mismatch_error`](tests/engine/test_engine_reducer_integration.py#L282) — Reject gradients with the wrong nested structure.
- [`test_scnn_backward_reducer_head_gradient_shape_mismatch_error`](tests/engine/test_engine_reducer_integration.py#L295) — Reject a gradient with the wrong shape.
- [`test_scnn_backward_requires_forward_for_reducer_heads`](tests/engine/test_engine_reducer_integration.py#L311) — Require a previous forward for reducer replay.
- [`test_scnn_converts_reducer_heads_to_streaming_types`](tests/engine/test_engine_reducer_integration.py#L332) — Install streaming counterparts for reducer heads.
- [`test_scnn_gem_conversion_forward_backward_parity`](tests/engine/test_engine_reducer_integration.py#L338) — Compare generalized mean pooling values and gradients.
- [`test_scnn_shared_r_gem_reducers_forward_backward_parity`](tests/engine/test_engine_reducer_integration.py#L383) — Keep shared pooling exponents and their gradients correct.
- [`test_scnn_mixed_head_reducer_mapping_stable`](tests/engine/test_engine_reducer_integration.py#L441) — Keep public outputs mapped to the right internal heads.
- [`test_scnn_multi_input_reducer_forward_odd_borders_with_mask_parity`](tests/engine/test_engine_reducer_integration.py#L462) — Check masked multi-input pooling at odd borders.
- [`test_scnn_multi_input_reducer_backward_positional_input_parity_streaming_vs_nonstreaming`](tests/engine/test_engine_reducer_integration.py#L477) — Route gradients to the correct positional inputs.
- [`test_ngwp_passthrough_preserves_two_input_payload_order`](tests/engine/test_engine_reducer_integration.py#L503) — Keep the two NGWP pooling inputs in order.
- [`test_scnn_four_ngwp_heads_regenerate_eight_tensor_tile_payload_and_forward_parity`](tests/engine/test_engine_reducer_integration.py#L522) — Reconstruct eight internal tensors for four NGWP outputs.
- [`test_scnn_four_ngwp_heads_backward_replay_gradient_parity_for_both_inputs`](tests/engine/test_engine_reducer_integration.py#L543) — Replay both inputs of all four NGWP heads.
- [`test_scnn_single_input_reducers_compatibility_unchanged`](tests/engine/test_engine_reducer_integration.py#L579) — Preserve existing single-input behavior.
- [`test_scnn_releases_slide_references_after_backward`](tests/engine/test_engine_reducer_integration.py#L597) — Release image references after backward.
- [`test_scnn_releases_slide_references_after_inference_forward`](tests/engine/test_engine_reducer_integration.py#L612) — Release image references after inference.
- [`test_scnn_reuses_unchanged_input_transfer_for_backward`](tests/engine/test_engine_reducer_integration.py#L626) — Reuse an unchanged input transfer for replay.
- [`test_scnn_multi_input_reducer_failure_on_shape_mismatch`](tests/engine/test_engine_reducer_integration.py#L645) — Reject incompatible reducer input shapes.
- [`test_scnn_multi_input_reducer_failure_on_input_order_mismatch`](tests/engine/test_engine_reducer_integration.py#L658) — Reject the wrong reducer input order.
- [`test_fused_attention_gem_adapter_captures_all_inputs`](tests/engine/test_engine_reducer_integration.py#L667) — Capture every input to fused attention pooling.
- [`test_scnn_fused_attention_gem_internal_payload_count_shrinks_to_two`](tests/engine/test_engine_reducer_integration.py#L676) — Use only two internal tensors for fused attention pooling.

### [test_output_structure_forward_backward.py](tests/engine/test_output_structure_forward_backward.py) (3)

- [`test_flatten_output_paths_preserve_nested_order_and_names`](tests/engine/test_output_structure_forward_backward.py#L11) — Keep nested output names and order when flattening.
- [`test_named_output_strides_provides_immutable_path_lookup`](tests/engine/test_output_structure_forward_backward.py#L23) — Expose output strides by path without allowing edits.
- [`test_strided_conv_backward_accepts_gap_before_shifted_final_replay_row`](tests/engine/test_output_structure_forward_backward.py#L36) — Handle a gap before a shifted final row during replay.

### [test_reducer_masks.py](tests/engine/test_reducer_masks.py) (7)

- [`test_resize_nearest_bool_mask_matches_interpolate_for_all_chunk_sizes`](tests/engine/test_reducer_masks.py#L40) — Match nearest-neighbor resizing for every chunk size.
- [`test_resize_nearest_bool_mask_chunked_path_never_uses_float_interpolation`](tests/engine/test_reducer_masks.py#L53) — Keep chunked masks boolean without floating-point interpolation.
- [`test_scnn_input_resolution_mask_for_input_resolution_reducer`](tests/engine/test_reducer_masks.py#L66) — Accept a mask already at input resolution.
- [`test_scnn_downsampled_reducer_mask_matches_reduced_feature_map`](tests/engine/test_reducer_masks.py#L84) — Use an already downsampled mask on its matching grid.
- [`test_scnn_downsampled_reducer_resizes_input_domain_mask`](tests/engine/test_reducer_masks.py#L99) — Resize an input mask for a lower-resolution head.
- [`test_scnn_multi_head_masks_are_resized_in_each_reducer_output_domain`](tests/engine/test_reducer_masks.py#L120) — Resize masks separately for each head’s grid.
- [`test_scnn_too_small_reducer_mask_fails_at_reducer_slice_site`](tests/engine/test_reducer_masks.py#L143) — Report undersized masks at the failing slice.

### [test_saliency.py](tests/engine/test_saliency.py) (6)

- [`test_saliency_diagnostic_state_is_opt_in`](tests/engine/test_saliency.py#L21) — Allocate diagnostic state only when requested.
- [`test_saliency_backward_matches_reference_for_shifted_boundary_tiles`](tests/engine/test_saliency.py#L46) — Match full-image gradients at shifted edges.
- [`test_saliency_hook_adds_overlapping_input_gradient_contributions`](tests/engine/test_saliency.py#L116) — Add gradient contributions where tiles overlap.
- [`test_saliency_coverage_distinguishes_zero_write_from_unvisited_coordinate`](tests/engine/test_saliency.py#L151) — Distinguish a written zero from a missed pixel.
- [`test_saliency_raw_placement_uses_input_coordinates_for_strided_first_conv`](tests/engine/test_saliency.py#L177) — Place gradients in image coordinates after a strided first layer.
- [`test_saliency_diagnostics_capture_stages_without_changing_production_map`](tests/engine/test_saliency.py#L204) — Inspect intermediate maps without changing the result.

### [test_saliency_diagnostics.py](tests/engine/test_saliency_diagnostics.py) (8)

- [`test_candidate_summary_uses_gradient_tolerance_for_errors`](tests/engine/test_saliency_diagnostics.py#L9) — Apply gradient tolerance when summarizing errors.
- [`test_candidate_with_only_sub_tolerance_zero_noise_passes`](tests/engine/test_saliency_diagnostics.py#L54) — Accept tiny numerical noise around zero.
- [`test_verbose_candidate_summary_includes_complete_mismatch_arrays`](tests/engine/test_saliency_diagnostics.py#L74) — Include complete mismatch arrays in verbose reports.
- [`test_production_disagreement_fails_the_regression`](tests/engine/test_saliency_diagnostics.py#L96) — Fail when the actual production map differs.
- [`test_raw_and_production_must_match_each_other`](tests/engine/test_saliency_diagnostics.py#L116) — Require raw and published maps to agree.
- [`test_missing_additive_writes_are_reported_by_boundary_and_sides`](tests/engine/test_saliency_diagnostics.py#L133) — Locate missing additions by boundary and side.
- [`test_missing_additive_write_coordinates_are_bounded_unless_verbose`](tests/engine/test_saliency_diagnostics.py#L174) — Limit coordinate lists unless verbose output is requested.
- [`test_default_report_is_compact_and_ignores_counterfactual_divergence`](tests/engine/test_saliency_diagnostics.py#L210) — Keep default reports short and ignore hypothetical alternatives.

### [test_tile_geometry.py](tests/engine/test_tile_geometry.py) (2)

- [`test_strided_conv_full_output_shape_and_tile_placement_preserve_phase`](tests/engine/test_tile_geometry.py#L16) — Preserve grid alignment and output shape after a strided convolution.
- [`test_multiple_strided_convs_propagate_full_output_size_layer_by_layer`](tests/engine/test_tile_geometry.py#L38) — Compute output size through several strides in sequence.

## layers

### [test_layers_package.py](tests/layers/test_layers_package.py) (1)

- [`test_layers_package_exports_are_same_objects_as_concrete_modules`](tests/layers/test_layers_package.py#L36) — Keep public layer aliases identical to their implementations.

### [test_nat_statistics.py](tests/layers/test_nat_statistics.py) (1)

- [`test_nat_statistics_derive_validity_from_input_and_declared_support`](tests/layers/test_nat_statistics.py#L36) — Derive valid attention regions from input validity and neighborhood size.

### [test_natten_gpu_smoke.py](tests/layers/test_natten_gpu_smoke.py) (1)

- [`test_direct_engine_real_natten_cuda_forward_backward`](tests/layers/test_natten_gpu_smoke.py#L12) — Exercise real CUDA neighborhood attention in both directions.

### [test_statisticsprobe.py](tests/layers/test_statisticsprobe.py) (2)

- [`test_probe_arithmetic_support_and_branch_gradients`](tests/layers/test_statisticsprobe.py#L17) — Preserve support and branch gradients through probe arithmetic.
- [`test_statistics_probe_is_an_identity_in_ordinary_execution`](tests/layers/test_statisticsprobe.py#L48) — Keep the probe an identity during ordinary execution.

### [test_streaminglayernorm.py](tests/layers/test_streaminglayernorm.py) (27)

- [`test_channel_layer_norm_matches_nhwc_layer_norm`](tests/layers/test_streaminglayernorm.py#L30) — Match normalization over the last channel axis.
- [`test_channel_layer_norm_statistics_passthrough_returns_input_identity`](tests/layers/test_streaminglayernorm.py#L42) — Pass input through unchanged during measurement.
- [`test_scnn_toggles_channel_layer_norm_statistics_passthrough`](tests/layers/test_streaminglayernorm.py#L58) — Toggle measurement passthrough correctly.
- [`test_channel_layer_norm_rejects_non_4d_input`](tests/layers/test_streaminglayernorm.py#L78) — Reject non-4D native input.
- [`test_channel_layer_norm_rejects_channel_mismatch`](tests/layers/test_streaminglayernorm.py#L85) — Reject native input with wrong channel count.
- [`test_channel_layer_norm_is_public_from_layers_package`](tests/layers/test_streaminglayernorm.py#L92) — Expose channel normalization publicly.
- [`test_constructor_considers_only_channel_layer_norm_streamable`](tests/layers/test_streaminglayernorm.py#L97) — Keep only supported channel normalization during setup.
- [`test_convert_to_identity_skips_children_of_kept_channel_layer_norm`](tests/layers/test_streaminglayernorm.py#L116) — Keep normalization children intact during temporary layer replacement.
- [`test_constant_statistics_setup_does_not_reinitialize_channel_layer_norm`](tests/layers/test_streaminglayernorm.py#L136) — Preserve normalization parameters during measurement setup.
- [`test_streaming_statistics_hooks_include_channel_layer_norm`](tests/layers/test_streaminglayernorm.py#L169) — Include channel normalization in legacy measurement hooks.
- [`test_streaming_channel_layer_norm_conversion_preserves_parameters_and_metadata`](tests/layers/test_streaminglayernorm.py#L200) — Keep parameters and configuration when installing streaming normalization.
- [`test_streaming_channel_layer_norm_state_dict_matches_channel_layer_norm_keys`](tests/layers/test_streaminglayernorm.py#L239) — Keep checkpoint keys with learned scale and bias.
- [`test_streaming_channel_layer_norm_state_dict_without_affine_matches_channel_layer_norm_keys`](tests/layers/test_streaminglayernorm.py#L251) — Keep checkpoint keys without learned scale and bias.
- [`test_channel_layer_norm_stores_constructor_metadata`](tests/layers/test_streaminglayernorm.py#L260) — Retain constructor settings.
- [`test_streaming_channel_layer_norm_conversion_uses_channel_layer_norm_metadata`](tests/layers/test_streaminglayernorm.py#L268) — Use stored settings during installation.
- [`test_streaming_channel_layer_norm_conversion_rejects_replaced_norm`](tests/layers/test_streaminglayernorm.py#L285) — Reject a replaced internal normalization module.
- [`test_scnn_converts_nested_channel_layer_norm_and_transfers_stats`](tests/layers/test_streaminglayernorm.py#L294) — Install nested normalization and transfer geometry.
- [`test_scnn_resets_streaming_channel_layer_norm_and_preserves_stats`](tests/layers/test_streaminglayernorm.py#L320) — Restore native normalization without losing geometry.
- [`test_streaming_channel_layer_norm_matches_channel_layer_norm_forward_and_backward`](tests/layers/test_streaminglayernorm.py#L343) — Compare layer outputs and gradients with native normalization.
- [`test_streaming_channel_layer_norm_affine_grads_include_all_upstream_contributions`](tests/layers/test_streaminglayernorm.py#L380) — Sum all contributions to scale and bias gradients.
- [`test_streaming_channel_layer_norm_without_affine_backpropagates_input`](tests/layers/test_streaminglayernorm.py#L405) — Propagate input gradients without learned parameters.
- [`test_backward_streaming_module_predicate_includes_existing_and_layer_norm_types`](tests/layers/test_streaminglayernorm.py#L430) — Recognize normalization among backward-aware layers.
- [`test_scnn_channel_layer_norm_forward_backward_parity`](tests/layers/test_streaminglayernorm.py#L545) — Compare full engine results and gradients with normalization.
- [`test_scnn_channel_layer_norm_elementwise_affine_false_forward_backward_parity`](tests/layers/test_streaminglayernorm.py#L549) — Repeat engine parity without learned scale or bias.
- [`test_scnn_pointwise_after_channel_layer_norm_shifted_overlap_gradients`](tests/layers/test_streaminglayernorm.py#L553) — Keep gradients through pointwise operations on shifted overlaps.
- [`test_streaming_channel_layer_norm_rejects_non_4d_input`](tests/layers/test_streaminglayernorm.py#L675) — Reject non-4D streaming input.
- [`test_streaming_channel_layer_norm_rejects_channel_mismatch`](tests/layers/test_streaminglayernorm.py#L682) — Reject streaming input with wrong channel count.

### [test_streaminglayerscale.py](tests/layers/test_streaminglayerscale.py) (11)

- [`test_layer_scale_scalar_shape_forward_matches_raw_multiplication`](tests/layers/test_streaminglayerscale.py#L14) — Match ordinary scalar multiplication.
- [`test_layer_scale_channel_shape_broadcasts_across_spatial_dimensions`](tests/layers/test_streaminglayerscale.py#L22) — Broadcast channel scales over spatial dimensions.
- [`test_layer_scale_broadcasts_supported_shapes`](tests/layers/test_streaminglayerscale.py#L31) — Accept all supported scale shapes.
- [`test_layer_scale_defaults_to_identity_at_initialization_multiplier_zero`](tests/layers/test_streaminglayerscale.py#L38) — Start as identity with a zero initialization multiplier.
- [`test_layer_scale_rejects_unbroadcastable_shape_with_clear_message`](tests/layers/test_streaminglayerscale.py#L44) — Explain incompatible broadcast shapes.
- [`test_streaming_layer_scale_round_trip_preserves_state_dict_metadata`](tests/layers/test_streaminglayerscale.py#L50) — Keep checkpoint metadata through installation and restoration.
- [`test_streaming_layer_scale_public_export`](tests/layers/test_streaminglayerscale.py#L69) — Expose the streaming layer publicly.
- [`test_constructor_keeps_layer_scale_streamable`](tests/layers/test_streaminglayerscale.py#L74) — Keep scaling active during setup.
- [`test_scnn_layer_scale_forward_backward_parity`](tests/layers/test_streaminglayerscale.py#L95) — Compare streamed outputs and gradients with full execution.
- [`test_scnn_layer_scale_reducer_head_forward_backward_scale_gradient_parity`](tests/layers/test_streaminglayerscale.py#L155) — Keep scale gradients through a reducer head.
- [`test_scnn_layer_scale_accumulates_spatial_dependencies_across_shifted_tiles`](tests/layers/test_streaminglayerscale.py#L206) — Sum contributions across shifted tiles.

### [test_streamingmerge.py](tests/layers/test_streamingmerge.py) (7)

- [`test_streaming_merge_has_exact_eager_semantics`](tests/layers/test_streamingmerge.py#L15) — Match native merge arithmetic.
- [`test_streaming_merge_multiply_retains_pytorch_overflow_semantics`](tests/layers/test_streamingmerge.py#L22) — Keep PyTorch overflow behavior for multiplication.
- [`test_streaming_merge_multiply_statistics_mode_preserves_finite_gradients`](tests/layers/test_streamingmerge.py#L32) — Keep gradients finite in measurement mode.
- [`test_streaming_merge_rejects_unknown_mode`](tests/layers/test_streamingmerge.py#L46) — Reject unsupported merge operations.
- [`test_streaming_merge_requires_matching_spatial_shapes`](tests/layers/test_streamingmerge.py#L51) — Reject incompatible spatial grids.
- [`test_streaming_constructor_preserves_merge_boundaries`](tests/layers/test_streamingmerge.py#L56) — Keep merge boundaries during preparation.
- [`test_streaming_attention_residual_shifted_tiles_match_complete_input_gradient`](tests/layers/test_streamingmerge.py#L88) — Preserve full residual attention gradients on shifted tiles.

### [test_streamingneighborhoodattention.py](tests/layers/test_streamingneighborhoodattention.py) (16)

- [`test_named_nat_factory_rejects_nonzero_stochastic_rates`](tests/layers/test_streamingneighborhoodattention.py#L38) — Reject stochastic settings in named attention factories.
- [`test_nchw_nat_constructor_defaults_stochastic_rates_to_zero`](tests/layers/test_streamingneighborhoodattention.py#L45) — Default stochastic rates to zero.
- [`test_nchw_nat_rejects_nonzero_stochastic_rates`](tests/layers/test_streamingneighborhoodattention.py#L57) — Reject stochastic rates in channel-first models.
- [`test_close_diagnostics_identify_parameter_cycle_and_error_scales`](tests/layers/test_streamingneighborhoodattention.py#L181) — Report the failing parameter, iteration and error size.
- [`test_close_diagnostics_keep_image_gradients_in_input_coordinates`](tests/layers/test_streamingneighborhoodattention.py#L201) — Report input gradient errors in image coordinates.
- [`test_nchw_conv_downsampler_architecture`](tests/layers/test_streamingneighborhoodattention.py#L236) — Verify the channel-first convolutional downsampler layout.
- [`test_streaming_attention_supports_explicit_cuda_bfloat16_autocast`](tests/layers/test_streamingneighborhoodattention.py#L323) — Exercise explicit CUDA bfloat16 autocast.
- [`test_nchw_wrapper_and_manual_halo_oracle_match_values_gradients_and_step`](tests/layers/test_streamingneighborhoodattention.py#L536) — Compare wrapper values, gradients and optimizer updates against manual overlap handling.
- [`test_streaming_metadata_conversion_cache_and_restoration`](tests/layers/test_streamingneighborhoodattention.py#L567) — Preserve attention metadata through installation, caching and restoration.
- [`test_real_natten_nhwc_matches_untiled_nchw_wrapper`](tests/layers/test_streamingneighborhoodattention.py#L596) — Compare the real backend with the channel-first wrapper.
- [`test_real_natten_full_manual_and_streaming_match_everywhere`](tests/layers/test_streamingneighborhoodattention.py#L645) — Compare real full-image, manual and streamed attention.
- [`test_two_real_natten_layers_match_and_reset_unique_queries`](tests/layers/test_streamingneighborhoodattention.py#L730) — Reset query ownership correctly across two real attention layers.
- [`test_shifted_final_tiles_sparse_query_gradients_match_full_frame`](tests/layers/test_streamingneighborhoodattention.py#L871) — Match sparse gradients at shifted final tiles.
- [`test_channel_layer_norm_affine_gradients_keep_attention_halo_contributions`](tests/layers/test_streamingneighborhoodattention.py#L951) — Keep boundary contributions to normalization gradients.
- [`test_nat_small_default_rates_have_no_drop_path`](tests/layers/test_streamingneighborhoodattention.py#L998) — Disable random path dropping by default in the small model.
- [`test_first_nat_stage_shifted_tiles_preserve_downsampler_phase`](tests/layers/test_streamingneighborhoodattention.py#L1008) — Keep downsampling alignment at shifted attention tiles.

### [test_streamingupsample.py](tests/layers/test_streamingupsample.py) (24)

- [`test_streaming_upsample_roundtrip_preserves_fields_and_matches_interpolate`](tests/layers/test_streamingupsample.py#L25) — Preserve settings and interpolation results through restoration.
- [`test_streaming_upsample_from_torch_matches_interpolate`](tests/layers/test_streamingupsample.py#L51) — Match native interpolation after installation.
- [`test_streaming_upsample_nearest_matches_interpolate`](tests/layers/test_streamingupsample.py#L62) — Match nearest-neighbor interpolation.
- [`test_streaming_upsample_from_torch_nearest_matches_interpolate`](tests/layers/test_streamingupsample.py#L72) — Match nearest interpolation after conversion from PyTorch.
- [`test_streaming_upsample_to_torch_nearest_emits_valid_upsample`](tests/layers/test_streamingupsample.py#L84) — Restore a valid native nearest layer.
- [`test_streaming_upsample_rejects_align_corners_for_nearest`](tests/layers/test_streamingupsample.py#L96) — Reject corner alignment for nearest sampling.
- [`test_streaming_upsample_rejects_align_corners_true_for_bilinear`](tests/layers/test_streamingupsample.py#L101) — Reject bilinear interpolation with aligned corners.
- [`test_constructor_keeps_upsample_modules`](tests/layers/test_streamingupsample.py#L106) — Keep upsampling during preparation.
- [`test_constructor_converts_nearest_upsample_to_streaming_upsample`](tests/layers/test_streamingupsample.py#L112) — Install the nearest-neighbor streaming layer.
- [`test_bilinear_upsample_statistics_add_explicit_border_loss`](tests/layers/test_streamingupsample.py#L136) — Exclude unreliable bilinear edges.
- [`test_nearest_upsample_statistics_do_not_add_explicit_border_loss`](tests/layers/test_streamingupsample.py#L161) — Avoid extra edge loss for nearest-neighbor sampling.
- [`test_bilinear_upsample_statistics_scale_factor_loss_formula`](tests/layers/test_streamingupsample.py#L192) — Calculate bilinear border loss for the scale factor.
- [`test_streaming_upsample_backward_keeps_pre_upsample_coordinate_gradients`](tests/layers/test_streamingupsample.py#L218) — Keep gradients in low-resolution coordinates.
- [`test_streaming_upsample_backward_masks_input_gradient_with_backward_valid_lost`](tests/layers/test_streamingupsample.py#L235) — Mask invalid input gradients during replay.
- [`test_streaming_upsample_backward_valid_lost_is_side_aware`](tests/layers/test_streamingupsample.py#L249) — Respect real image boundaries when masking.
- [`test_streaming_upsample_backward_valid_lost_does_not_depend_on_seen_indices_ownership`](tests/layers/test_streamingupsample.py#L263) — Keep gradient validity independent of previously owned positions.
- [`test_bilinear_upsample_backward_keeps_shared_lowres_dependencies`](tests/layers/test_streamingupsample.py#L277) — Sum bilinear contributions shared by low-resolution pixels.
- [`test_local_rectification_shifted_tile_gradients_keep_bilinear_dependencies`](tests/layers/test_streamingupsample.py#L319) — Preserve interpolation dependencies through local correction at shifted tiles.
- [`test_upsample_statistics_store_pre_upsample_output_stride`](tests/layers/test_streamingupsample.py#L381) — Record the stride before upsampling.
- [`test_upsample_backward_statistics_store_backward_valid_lost`](tests/layers/test_streamingupsample.py#L406) — Record valid backward bounds.
- [`test_nearest_upsample_backward_statistics_do_not_store_bilinear_input_lost`](tests/layers/test_streamingupsample.py#L427) — Avoid bilinear-only metadata for nearest sampling.
- [`test_converted_nearest_upsample_uses_backward_valid_lost_without_bilinear_input_lost`](tests/layers/test_streamingupsample.py#L450) — Use correct backward bounds after nearest layer installation.
- [`test_safe_input_step_accounts_for_upsample_forward_and_backward_lost_regions`](tests/layers/test_streamingupsample.py#L482) — Include both forward and backward border loss in safe spacing.
- [`test_single_output_valid_input_step_is_reduced_by_upsample_safe_step_without_losing_alignment`](tests/layers/test_streamingupsample.py#L510) — Reduce tile spacing without breaking alignment.

## models

### [test_saliency.py](tests/models/test_saliency.py) (1)

- [`test_testnet_raw_saliency_candidate_characterizes_later_stage_regressions`](tests/models/test_saliency.py#L9) — Locate later-stage saliency regressions in the test network.

### [test_streaming_nat_constructor.py](tests/models/test_streaming_nat_constructor.py) (2)

- [`test_streaming_nat_fresh_statistics_preserve_natten_projections`](tests/models/test_streaming_nat_constructor.py#L33) — Keep learned attention projections during fresh preparation.
- [`test_named_nat_factory_uses_supplied_geometry_cache`](tests/models/test_streaming_nat_constructor.py#L53) — Use supplied geometry in the named attention factory.

### [test_streaming_nat_variants.py](tests/models/test_streaming_nat_variants.py) (3)

- [`test_synthetic_nhwc_factories_match_nchw_configuration`](tests/models/test_streaming_nat_variants.py#L22) — Match channel-first and channel-last factory settings.
- [`test_synthetic_nhwc_factories_reject_pretrained`](tests/models/test_streaming_nat_variants.py#L44) — Reject unavailable pretrained weights.
- [`test_synthetic_nchw_factory_accepts_direct_state_dict`](tests/models/test_streaming_nat_variants.py#L56) — Load a direct checkpoint into the channel-first model.

### [test_tile_geometry.py](tests/models/test_tile_geometry.py) (2)

- [`test_internal_alignment_includes_pools_and_streaming_convs_for_testnet_segment_model`](tests/models/test_tile_geometry.py#L42) — Combine pooling and convolution alignment in segmentation.
- [`test_internal_alignment_keeps_resnet_encoder_upsampling_decoder_tile_phase`](tests/models/test_tile_geometry.py#L71) — Preserve spatial alignment through the ResNet encoder and upsampling decoder.

## modules

### [test_prepare_streaming.py](tests/modules/test_prepare_streaming.py) (13)

- [`test_direct_engine_forward_backward_matches_reference`](tests/modules/test_prepare_streaming.py#L17) — Compare direct engine output and gradients with the reference.
- [`test_geometry_fingerprint_regenerates_changed_kernel`](tests/modules/test_prepare_streaming.py#L36) — Invalidate geometry when a kernel changes.
- [`test_direct_engine_checkpoint_and_lightning_engine_factory`](tests/modules/test_prepare_streaming.py#L51) — Check engine checkpoint and Lightning factory integration.
- [`test_resnet_factory_forwards_weights_options_and_keeps_batch_norm`](tests/modules/test_prepare_streaming.py#L67) — Pass through ResNet weight options and keep batch normalization.
- [`test_gamma_factory_keeps_family_and_user_callbacks`](tests/modules/test_prepare_streaming.py#L89) — Retain both family and user callbacks.
- [`test_nat_factory_accepts_zero_rates_and_in_memory_cache`](tests/modules/test_prepare_streaming.py#L107) — Accept zero stochastic rates and in-memory attention geometry.
- [`test_custom_family_factories_use_existing_recipes`](tests/modules/test_prepare_streaming.py#L134) — Keep custom model family recipes.
- [`test_every_named_factory_is_lazy_and_exposed_from_family`](tests/modules/test_prepare_streaming.py#L166) — Expose factories without eager loading.
- [`test_plot_does_not_mutate_constant_negative_image`](tests/modules/test_prepare_streaming.py#L194) — Avoid modifying a constant negative image when plotting.
- [`test_cache_miss_runs_callbacks_and_restores_weights_then_hit_skips_callbacks`](tests/modules/test_prepare_streaming.py#L204) — Restore weights after cold setup and skip callbacks on a hit.
- [`test_standard_factory_extracts_complete_spatial_backbone`](tests/modules/test_prepare_streaming.py#L238) — Extract the full spatial backbone.
- [`test_wss_has_three_encoder_stages_and_returns_four_outputs`](tests/modules/test_prepare_streaming.py#L271) — Retain three WSS stages and four outputs.
- [`test_sshr_encoder_retains_four_stages`](tests/modules/test_prepare_streaming.py#L280) — Retain four SSHR encoder stages.

### [test_streaming_module_gloo.py](tests/modules/test_streaming_module_gloo.py) (2)

- [`test_two_process_lightning_gloo_cache_and_failure_handshakes`](tests/modules/test_streaming_module_gloo.py#L56) — Coordinate cache use and installation failures across two CPU workers.
- [`test_two_process_builder_failure_is_shared_before_preparation`](tests/modules/test_streaming_module_gloo.py#L98) — Report a model construction failure to both workers before preparation.

### [test_streaming_public_api.py](tests/modules/test_streaming_public_api.py) (5)

- [`test_normalized_tiled_forward_backward_preserves_input`](tests/modules/test_streaming_public_api.py#L19) — Preserve the caller’s input through normalized forward and backward.
- [`test_supplied_geometry_cache_and_direct_engine_checkpoint`](tests/modules/test_streaming_public_api.py#L41) — Reuse supplied geometry and engine checkpoints.
- [`test_invalid_supplied_cache_remeasures_geometry`](tests/modules/test_streaming_public_api.py#L64) — Rebuild incompatible supplied geometry.
- [`test_lightning_precision_hook_keeps_engine_dtype`](tests/modules/test_streaming_public_api.py#L80) — Keep engine precision under Lightning.
- [`test_streaming_and_lightning_imports_are_lazy_and_legacy_api_is_gone`](tests/modules/test_streaming_public_api.py#L94) — Check lazy imports and removal of retired APIs.

### [test_tile_cache_store.py](tests/modules/test_tile_cache_store.py) (3)

- [`test_failed_atomic_publish_preserves_previous_cache_and_cleans_temp`](tests/modules/test_tile_cache_store.py#L11) — Preserve the previous file and clean temporary files on failed replacement.
- [`test_atomic_save_retains_format_and_does_not_mutate_supplied_geometry`](tests/modules/test_tile_cache_store.py#L29) — Save atomically without mutating supplied geometry.
- [`test_corrupt_cache_is_a_miss`](tests/modules/test_tile_cache_store.py#L42) — Treat a damaged file as a cache miss.

## reducers

### [test_additive_reducers.py](tests/reducers/test_additive_reducers.py) (6)

- [`test_custom_two_input_reducer_and_per_sample_masks`](tests/reducers/test_additive_reducers.py#L25) — Handle two custom inputs with per-sample masks.
- [`test_learnable_gem_parameter_identity_and_replay`](tests/reducers/test_additive_reducers.py#L39) — Keep a learned pooling parameter connected during replay.
- [`test_extreme_softmax_logits_merge_stably`](tests/reducers/test_additive_reducers.py#L62) — Combine extreme softmax scores stably.
- [`test_softmax_mse_empty_sample_has_finite_zero_gradient`](tests/reducers/test_additive_reducers.py#L75) — Return finite zero gradients for empty softmax MSE samples.
- [`test_custom_integer_count_end_to_end_and_checkpoint_identity`](tests/reducers/test_additive_reducers.py#L110) — Preserve custom integer counts across execution and checkpoints.
- [`test_kl_fully_masked_sample_has_finite_zero_gradient`](tests/reducers/test_additive_reducers.py#L139) — Return finite zero KL gradients for a fully masked sample.

### [test_attention_gem_reducers.py](tests/reducers/test_attention_gem_reducers.py) (18)

- [`test_attention_gem_streamed_stopgrad_matches_full_model`](tests/reducers/test_attention_gem_reducers.py#L54) — Match full execution when attention gradients are stopped.
- [`test_attention_gem_stopgrad_keeps_values_and_controls_attention`](tests/reducers/test_attention_gem_reducers.py#L100) — Stop attention gradients without changing values.
- [`test_attention_gem_replay_respects_output_clamp`](tests/reducers/test_attention_gem_reducers.py#L124) — Respect output clamping during replay.
- [`test_attention_gem_same_tensor_as_values_and_attention_retains_value_gradient`](tests/reducers/test_attention_gem_reducers.py#L155) — Preserve the value gradient when both paths share a tensor.
- [`test_attention_gem_uniform_mix_matches_direct_formula_masked_and_unmasked`](tests/reducers/test_attention_gem_reducers.py#L220) — Compare masked and unmasked uniform mixing with the formula.
- [`test_fused_attention_gem_uniform_mix_matches_direct_formula_after_branch_fusion_masked_and_unmasked`](tests/reducers/test_attention_gem_reducers.py#L233) — Check uniform mixing after branch fusion.
- [`test_attention_gem_streaming_backward_replay_matches_nonstreaming_value_and_logits`](tests/reducers/test_attention_gem_reducers.py#L268) — Compare replay gradients for values and attention scores.
- [`test_fused_attention_gem_streaming_backward_replay_matches_nonstreaming_values_and_logits`](tests/reducers/test_attention_gem_reducers.py#L300) — Compare fused replay gradients for values and scores.
- [`test_attention_gem_uniform_attention_eps_validation`](tests/reducers/test_attention_gem_reducers.py#L348) — Reject invalid uniform mixing weights.
- [`test_attention_gem_uniform_attention_eps_conversion_round_trip_preserves_value`](tests/reducers/test_attention_gem_reducers.py#L352) — Preserve mixing weight through restoration.
- [`test_fused_attention_gem_uniform_attention_eps_conversion_round_trip_preserves_value`](tests/reducers/test_attention_gem_reducers.py#L363) — Preserve fused mixing weight through restoration.
- [`test_attention_gem_uniform_attention_eps_default_matches_explicit_zero`](tests/reducers/test_attention_gem_reducers.py#L380) — Match the default mixing weight to zero.
- [`test_gem_reducer_learnable_r_constructor_registers_parameter`](tests/reducers/test_attention_gem_reducers.py#L404) — Register a learned pooling exponent.
- [`test_gem_reducer_legacy_r_constructor_registers_learnable_parameter`](tests/reducers/test_attention_gem_reducers.py#L412) — Preserve the older learned exponent constructor.
- [`test_gem_reducer_accepts_shared_r_parameter`](tests/reducers/test_attention_gem_reducers.py#L420) — Accept a shared exponent parameter.
- [`test_streaming_gem_reducer_accepts_shared_r_parameter_with_separate_state`](tests/reducers/test_attention_gem_reducers.py#L433) — Share the exponent while keeping separate streaming state.
- [`test_gem_reducer_adapter_preserves_learnable_parameter_identity`](tests/reducers/test_attention_gem_reducers.py#L441) — Keep the same parameter object in the adapter.
- [`test_attention_gem_streaming_passthrough_logit_bias_gradient_uniform_shift_parity`](tests/reducers/test_attention_gem_reducers.py#L447) — Match logit bias gradients under a uniform shift.

### [test_mse_reducer.py](tests/reducers/test_mse_reducer.py) (8)

- [`test_formula_mask_and_gradients`](tests/reducers/test_mse_reducer.py#L32) — Check the masked formula and derivatives.
- [`test_softmax_option_matches_pre_normalized_input`](tests/reducers/test_mse_reducer.py#L52) — Match internal softmax to pre-normalized inputs.
- [`test_extreme_logits_and_low_precision_output`](tests/reducers/test_mse_reducer.py#L66) — Handle extreme scores and reduced precision.
- [`test_empty_mask_resize_validation_and_conversion`](tests/reducers/test_mse_reducer.py#L77) — Validate empty masks, resizing and conversion.
- [`test_independent_mse_heads_have_distinct_passthrough_identities`](tests/reducers/test_mse_reducer.py#L99) — Keep separate replay identities for independent loss heads.
- [`test_tiled_forward_and_replay_match_full_frame`](tests/reducers/test_mse_reducer.py#L110) — Compare tiled mean squared error and replay against full execution.
- [`test_fully_masked_stream_returns_zero`](tests/reducers/test_mse_reducer.py#L141) — Return zero for a fully masked stream.
- [`test_scnn_shifted_tiles_forward_and_backward`](tests/reducers/test_mse_reducer.py#L168) — Match gradients and values on shifted tiles.

### [test_ngwp_size_focal_reducers.py](tests/reducers/test_ngwp_size_focal_reducers.py) (2)

- [`test_offline_formulas_masks_empty_masks_and_resize`](tests/reducers/test_ngwp_size_focal_reducers.py#L24) — Verify pooling formulas with resized and empty masks.
- [`test_validation_conversion_tiled_forward_and_backward_equivalence`](tests/reducers/test_ngwp_size_focal_reducers.py#L44) — Validate settings and compare tiled values and gradients after installation.

### [test_normalized_sigmoid_attention_reducer.py](tests/reducers/test_normalized_sigmoid_attention_reducer.py) (4)

- [`test_reference_formula_channel_contract_and_signed_values`](tests/reducers/test_normalized_sigmoid_attention_reducer.py#L27) — Check signed values and channel requirements against the formula.
- [`test_presigmoided_values_are_not_transformed_and_masks_are_safe`](tests/reducers/test_normalized_sigmoid_attention_reducer.py#L37) — Avoid applying sigmoid twice and handle masks safely.
- [`test_accumulator_dtype_and_offline_gradients`](tests/reducers/test_normalized_sigmoid_attention_reducer.py#L46) — Check accumulation precision and direct gradients.
- [`test_streaming_forward_backward_and_conversions_across_tiles`](tests/reducers/test_normalized_sigmoid_attention_reducer.py#L62) — Preserve results through installation, tile replay and restoration.

### [test_reducer_spatial_inputs.py](tests/reducers/test_reducer_spatial_inputs.py) (2)

- [`test_custom_reducer_receives_same_rank_in_eager_and_tiled_execution`](tests/reducers/test_reducer_spatial_inputs.py#L39) — Preserve input rank for custom reducers.
- [`test_nhw_attention_and_shared_hw_mask_match_tiled_execution`](tests/reducers/test_reducer_spatial_inputs.py#L53) — Match tiled attention with a shared two-dimensional mask.

### [test_reducer_spatial_memory.py](tests/reducers/test_reducer_spatial_memory.py) (4)

- [`test_rectangle_ownership_matches_dense_first_claim_with_tissue_mask`](tests/reducers/test_reducer_spatial_memory.py#L15) — Match rectangle ownership to the first claim per tissue pixel.
- [`test_prepared_masks_are_shared_by_equivalent_heads`](tests/reducers/test_reducer_spatial_memory.py#L42) — Share prepared masks across compatible heads.
- [`test_tile_reduction_saves_boolean_mask_for_float64_backward`](tests/reducers/test_reducer_spatial_memory.py#L60) — Store boolean masks for double-precision replay.
- [`test_attention_replay_combines_input_and_parameter_gradients`](tests/reducers/test_reducer_spatial_memory.py#L77) — Combine input and parameter gradients during attention replay.

### [test_sigmoid_attention_reducer.py](tests/reducers/test_sigmoid_attention_reducer.py) (9)

- [`test_formula_shape_mask_and_gradients`](tests/reducers/test_sigmoid_attention_reducer.py#L61) — Check the masked formula, shapes and gradients.
- [`test_offline_matches_explicit_shifted_softmax_reference`](tests/reducers/test_sigmoid_attention_reducer.py#L86) — Match an explicit numerically shifted softmax calculation.
- [`test_streaming_state_matches_full_frame_reference_after_every_tile`](tests/reducers/test_sigmoid_attention_reducer.py#L107) — Compare accumulated state after each tile.
- [`test_fixed_input_parity_across_single_nonoverlapping_and_overlapping_tiles`](tests/reducers/test_sigmoid_attention_reducer.py#L206) — Compare single, disjoint and overlapping tiles.
- [`test_streaming_forward_and_backward_replay_parity`](tests/reducers/test_sigmoid_attention_reducer.py#L368) — Match full forward and gradient results.
- [`test_backward_replay_input_gradient_matches_direct_offline_autograd`](tests/reducers/test_sigmoid_attention_reducer.py#L420) — Compare input gradients with direct autograd.
- [`test_conversion_and_invalid_configuration`](tests/reducers/test_sigmoid_attention_reducer.py#L507) — Validate configuration and installation.
- [`test_temperature_conversion_preserves_exact_raw_and_effective_values`](tests/reducers/test_sigmoid_attention_reducer.py#L528) — Preserve raw and effective temperature exactly.
- [`test_conversion_keeps_module_input_and_accumulator_dtypes_independent`](tests/reducers/test_sigmoid_attention_reducer.py#L590) — Keep model, input and accumulator precision independent.

### [test_softmax_attention_reducer.py](tests/reducers/test_softmax_attention_reducer.py) (12)

- [`test_stopgrad_keeps_value_gradient_and_controls_attention_gradient`](tests/reducers/test_softmax_attention_reducer.py#L29) — Stop attention gradients while keeping value gradients.
- [`test_stopgrad_replay_matches_full_frame`](tests/reducers/test_softmax_attention_reducer.py#L50) — Match full execution with stopped attention gradients.
- [`test_same_tensor_as_values_and_attention_only_keeps_value_path`](tests/reducers/test_softmax_attention_reducer.py#L75) — Keep only the value path for shared inputs with stopped attention.
- [`test_streaming_reducers_keep_distinct_payloads_for_shared_producers`](tests/reducers/test_softmax_attention_reducer.py#L82) — Keep internal tensors distinct when producers are shared.
- [`test_independent_reducers_share_producers_without_losing_tile_gradients`](tests/reducers/test_softmax_attention_reducer.py#L114) — Keep gradients when independent reducers share producers.
- [`test_streamed_stopgrad_preserves_attention_branch_statistics`](tests/reducers/test_softmax_attention_reducer.py#L139) — Keep attention statistics when stopping gradients.
- [`test_matches_reference_for_all_attention_shapes_and_signed_values`](tests/reducers/test_softmax_attention_reducer.py#L166) — Match signed values across supported attention shapes.
- [`test_uniform_logits_are_mean_and_values_are_not_transformed`](tests/reducers/test_softmax_attention_reducer.py#L176) — Reduce uniform scores to a mean without changing values.
- [`test_mask_resize_and_fully_masked_sample`](tests/reducers/test_softmax_attention_reducer.py#L182) — Handle resized masks and fully masked samples.
- [`test_low_precision_output_dtype_and_gradients`](tests/reducers/test_softmax_attention_reducer.py#L192) — Check reduced-precision output type and gradients.
- [`test_conversion`](tests/reducers/test_softmax_attention_reducer.py#L202) — Check streaming conversion.
- [`test_streamed_backward_owns_each_reducer_position_once`](tests/reducers/test_softmax_attention_reducer.py#L211) — Count each reducer position once during replay.

### [test_spatial_mask_resize.py](tests/reducers/test_spatial_mask_resize.py) (7)

- [`test_mask_resize_settings_survive_streaming_conversion_round_trip`](tests/reducers/test_spatial_mask_resize.py#L10) — Keep mask settings through installation and restoration.
- [`test_prepare_spatial_mask_rejects_mismatch_without_resize`](tests/reducers/test_spatial_mask_resize.py#L22) — Reject mismatched masks when resizing is disabled.
- [`test_prepare_spatial_mask_resizes_to_bool_n1hw_on_input_device`](tests/reducers/test_spatial_mask_resize.py#L30) — Produce a boolean batch mask on the input device.
- [`test_prepare_spatial_mask_rejects_non_nearest_resize_mode`](tests/reducers/test_spatial_mask_resize.py#L47) — Reject resize modes other than nearest.
- [`test_single_input_reducers_resize_masks_when_enabled`](tests/reducers/test_spatial_mask_resize.py#L56) — Resize masks for single-input reducers.
- [`test_attention_gem_resizes_mask_when_enabled`](tests/reducers/test_spatial_mask_resize.py#L65) — Resize masks for attention pooling.
- [`test_fused_attention_gem_resizes_mask_against_y1_domain`](tests/reducers/test_spatial_mask_resize.py#L78) — Resize fused pooling masks to the first value grid.

## examples

### [test_gradient_comparison_examples.py](tests/test_gradient_comparison_examples.py) (5)

- [`test_runner_tensor_and_masked_multioutput`](tests/test_gradient_comparison_examples.py#L43) — Run tensor and masked multi-output comparisons.
- [`test_report_missing_and_verbose`](tests/test_gradient_comparison_examples.py#L60) — Report missing gradients and verbose details.
- [`test_real_streaming_tensor_gradients`](tests/test_gradient_comparison_examples.py#L69) — Check gradients for a real streamed tensor.
- [`test_real_masked_multioutput_gradients`](tests/test_gradient_comparison_examples.py#L109) — Check real masked gradients for several outputs.
- [`test_nat_mapping_strict_gradients_and_optimizer_deltas`](tests/test_gradient_comparison_examples.py#L167) — Match attention parameters, gradients and optimizer changes.

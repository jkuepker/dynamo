file(REMOVE_RECURSE
  "CMakeFiles/dynamo_metallib_qwen4"
  "air/qwen4/qw4_attn_prefill_nax.air"
  "air/qwen4/qw4_bf16_dense_prefill_nax.air"
  "air/qwen4/qw4_bf16_gemv.air"
  "air/qwen4/qw4_df_ops.air"
  "air/qwen4/qw4_dq_moe.air"
  "air/qwen4/qw4_dq_moe_prefill_nax.air"
  "air/qwen4/qw4_dq_moe_prefill_nax_i2.air"
  "air/qwen4/qw4_fp8b128_moe.air"
  "air/qwen4/qw4_fp8b128_moe_prefill_nax.air"
  "air/qwen4/qw4_gdn.air"
  "air/qwen4/qw4_gdn_prefill_nax.air"
  "air/qwen4/qw4_gdn_tree_fuse.air"
  "air/qwen4/qw4_hc_prefill_nax.air"
  "air/qwen4/qw4_head_screen.air"
  "air/qwen4/qw4_nax_draft16.air"
  "air/qwen4/qw4_nd16_nax.air"
  "air/qwen4/qw4_nd16_ops.air"
  "air/qwen4/qw4_norm_hc.air"
  "air/qwen4/qw4_ple.air"
  "air/qwen4/qw4_qsa_attn.air"
  "air/qwen4/qw4_qsa_prefill_nax.air"
  "air/qwen4/qw4_sampler.air"
  "air/qwen4/qw4_solospec_lora.air"
  "metallib/qwen4.metallib"
)

# Per-language clean rules from dependency scanning.
foreach(lang )
  include(CMakeFiles/dynamo_metallib_qwen4.dir/cmake_clean_${lang}.cmake OPTIONAL)
endforeach()

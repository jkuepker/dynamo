file(REMOVE_RECURSE
  "CMakeFiles/dynamo_air_common"
  "air/common/dyn_dq_gemm_nax.air"
  "air/common/dyn_dq_gemm_nax_a8.air"
  "air/common/dyn_dq_gemm_nax_i2.air"
  "air/common/dyn_dq_gemv.air"
  "air/common/dyn_dq_rot.air"
  "air/common/dyn_dq_row_gather.air"
  "air/common/dyn_fitq_gather.air"
  "air/common/dyn_fitq_gemm_nax.air"
  "air/common/dyn_fitq_gemm_nax_p6v.air"
  "air/common/dyn_fitq_gemv.air"
  "air/common/dyn_fitq_gemv_p6v.air"
  "air/common/dyn_fitq_moe.air"
  "air/common/dyn_fitq_moe_p6v.air"
  "air/common/dyn_fitq_moe_prefill_nax.air"
  "air/common/dyn_fitq_moe_prefill_nax_p6v.air"
  "air/common/dyn_fitq_rot.air"
  "air/common/dyn_fitq_rot_prefill.air"
  "air/common/dyn_nax_probe.air"
  "air/common/dyn_nax_probe_i2.air"
)

# Per-language clean rules from dependency scanning.
foreach(lang )
  include(CMakeFiles/dynamo_air_common.dir/cmake_clean_${lang}.cmake OPTIONAL)
endforeach()

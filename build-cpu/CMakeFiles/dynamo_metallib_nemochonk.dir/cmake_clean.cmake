file(REMOVE_RECURSE
  "CMakeFiles/dynamo_metallib_nemochonk"
  "air/nemochonk/nc_bf16_gemv.air"
  "air/nemochonk/nc_bf16_prefill_nax.air"
  "air/nemochonk/nc_draft_head.air"
  "air/nemochonk/nc_dsa_moe.air"
  "air/nemochonk/nc_dsa_prefill_nax.air"
  "air/nemochonk/nc_fp8_gemv.air"
  "air/nemochonk/nc_fp8_prefill_nax.air"
  "air/nemochonk/nc_gdp_wy_prefill_nax.air"
  "air/nemochonk/nc_mxfp4_moe_prefill_nax.air"
  "air/nemochonk/nc_wide_gdp.air"
  "metallib/nemochonk.metallib"
)

# Per-language clean rules from dependency scanning.
foreach(lang )
  include(CMakeFiles/dynamo_metallib_nemochonk.dir/cmake_clean_${lang}.cmake OPTIONAL)
endforeach()

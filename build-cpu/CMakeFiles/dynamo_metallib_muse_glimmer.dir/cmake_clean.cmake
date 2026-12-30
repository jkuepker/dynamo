file(REMOVE_RECURSE
  "CMakeFiles/dynamo_metallib_muse_glimmer"
  "air/muse_glimmer/mg_attn_decode.air"
  "air/muse_glimmer/mg_attn_prefill_nax.air"
  "air/muse_glimmer/mg_dflash_ops.air"
  "air/muse_glimmer/mg_nvfp4_gemv.air"
  "air/muse_glimmer/mg_nvfp4_nax.air"
  "air/muse_glimmer/mg_ops_strict.air"
  "metallib/muse_glimmer.metallib"
)

# Per-language clean rules from dependency scanning.
foreach(lang )
  include(CMakeFiles/dynamo_metallib_muse_glimmer.dir/cmake_clean_${lang}.cmake OPTIONAL)
endforeach()

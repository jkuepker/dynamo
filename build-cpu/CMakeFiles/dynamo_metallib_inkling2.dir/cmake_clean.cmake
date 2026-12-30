file(REMOVE_RECURSE
  "CMakeFiles/dynamo_metallib_inkling2"
  "air/inkling2/attn_decode.air"
  "air/inkling2/attn_prefill_nax.air"
  "air/inkling2/attnres_blend.air"
  "air/inkling2/dense_proj.air"
  "air/inkling2/dflash_ops.air"
  "air/inkling2/dspark_ops.air"
  "air/inkling2/exl3_moe.air"
  "air/inkling2/lm_head_screen.air"
  "air/inkling2/mxfp8_moe.air"
  "air/inkling2/nax_gemm.air"
  "air/inkling2/nvfp4_moe.air"
  "air/inkling2/router_norm.air"
  "air/inkling2/sampler.air"
  "air/inkling2/short_conv.air"
  "metallib/inkling2.metallib"
)

# Per-language clean rules from dependency scanning.
foreach(lang )
  include(CMakeFiles/dynamo_metallib_inkling2.dir/cmake_clean_${lang}.cmake OPTIONAL)
endforeach()

// src/format/dynamoq_meta.cpp — Per-tensor `DynamoQMeta` (`reserved[40]` @ 216) validation (P6 spec §3.1).
//
// Strictly ignores `reserved[40]` unless `quant_kind` is one of the 4 DynamoQ kinds (13..16),
// preserving bit-identical backward compatibility for all `.dynamo` v1 and pre-P6 v2 bundles.

#include "dynamo/format.hpp"

#include <cstdint>
#include <cstring>
#include <string>

namespace dynamo {

namespace {

constexpr bool mul_u64_checked(uint64_t a, uint64_t b, uint64_t* out) noexcept {
    if (a != 0 && b > UINT64_MAX / a) {
        return false;
    }
    *out = a * b;
    return true;
}

bool all_zero_u8(const uint8_t* p, size_t n) noexcept {
    uint8_t acc = 0;
    for (size_t i = 0; i < n; ++i) {
        acc |= p[i];
    }
    return acc == 0;
}

Status dq_err(const DynamoTensorDesc& d, const char* reason) {
    const size_t nlen = ::strnlen(d.name, kDynamoNameMax);
    std::string msg = "validate_dynamoq_meta";
    if (nlen > 0 && nlen < kDynamoNameMax) {
        msg += " (";
        msg.append(d.name, nlen);
        msg += ")";
    }
    msg += ": ";
    msg += reason;
    return Status::Err(ErrorCode::FormatError, std::move(msg));
}

} // namespace

Status validate_dynamoq_meta(const DynamoTensorDesc& d, uint32_t num_tensors) {
    const uint16_t qk_raw = d.quant_kind;
    if (qk_raw < static_cast<uint16_t>(QuantKind::DynamoQ_WHT_Int8) ||
        qk_raw > static_cast<uint16_t>(QuantKind::DynamoQ_Row_Int4)) {
        return Status::Ok();
    }
    const auto qk = static_cast<QuantKind>(qk_raw);

    const DynamoQMeta m = dynamoq_meta(d);
    if (m.magic != kDynamoQMetaMagic) {
        return dq_err(d, "bad DynamoQMeta magic (expected 'DQM1')");
    }
    if (m.meta_version != 1) {
        return dq_err(d, "unsupported DynamoQMeta meta_version (expected 1)");
    }
    if (!all_zero_u8(m.reserved, sizeof(m.reserved))) {
        return dq_err(d, "DynamoQMeta::reserved[8] must be all zero");
    }
    if (m.pack_order != 0) {
        return dq_err(d, "DynamoQMeta::pack_order must be 0 (LSB-first)");
    }
    if ((m.flags & kDynamoQFlagSymmetric) == 0) {
        return dq_err(d, "DynamoQMeta::flags must set kDynamoQFlagSymmetric");
    }
    if (m.rot_out_log2 != 0) {
        return dq_err(d, "DynamoQMeta::rot_out_log2 must be 0 in v1");
    }
    if (m.scale_dtype != static_cast<uint8_t>(DType::F16) &&
        m.scale_dtype != static_cast<uint8_t>(DType::BF16)) {
        return dq_err(d, "DynamoQMeta::scale_dtype must be F16 or BF16");
    }

    switch (m.sign_mode) {
        case 0:
        case 2:
            if (m.sign_tensor_index != 0xFFFFFFFFu) {
                return dq_err(d, "sign_tensor_index must be 0xFFFFFFFF when sign_mode is 0 or 2");
            }
            break;
        case 1:
            if (m.sign_tensor_index == 0xFFFFFFFFu || m.sign_tensor_index >= num_tensors) {
                return dq_err(d, "sign_tensor_index out of range for sign_mode == 1");
            }
            break;
        default:
            return dq_err(d, "invalid DynamoQMeta::sign_mode (expected 0, 1, or 2)");
    }

    if (d.ndim != 2) {
        return dq_err(d, "DynamoQ tensor ndim must be 2");
    }
    const uint64_t N = d.shape[0];
    const uint64_t K = d.shape[1];
    if (N == 0 || K == 0) {
        return dq_err(d, "DynamoQ tensor shape[0] and shape[1] must be > 0");
    }

    switch (qk) {
        case QuantKind::DynamoQ_WHT_Int8: {
            if (m.bits != 8) {
                return dq_err(d, "DynamoQ_WHT_Int8 requires bits == 8");
            }
            if (d.dtype != static_cast<uint16_t>(DType::I8)) {
                return dq_err(d, "DynamoQ_WHT_Int8 requires dtype == DType::I8");
            }
            if (m.rot_in_log2 != 7 && m.rot_in_log2 != 8) {
                return dq_err(d, "DynamoQ_WHT_Int8 requires rot_in_log2 in {7, 8}");
            }
            if (d.group_size != 64 && d.group_size != 128) {
                return dq_err(d, "DynamoQ_WHT_Int8 requires group_size in {64, 128}");
            }
            const uint64_t G = d.group_size;
            if ((K % G) != 0) {
                return dq_err(d, "DynamoQ_WHT_Int8 requires K % group_size == 0");
            }
            uint64_t expected_bytes = 0;
            uint64_t num_groups     = 0;
            uint64_t expected_aux   = 0;
            if (!mul_u64_checked(N, K, &expected_bytes) ||
                !mul_u64_checked(N, K / G, &num_groups) ||
                !mul_u64_checked(num_groups, 2, &expected_aux)) {
                return dq_err(d, "DynamoQ_WHT_Int8 byte size overflow");
            }
            if (d.byte_length != expected_bytes) {
                return dq_err(d, "DynamoQ_WHT_Int8 byte_length != N * K");
            }
            if (d.aux_bytes != expected_aux) {
                return dq_err(d, "DynamoQ_WHT_Int8 aux_bytes != N * (K / G) * 2");
            }
            return Status::Ok();
        }

        case QuantKind::DynamoQ_WHT_Int4: {
            if (m.bits != 4) {
                return dq_err(d, "DynamoQ_WHT_Int4 requires bits == 4");
            }
            if (d.dtype != static_cast<uint16_t>(DType::I4_PACKED)) {
                return dq_err(d, "DynamoQ_WHT_Int4 requires dtype == DType::I4_PACKED");
            }
            if (m.rot_in_log2 != 7 && m.rot_in_log2 != 8) {
                return dq_err(d, "DynamoQ_WHT_Int4 requires rot_in_log2 in {7, 8}");
            }
            if (d.group_size != 64 && d.group_size != 128) {
                return dq_err(d, "DynamoQ_WHT_Int4 requires group_size in {64, 128}");
            }
            const uint64_t G = d.group_size;
            if ((K % G) != 0 || (K % 2) != 0) {
                return dq_err(d, "DynamoQ_WHT_Int4 requires K % group_size == 0 and K % 2 == 0");
            }
            uint64_t expected_bytes = 0;
            uint64_t num_groups     = 0;
            uint64_t expected_aux   = 0;
            if (!mul_u64_checked(N, K / 2, &expected_bytes) ||
                !mul_u64_checked(N, K / G, &num_groups) ||
                !mul_u64_checked(num_groups, 2, &expected_aux)) {
                return dq_err(d, "DynamoQ_WHT_Int4 byte size overflow");
            }
            if (d.byte_length != expected_bytes) {
                return dq_err(d, "DynamoQ_WHT_Int4 byte_length != N * (K / 2)");
            }
            if (d.aux_bytes != expected_aux) {
                return dq_err(d, "DynamoQ_WHT_Int4 aux_bytes != N * (K / G) * 2");
            }
            return Status::Ok();
        }

        case QuantKind::DynamoQ_WHT_Int2: {
            if (m.bits != 2) {
                return dq_err(d, "DynamoQ_WHT_Int2 requires bits == 2");
            }
            if (d.dtype != static_cast<uint16_t>(DType::I2_PACKED)) {
                return dq_err(d, "DynamoQ_WHT_Int2 requires dtype == DType::I2_PACKED");
            }
            if (m.rot_in_log2 != 7 && m.rot_in_log2 != 8) {
                return dq_err(d, "DynamoQ_WHT_Int2 requires rot_in_log2 in {7, 8}");
            }
            if (d.group_size != 64 && d.group_size != 128) {
                return dq_err(d, "DynamoQ_WHT_Int2 requires group_size in {64, 128}");
            }
            const uint64_t G = d.group_size;
            if ((K % G) != 0 || (K % 4) != 0) {
                return dq_err(d, "DynamoQ_WHT_Int2 requires K % group_size == 0 and K % 4 == 0");
            }
            uint64_t expected_bytes = 0;
            uint64_t num_groups     = 0;
            uint64_t expected_aux   = 0;
            if (!mul_u64_checked(N, K / 4, &expected_bytes) ||
                !mul_u64_checked(N, K / G, &num_groups) ||
                !mul_u64_checked(num_groups, 2, &expected_aux)) {
                return dq_err(d, "DynamoQ_WHT_Int2 byte size overflow");
            }
            if (d.byte_length != expected_bytes) {
                return dq_err(d, "DynamoQ_WHT_Int2 byte_length != N * (K / 4)");
            }
            if (d.aux_bytes != expected_aux) {
                return dq_err(d, "DynamoQ_WHT_Int2 aux_bytes != N * (K / G) * 2");
            }
            return Status::Ok();
        }

        case QuantKind::DynamoQ_Row_Int4: {
            if (m.bits != 4) {
                return dq_err(d, "DynamoQ_Row_Int4 requires bits == 4");
            }
            if (d.dtype != static_cast<uint16_t>(DType::I4_PACKED)) {
                return dq_err(d, "DynamoQ_Row_Int4 requires dtype == DType::I4_PACKED");
            }
            if (m.rot_in_log2 != 0) {
                return dq_err(d, "DynamoQ_Row_Int4 requires rot_in_log2 == 0");
            }
            if (m.sign_mode != 0) {
                return dq_err(d, "DynamoQ_Row_Int4 requires sign_mode == 0");
            }
            if (m.scale_dtype != static_cast<uint8_t>(DType::F16)) {
                return dq_err(d, "DynamoQ_Row_Int4 requires scale_dtype == DType::F16");
            }
            if ((K % 2) != 0) {
                return dq_err(d, "DynamoQ_Row_Int4 requires K % 2 == 0");
            }
            uint64_t expected_bytes = 0;
            uint64_t expected_aux   = 0;
            if (!mul_u64_checked(N, K / 2, &expected_bytes) ||
                !mul_u64_checked(N, 2, &expected_aux)) {
                return dq_err(d, "DynamoQ_Row_Int4 byte size overflow");
            }
            if (d.byte_length != expected_bytes) {
                return dq_err(d, "DynamoQ_Row_Int4 byte_length != N * (K / 2)");
            }
            if (d.aux_bytes != expected_aux) {
                return dq_err(d, "DynamoQ_Row_Int4 aux_bytes != N * 2");
            }
            return Status::Ok();
        }

        default:
            return Status::Ok();
    }
}

} // namespace dynamo

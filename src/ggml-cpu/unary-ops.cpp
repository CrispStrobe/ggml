#include "unary-ops.h"
#include "vec.h"

static inline float op_abs(float x) {
    return fabsf(x);
}

static inline float op_sgn(float x) {
    return (x > 0.f) ? 1.f : ((x < 0.f) ? -1.f : 0.f);
}

static inline float op_neg(float x) {
    return -x;
}

static inline float op_step(float x) {
    return (x > 0.f) ? 1.f : 0.f;
}

static inline float op_tanh(float x) {
    return tanhf(x);
}

static inline float op_elu(float x) {
    return (x > 0.f) ? x : expm1f(x);
}

static inline float op_relu(float x) {
    return (x > 0.f) ? x : 0.f;
}

static inline float op_sigmoid(float x) {
    return 1.f / (1.f + expf(-x));
}

static inline float op_hardsigmoid(float x) {
    return fminf(1.0f, fmaxf(0.0f, (x + 3.0f) / 6.0f));
}

static inline float op_exp(float x) {
    return expf(x);
}

static inline float op_hardswish(float x) {
    return x * fminf(1.0f, fmaxf(0.0f, (x + 3.0f) / 6.0f));
}

static inline float op_sqr(float x) {
    return x * x;
}

static inline float op_sqrt(float x) {
    return sqrtf(x);
}

static inline float op_xielu(float x, float alpha_n, float alpha_p, float beta, float eps) {
    if (x > 0.0f) {
        return alpha_p * x * x + beta * x;
    } else {
        const float min_x_eps = fminf(x, eps);
        return (expm1f(min_x_eps) - x) * alpha_n + beta * x;
    }
}

static inline float op_sin(float x) {
    return sinf(x);
}

static inline float op_cos(float x) {
    return cosf(x);
}

static inline float op_log(float x) {
    return logf(x);
}

static inline float op_expm1(float x) {
    return expf(x) - 1.0f;
}

static inline float op_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

static inline float op_floor(float x) {
    return floorf(x);
}

static inline float op_ceil(float x) {
    return ceilf(x);
}

static inline float op_round(float x) {
    return roundf(x);
}

static inline float op_trunc(float x) {
    return truncf(x);
}

template <float (*op)(float), typename src0_t, typename dst_t>
static inline void vec_unary_op(int64_t n, dst_t * y, const src0_t * x) {
    constexpr auto src0_to_f32 = type_conversion_table<src0_t>::to_f32;
    constexpr auto f32_to_dst  = type_conversion_table<dst_t >::from_f32;

    for (int i = 0; i < n; i++) {
        y[i] = f32_to_dst(op(src0_to_f32(x[i])));
    }
}

// CrispASR patch (vectorized sin/cos) — MUST RE-APPLY after ggml bump.
//
// Vocoders with Snake activations call this per sample and channel. Evaluated in double, so that the result
// rounds as the exact value does, and without branches or calls, so that compilers vectorize it: with k the
// nearest multiple of pi, sin(x) = (-1)^k sin(x - k pi) and a Taylor series on [-pi/2, pi/2], good to 1e-11.
// cos(x) is the same around the odd multiples of pi/2.
static constexpr int   VEC_SINCOS_BLOCK = 16;
static constexpr float VEC_SINCOS_MAX   = 1e5f; // beyond, reduction loses digits: left to the C library

template <bool is_cos>
static inline void vec_sincos_block(float * GGML_RESTRICT y, const float * GGML_RESTRICT x) {
    constexpr double inv_pi = 0.31830988618379067154;
    constexpr double pi_hi  = 3.1415926535846666; // 36 bits: m * pi_hi is exact
    constexpr double pi_lo  = 5.126688303189038e-12;
    for (int i = 0; i < VEC_SINCOS_BLOCK; i++) {
        const double  v = x[i];
        const double  q = is_cos ? v * inv_pi - 0.5 : v * inv_pi;
        const int32_t k = (int32_t) (q + (q < 0.0 ? -0.5 : 0.5));
        const double  m = is_cos ? k + 0.5 : (double) k;
        const double  r = (v - m * pi_hi) - m * pi_lo;
        const double  t = r * r;
        double p = -7.6471637318198164759e-13;
        p = p * t + 1.6059043836821614599e-10;
        p = p * t - 2.5052108385441718775e-08;
        p = p * t + 2.7557319223985890653e-06;
        p = p * t - 1.9841269841269841270e-04;
        p = p * t + 8.3333333333333333333e-03;
        p = p * t - 1.6666666666666666667e-01;
        const double sign = (double) (is_cos ? 2 * (k & 1) - 1 : 1 - 2 * (k & 1));
        y[i] = (float) (sign * (r + r * t * p));
    }
}

#if defined(__wasm_simd128__) // CrispASR patch (WASM sin/cos)
// The same formula with the same bits for the lower two of four values: Emscripten does not vectorize the loop.
template <bool is_cos>
static inline v128_t vec_sincos_wasm(v128_t x) {
    const auto c = [](double v) { return wasm_f64x2_splat(v); };
    const auto horner = [&](v128_t p, v128_t t, double k) { return wasm_f64x2_add(wasm_f64x2_mul(p, t), c(k)); };
    const v128_t v = wasm_f64x2_promote_low_f32x4(x);
    v128_t       q = wasm_f64x2_mul(v, c(0.31830988618379067154));
    if (is_cos) {
        q = wasm_f64x2_sub(q, c(0.5));
    }
    const v128_t half = wasm_v128_bitselect(c(-0.5), c(0.5), wasm_f64x2_lt(q, c(0.0)));  // 0.5 for q = -0, too
    const v128_t k    = wasm_f64x2_trunc(wasm_f64x2_add(q, half));
    const v128_t m    = is_cos ? wasm_f64x2_add(k, c(0.5)) : k;
    const v128_t r    = wasm_f64x2_sub(wasm_f64x2_sub(v, wasm_f64x2_mul(m, c(3.1415926535846666))),
                                       wasm_f64x2_mul(m, c(5.126688303189038e-12)));
    const v128_t t    = wasm_f64x2_mul(r, r);
    v128_t p = c(-7.6471637318198164759e-13);
    p = horner(p, t, 1.6059043836821614599e-10);
    p = horner(p, t, -2.5052108385441718775e-08);
    p = horner(p, t, 2.7557319223985890653e-06);
    p = horner(p, t, -1.9841269841269841270e-04);
    p = horner(p, t, 8.3333333333333333333e-03);
    p = horner(p, t, -1.6666666666666666667e-01);
    // the lowest bit of k, taken from k + 1.5 * 2^52, becomes the sign
    const v128_t odd  = wasm_i64x2_shl(wasm_f64x2_add(k, c(6755399441055744.0)), 63);
    const v128_t flip = is_cos ? wasm_v128_xor(odd, c(-0.0)) : odd;
    const v128_t y    = wasm_f64x2_add(r, wasm_f64x2_mul(wasm_f64x2_mul(r, t), p));
    return wasm_f32x4_demote_f64x2_zero(wasm_v128_xor(y, flip));
}
#endif

template <bool is_cos>
static void vec_sincos_f32(int64_t n, float * y, const float * x) {
    constexpr int B = VEC_SINCOS_BLOCK;
    for (int64_t i = 0; i < n; i += B) {
#if defined(__wasm_simd128__) // CrispASR patch (WASM sin/cos)
        if (i + B <= n) {
            v128_t in_range = wasm_i32x4_splat(-1);
            for (int j = 0; j < B; j += 4) {
                const v128_t size = wasm_f32x4_abs(wasm_v128_load(x + i + j));
                in_range = wasm_v128_and(in_range, wasm_f32x4_le(size, wasm_f32x4_splat(VEC_SINCOS_MAX)));
            }
            if (wasm_i32x4_all_true(in_range)) {
                for (int j = 0; j < B; j += 4) {
                    const v128_t v    = wasm_v128_load(x + i + j);
                    const v128_t low  = vec_sincos_wasm<is_cos>(v);
                    const v128_t high = vec_sincos_wasm<is_cos>(wasm_i64x2_shuffle(v, v, 1, 1));
                    wasm_v128_store(y + i + j, wasm_i64x2_shuffle(low, high, 0, 2));
                }
                continue;
            }
        }
#endif
        float in[B] = {}, out[B];
        const int m = (int) (n - i < B ? n - i : B);
        for (int j = 0; j < m; j++) {
            in[j] = x[i + j];
        }
        int inside = 0;
        for (int j = 0; j < B; j++) {
            inside += in[j] >= -VEC_SINCOS_MAX && in[j] <= VEC_SINCOS_MAX; // false for NaN
        }
        if (inside == B) {
            vec_sincos_block<is_cos>(out, in);
        } else {
            for (int j = 0; j < B; j++) {
                out[j] = is_cos ? cosf(in[j]) : sinf(in[j]);
            }
        }
        for (int j = 0; j < m; j++) {
            y[i + j] = out[j];
        }
    }
}

template <>
inline void vec_unary_op<op_sin, float, float>(int64_t n, float * y, const float * x) {
    vec_sincos_f32<false>(n, y, x);
}

template <>
inline void vec_unary_op<op_cos, float, float>(int64_t n, float * y, const float * x) {
    vec_sincos_f32<true>(n, y, x);
}

template <>
inline void vec_unary_op<op_sigmoid, float, float>(int64_t n, float * y, const float * x) {
    ggml_vec_sigmoid_f32((int) n, y, x);
}

template <>
inline void vec_unary_op<op_exp, float, float>(int64_t n, float * y, const float * x) {
    int64_t i = 0;
#if defined(GGML_V8_EXPF_EXACT)
    for (; i + 7 < n; i += 8) {
        _mm256_storeu_ps(y + i, ggml_v8_expf_exact(_mm256_loadu_ps(x + i)));
    }
#endif
    for (; i < n; i++) {
        y[i] = expf(x[i]);
    }
}

template <float (*op)(float), typename src0_t, typename dst_t>
static void apply_unary_op(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_is_contiguous_rows(src0) && ggml_is_contiguous_rows(dst) && ggml_are_same_shape(src0, dst));

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT( nb0 == sizeof(dst_t));
    GGML_ASSERT(nb00 == sizeof(src0_t));

    const auto [ir0, ir1] = get_thread_range(params, src0);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir/(ne02*ne01);
        const int64_t i02 = (ir - i03*ne02*ne01)/ne01;
        const int64_t i01 = (ir - i03*ne02*ne01 - i02*ne01);

        dst_t        * dst_ptr  = (dst_t  *)       ((char *)       dst->data  + i03*nb3  + i02*nb2  + i01*nb1 );
        const src0_t * src0_ptr = (const src0_t *) ((const char *) src0->data + i03*nb03 + i02*nb02 + i01*nb01);

        vec_unary_op<op>(ne0, dst_ptr, src0_ptr);
    }
}

// TODO: Use the 'traits' lookup table (for type conversion fns), instead of a mass of 'if' conditions with long templates
template <float (*op)(float)>
static void unary_op(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    /*  */ if (src0->type == GGML_TYPE_F32  && dst->type == GGML_TYPE_F32) { // all f32
        apply_unary_op<op, float, float>(params, dst);
    } else if (src0->type == GGML_TYPE_F16  && dst->type == GGML_TYPE_F16) { // all f16
        apply_unary_op<op, ggml_fp16_t, ggml_fp16_t>(params, dst);
    } else if (src0->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_BF16) { // all bf16
        apply_unary_op<op, ggml_bf16_t, ggml_bf16_t>(params, dst);
    } else if (src0->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_F32) {
        apply_unary_op<op, ggml_bf16_t, float>(params, dst);
    } else if (src0->type == GGML_TYPE_F16  && dst->type == GGML_TYPE_F32) {
        apply_unary_op<op, ggml_fp16_t, float>(params, dst);
    } else {
        fprintf(stderr, "%s: unsupported types: dst: %s, src0: %s\n", __func__,
            ggml_type_name(dst->type), ggml_type_name(src0->type));
        GGML_ABORT("fatal error");
    }
}

template <float (*op)(float, ggml_tensor *)>
static void unary_op_params(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    /*  */ if (src0->type == GGML_TYPE_F32  && dst->type == GGML_TYPE_F32) { // all f32
        apply_unary_op<op, float, float>(params, dst);
    } else if (src0->type == GGML_TYPE_F16  && dst->type == GGML_TYPE_F16) { // all f16
        apply_unary_op<op, ggml_fp16_t, ggml_fp16_t>(params, dst);
    } else if (src0->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_BF16) { // all bf16
        apply_unary_op<op, ggml_bf16_t, ggml_bf16_t>(params, dst);
    } else if (src0->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_F32) {
        apply_unary_op<op, ggml_bf16_t, float>(params, dst);
    } else if (src0->type == GGML_TYPE_F16  && dst->type == GGML_TYPE_F32) {
        apply_unary_op<op, ggml_fp16_t, float>(params, dst);
    } else {
        fprintf(stderr, "%s: unsupported types: dst: %s, src0: %s\n", __func__,
            ggml_type_name(dst->type), ggml_type_name(src0->type));
        GGML_ABORT("fatal error");
    }
}

// Extend vec_unary_op to support functors
template <typename Op, typename src0_t, typename dst_t>
static inline void vec_unary_op_functor(int64_t n, dst_t * y, const src0_t * x, Op op) {
    constexpr auto src0_to_f32 = type_conversion_table<src0_t>::to_f32;
    constexpr auto f32_to_dst  = type_conversion_table<dst_t >::from_f32;

    for (int i = 0; i < n; i++) {
        y[i] = f32_to_dst(op(src0_to_f32(x[i])));
    }
}

// Extend apply_unary_op to support functors
template <typename Op, typename src0_t, typename dst_t>
static void apply_unary_op_functor(const ggml_compute_params * params, ggml_tensor * dst, Op op) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_is_contiguous_1(src0) && ggml_is_contiguous_1(dst) && ggml_are_same_shape(src0, dst));

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT( nb0 == sizeof(dst_t));
    GGML_ASSERT(nb00 == sizeof(src0_t));

    const auto [ir0, ir1] = get_thread_range(params, src0);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir/(ne02*ne01);
        const int64_t i02 = (ir - i03*ne02*ne01)/ne01;
        const int64_t i01 = (ir - i03*ne02*ne01 - i02*ne01);

        dst_t        * dst_ptr  = (dst_t  *)       ((char *)       dst->data  + i03*nb3  + i02*nb2  + i01*nb1 );
        const src0_t * src0_ptr = (const src0_t *) ((const char *) src0->data + i03*nb03 + i02*nb02 + i01*nb01);

        vec_unary_op_functor(ne0, dst_ptr, src0_ptr, op);
    }
}

// Generic dispatcher for functors
template <typename Op>
static void unary_op_functor(const ggml_compute_params * params, ggml_tensor * dst, Op op) {
    const ggml_tensor * src0 = dst->src[0];

    /*  */ if (src0->type == GGML_TYPE_F32  && dst->type == GGML_TYPE_F32) { // all f32
        apply_unary_op_functor<Op, float, float>(params, dst, op);
    } else if (src0->type == GGML_TYPE_F16  && dst->type == GGML_TYPE_F16) { // all f16
        apply_unary_op_functor<Op, ggml_fp16_t, ggml_fp16_t>(params, dst, op);
    } else if (src0->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_BF16) { // all bf16
        apply_unary_op_functor<Op, ggml_bf16_t, ggml_bf16_t>(params, dst, op);
    } else if (src0->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_F32) {
        apply_unary_op_functor<Op, ggml_bf16_t, float>(params, dst, op);
    } else if (src0->type == GGML_TYPE_F16  && dst->type == GGML_TYPE_F32) {
        apply_unary_op_functor<Op, ggml_fp16_t, float>(params, dst, op);
    } else {
        fprintf(stderr, "%s: unsupported types: dst: %s, src0: %s\n", __func__,
            ggml_type_name(dst->type), ggml_type_name(src0->type));
        GGML_ABORT("fatal error");
    }
}

void ggml_compute_forward_abs(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op<op_abs>(params, dst);
}

void ggml_compute_forward_sgn(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op<op_sgn>(params, dst);
}

void ggml_compute_forward_neg(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op<op_neg>(params, dst);
}

void ggml_compute_forward_step(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op<op_step>(params, dst);
}

void ggml_compute_forward_tanh(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op<op_tanh>(params, dst);
}

void ggml_compute_forward_elu(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op<op_elu>(params, dst);
}

void ggml_compute_forward_relu(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op<op_relu>(params, dst);
}

void ggml_compute_forward_sigmoid(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op<op_sigmoid>(params, dst);
}

void ggml_compute_forward_hardsigmoid(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op<op_hardsigmoid>(params, dst);
}

void ggml_compute_forward_exp(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op<op_exp>(params, dst);
}

void ggml_compute_forward_hardswish(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op<op_hardswish>(params, dst);
}

void ggml_compute_forward_sqr(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op<op_sqr>(params, dst);
}

void ggml_compute_forward_sqrt(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op<op_sqrt>(params, dst);
}

void ggml_compute_forward_sin(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op<op_sin>(params, dst);
}

void ggml_compute_forward_cos(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op<op_cos>(params, dst);
}

void ggml_compute_forward_log(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op<op_log>(params, dst);
}

void ggml_compute_forward_expm1(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op<op_expm1>(params, dst);
}

void ggml_compute_forward_softplus(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op<op_softplus>(params, dst);
}

void ggml_compute_forward_floor(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op<op_floor>(params, dst);
}

void ggml_compute_forward_ceil(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op<op_ceil>(params, dst);
}

void ggml_compute_forward_round(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op<op_round>(params, dst);
}

void ggml_compute_forward_trunc(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op<op_trunc>(params, dst);
}

void ggml_compute_forward_xielu(const ggml_compute_params * params, ggml_tensor * dst) {
    const float alpha_n = ggml_get_op_params_f32(dst, 1);
    const float alpha_p = ggml_get_op_params_f32(dst, 2);
    const float beta = ggml_get_op_params_f32(dst, 3);
    const float eps = ggml_get_op_params_f32(dst, 4);

    const auto xielu_op_params = [alpha_n, alpha_p, beta, eps](float f) {
        return op_xielu(f, alpha_n, alpha_p, beta, eps);
    };

    unary_op_functor(params, dst, xielu_op_params);
}


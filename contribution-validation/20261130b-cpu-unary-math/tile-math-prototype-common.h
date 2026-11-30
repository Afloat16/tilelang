#pragma once

#include "half.hpp"
#include <cmath>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

using half_float::half;

// Vector types for CPU codegen.
// The C codegen emits vector pointer casts like *(float4*)(ptr + offset)
// and broadcast expressions like ((float4)(v, v, v, v)) where the comma
// expression evaluates to a single value, requiring a one-arg constructor.
template <typename T, int N> struct vec_type {
  T data[N];
  vec_type() = default;
  explicit vec_type(T v) {
    for (int i = 0; i < N; i++)
      data[i] = v;
  }
  vec_type operator+(const vec_type &o) const {
    vec_type r;
    for (int i = 0; i < N; i++)
      r.data[i] = data[i] + o.data[i];
    return r;
  }
  vec_type operator-(const vec_type &o) const {
    vec_type r;
    for (int i = 0; i < N; i++)
      r.data[i] = data[i] - o.data[i];
    return r;
  }
  vec_type operator*(const vec_type &o) const {
    vec_type r;
    for (int i = 0; i < N; i++)
      r.data[i] = data[i] * o.data[i];
    return r;
  }
  vec_type operator/(const vec_type &o) const {
    vec_type r;
    for (int i = 0; i < N; i++)
      r.data[i] = data[i] / o.data[i];
    return r;
  }
  // Compound assignment — avoids temporary vec_type objects
  vec_type &operator+=(const vec_type &o) {
    for (int i = 0; i < N; i++)
      data[i] += o.data[i];
    return *this;
  }
  vec_type &operator-=(const vec_type &o) {
    for (int i = 0; i < N; i++)
      data[i] -= o.data[i];
    return *this;
  }
  vec_type &operator*=(const vec_type &o) {
    for (int i = 0; i < N; i++)
      data[i] *= o.data[i];
    return *this;
  }
  vec_type &operator/=(const vec_type &o) {
    for (int i = 0; i < N; i++)
      data[i] /= o.data[i];
    return *this;
  }
};

#define TL_DEFINE_VEC(T)                                                       \
  using T##2 = vec_type<T, 2>;                                                 \
  using T##4 = vec_type<T, 4>;                                                 \
  using T##8 = vec_type<T, 8>;                                                 \
  using T##16 = vec_type<T, 16>;

TL_DEFINE_VEC(float)
TL_DEFINE_VEC(double)
TL_DEFINE_VEC(half)
TL_DEFINE_VEC(int8_t)
TL_DEFINE_VEC(int16_t)
TL_DEFINE_VEC(int32_t)
TL_DEFINE_VEC(int64_t)
TL_DEFINE_VEC(uint8_t)
TL_DEFINE_VEC(uint16_t)
TL_DEFINE_VEC(uint32_t)
TL_DEFINE_VEC(uint64_t)

#undef TL_DEFINE_VEC

namespace tl {

// Standard scalar overloads preserve float/double precision; ADL selects the
// half_float overload for FP16 lanes. Each input lane is evaluated once.
#define TL_DEFINE_VEC_MATH(NAME)                                               \
  template <typename T, int N>                                                 \
  inline vec_type<T, N> NAME(const vec_type<T, N> &x) {                        \
    using std::NAME;                                                           \
    vec_type<T, N> result;                                                     \
    for (int i = 0; i < N; ++i) {                                              \
      result.data[i] = NAME(x.data[i]);                                        \
    }                                                                          \
    return result;                                                             \
  }

TL_DEFINE_VEC_MATH(exp)
TL_DEFINE_VEC_MATH(exp2)
TL_DEFINE_VEC_MATH(erf)
TL_DEFINE_VEC_MATH(log)
TL_DEFINE_VEC_MATH(log2)
TL_DEFINE_VEC_MATH(log10)
TL_DEFINE_VEC_MATH(log1p)
TL_DEFINE_VEC_MATH(tanh)
TL_DEFINE_VEC_MATH(tan)
TL_DEFINE_VEC_MATH(trunc)
TL_DEFINE_VEC_MATH(atan)
TL_DEFINE_VEC_MATH(atanh)
TL_DEFINE_VEC_MATH(cos)
TL_DEFINE_VEC_MATH(acos)
TL_DEFINE_VEC_MATH(cosh)
TL_DEFINE_VEC_MATH(acosh)
TL_DEFINE_VEC_MATH(sin)
TL_DEFINE_VEC_MATH(asin)
TL_DEFINE_VEC_MATH(sinh)
TL_DEFINE_VEC_MATH(asinh)
TL_DEFINE_VEC_MATH(sqrt)
TL_DEFINE_VEC_MATH(floor)
TL_DEFINE_VEC_MATH(ceil)
TL_DEFINE_VEC_MATH(round)
TL_DEFINE_VEC_MATH(nearbyint)

#undef TL_DEFINE_VEC_MATH

} // namespace tl

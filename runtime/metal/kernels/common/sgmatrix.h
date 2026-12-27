#pragma once
#include <metal_stdlib>
using namespace metal;

namespace sgmatrix {
// A lane's thread_elements() are M[fm][fn] and M[fm][fn + 1].
struct Lane {
  ushort fm;
  ushort fn;
};
inline Lane lane_map(uint lane) {
  const uint qid = lane >> 2;
  Lane l;
  l.fm = ushort((qid & 4) | ((lane >> 1) & 3));
  l.fn = ushort(((qid & 2) << 1) | ((lane & 1) << 1));
  return l;
}

// The lane that holds M[fm][fn], fn even.
inline uint lane_of(uint fm, uint fn) { return (fm & 4) << 2 | (fn & 4) << 1 | (fm & 3) << 1 | (fn & 2) >> 1; }

template <typename T>
__attribute__((always_inline)) inline thread vec<T, 2> &te(thread simdgroup_matrix<T, 8, 8> &m) {
  return reinterpret_cast<thread vec<T, 2> &>(m.thread_elements());
}

// c += a x b. A simdgroup_matrix that outlives this call would be kept in thread memory, not registers.
template <typename T, typename U = T>
__attribute__((always_inline)) inline void
mma_acc(thread float2 &c, vec<T, 2> a, vec<U, 2> b) {
  simdgroup_matrix<T, 8, 8> A;
  simdgroup_matrix<U, 8, 8> B;
  simdgroup_matrix<float, 8, 8> C, D;
  te(A) = a;
  te(B) = b;
  te(C) = c;
  simdgroup_multiply_accumulate(D, A, B, C);
  c = te(D);
}
// The same MMA with operands of two types: Apple7/8 (M1/M2), which have no bf16 arithmetic, take exact half or fp32
// weights against fp32 activations.
template <typename TA, typename TB>
__attribute__((always_inline)) inline void
mma_mixed(thread float2 &c, vec<TA, 2> a, vec<TB, 2> b) {
  simdgroup_matrix<TA, 8, 8> A;
  simdgroup_matrix<TB, 8, 8> B;
  simdgroup_matrix<float, 8, 8> C, D;
  te(A) = a;
  te(B) = b;
  te(C) = c;
  simdgroup_multiply_accumulate(D, A, B, C);
  c = te(D);
}
} // namespace sgmatrix

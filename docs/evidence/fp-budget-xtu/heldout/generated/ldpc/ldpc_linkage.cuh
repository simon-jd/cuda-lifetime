// The kernels declare the same dynamic shared array inside and outside
// extern "C". Give the block-scope externs one prior linkage for Clang.
extern "C" {
extern __shared__ unsigned int smem[];
}

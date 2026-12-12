// Forced only for opt-in Clang CUDA host analysis. Never use for code generation.
#pragma once
#if !defined(__clang__) || !defined(__CUDA__) || defined(__CUDA_ARCH__)
#error "relaxed device parsing requires a Clang CUDA host pass"
#endif

#ifdef __CLANG_CUDA_RUNTIME_WRAPPER_H__
// Load Clang's device-only allocation operators before widening __device__.
// Otherwise they collide with the host standard library's overloads.
#include <new>

// The runtime wrapper has already declared these CUDA overloads device-only.
// Their callers can now have host bodies too. Supply declarations only.
__host__ float min(float, float);
__host__ float max(float, float);
__host__ double min(double, double);
__host__ double max(double, double);
#endif

#undef __device__
#define __device__ __attribute__((host)) __attribute__((device))
#define CUDA_LIFETIME_RELAXED_DEVICE 1

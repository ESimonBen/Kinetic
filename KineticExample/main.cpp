/// main.cpp
#include <chrono>
#include <iostream>
#include <kinetic/tensor/tensorFactories.h>
#include <kinetic/operations/operatorOverloads.h>
//#include <kinetic/operations/reduction/reduction.h>
#include <kinetic/operations/elementwise/elementwise.h>
//#include <kinetic/operations/linearAlgebra/linearAlgebra.h>

// Overall Kinetic project
using namespace Kinetic;

// Memory subsystem in Kinetic
using namespace Kinetic::Memory;

// Tensor subsystem in Kinetic
using namespace Kinetic::TensorCore;

// Tensor pperations in Kinetic
using namespace Kinetic::Operations;

// Autograd subsystem in Kinetic
using namespace Kinetic::AutoGrad;

// Utilites (shape, strides calculation, dtype, scalar type, etc.)
using namespace Kinetic::Utils;

// Runtime stuff (allocator choice, RNG creation, etc.)
using namespace Kinetic::Runtime;


int main() {
	BFCAllocator bfc;
	CacheAllocator cache;

	for (size_t i = 1; i <= 100; ++i) {
		auto start = std::chrono::high_resolution_clock::now();
		void* alloc = bfc.Allocate(30 * i, 4);
		auto end = std::chrono::high_resolution_clock::now();

		auto diff = end - start;

		auto start2 = std::chrono::high_resolution_clock::now();
		void* alloc2 = cache.Allocate(30 * i, 4);
		auto end2 = std::chrono::high_resolution_clock::now();

		auto diff2 = end - start;

		std::cout << "BFC: " << diff << "\n";
		std::cout << "Cache: " << diff2 << "\n";

		bfc.Deallocate(alloc, 30 * i, 4);
		cache.Deallocate(alloc2, 30 * i, 4);
	}

	return 0;
}
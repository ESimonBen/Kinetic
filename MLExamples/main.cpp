/// main.cpp
#include <iostream>
#include <mlCore/tensor/tensor.h>

using namespace MLCore;
using namespace MLCore::TensorCore;

int main() {
    auto nums = Eye(10, 2);

    nums.Print();

    return 0;
}
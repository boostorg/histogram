# Using Boost.Histogram with CMake

Boost.Histogram is header-only, but its headers depend on other Boost libraries.
The following standalone project fetches the required libraries; it does not need
an existing Boost installation. It requires CMake 3.14 or newer and Git.

Create a `CMakeLists.txt`:

```cmake
cmake_minimum_required(VERSION 3.14)
project(histogram_example LANGUAGES CXX)

include(FetchContent)

function(fetch_boost_histogram)
  # Keep the consumer's BUILD_TESTING setting while skipping Boost's tests.
  set(BUILD_TESTING OFF)
  foreach(lib IN ITEMS assert config core mp11 throw_exception variant2 histogram)
    FetchContent_Declare(boost_${lib}
      GIT_REPOSITORY https://github.com/boostorg/${lib}.git
      GIT_TAG boost-1.93.0
      GIT_SHALLOW TRUE)
    FetchContent_MakeAvailable(boost_${lib})
  endforeach()
endfunction()

fetch_boost_histogram()

add_executable(histogram_example main.cpp)
target_link_libraries(histogram_example PRIVATE Boost::histogram)
```

All libraries use the same Boost release tag. Configure with an internet
connection to fetch them. `Boost::histogram` supplies its include paths and
required C++ standard to the executable.

Create `main.cpp`:

```cpp
#include <boost/histogram.hpp>
#include <iostream>

int main() {
  namespace bh = boost::histogram;
  auto h = bh::make_histogram(bh::axis::regular<>(4, 0.0, 2.0));
  h(0.4);
  h(0.3);
  std::cout << h.at(0) << '\n';
}
```

Configure, build, and run it:

```sh
cmake -S . -B build
cmake --build build
./build/histogram_example
```

The program prints `2`. On a multi-configuration generator, run the executable
from the configuration directory, for example `build/Debug/histogram_example`.

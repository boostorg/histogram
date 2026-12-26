// Distributed under the Boost Software License, Version 1.0.
// (See accompanying file LICENSE_1_0.txt
// or copy at http://www.boost.org/LICENSE_1_0.txt)

//[ guide_mapped_storage

#include <boost/container/vector.hpp>
#include <boost/histogram.hpp>
#include <boost/interprocess/file_mapping.hpp>
#include <boost/interprocess/managed_mapped_file.hpp>
#include <cassert>
#include <exception>
#include <iostream>
#include <random>
#include <string>

int main() try {
  namespace bip = boost::interprocess;
  using namespace boost::histogram;

  // Only remove the scratch file if this process created it.
  const auto path = "histogram-" + std::to_string(std::random_device{}()) + ".bin";
  struct cleanup {
    const char* name = nullptr;
    ~cleanup() {
      if (name) bip::file_mapping::remove(name);
    }
  } guard;
  bip::managed_mapped_file file(bip::create_only, path.c_str(), 1024 * 1024);
  guard.name = path.c_str();

  // Use the segment's allocator for the bin counters.
  auto alloc = file.get_allocator<unsigned>();
  using counts = boost::container::vector<unsigned, decltype(alloc)>;
  auto h = make_histogram_with(counts(alloc), axis::integer<>(0, 1000));

  h(42);
  h(42);
  assert(h.at(42) == 2);
  assert(file.belongs_to_segment(&h.at(42)));
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}

//]

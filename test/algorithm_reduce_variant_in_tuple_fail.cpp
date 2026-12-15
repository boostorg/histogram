// Copyright 2026 Henry Schreiner
//
// Distributed under the Boost Software License, Version 1.0.
// (See accompanying file LICENSE_1_0.txt
// or copy at http://www.boost.org/LICENSE_1_0.txt)

#include <boost/histogram/algorithm/reduce.hpp>
#include <boost/histogram/axis/integer.hpp>
#include <boost/histogram/axis/regular.hpp>
#include <boost/histogram/axis/variant.hpp>
#include <boost/histogram/histogram.hpp>
#include <boost/histogram/unlimited_storage.hpp>
#include <tuple>

int main() {
  using namespace boost::histogram;
  using R = axis::regular<>;
  using VA = axis::variant<R, axis::integer<>>;

  // axis::variant in a tuple is not supported, use a vector of variants
  auto h = histogram<std::tuple<VA>>(std::make_tuple(VA(R(4, 0, 4))));
  (void)algorithm::reduce(h, algorithm::rebin(2));
}

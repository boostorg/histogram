// Copyright 2015-2018 Hans Dembinski
//
// Distributed under the Boost Software License, Version 1.0.
// (See accompanying file LICENSE_1_0.txt
// or copy at http://www.boost.org/LICENSE_1_0.txt)

#include <boost/core/lightweight_test.hpp>
#include <boost/histogram/algorithm/project.hpp>
#include <boost/histogram/algorithm/sum.hpp>
#include <boost/histogram/axis/integer.hpp>
#include <boost/histogram/axis/ostream.hpp>
#include <boost/histogram/axis/regular.hpp>
#include <boost/histogram/literals.hpp>
#include <boost/histogram/ostream.hpp>
#include <iterator>
#include <sstream>
#include <vector>
#include "histogram.hpp"
#include "throw_exception.hpp"

using namespace boost::histogram;
using namespace boost::histogram::literals; // to get _c suffix
using namespace boost::histogram::algorithm;

// Unsized input range: a second traversal would see an exhausted stream.
struct axis_indices {
  std::istream& input;
  auto begin() const { return std::istream_iterator<unsigned>(input); }
  auto end() const { return std::istream_iterator<unsigned>(); }
};

template <typename Tag>
void run_tests() {
  {
    auto h = make(Tag(), axis::integer<>(0, 2), axis::integer<>(0, 3));
    h(0, 0);
    h(0, 1);
    h(1, 0);
    h(1, 1);
    h(1, 2);
    h(1, 2);

    /*
      matrix layout:

      x ->
    y 1 1
    | 1 1
    v 0 2
    */

    auto hx = project(h, 0_c);
    BOOST_TEST_EQ(hx.rank(), 1);
    BOOST_TEST_EQ(sum(hx), 6);
    BOOST_TEST_EQ(hx.axis(), h.axis(0_c));
    BOOST_TEST_EQ(hx.at(0), 2);
    BOOST_TEST_EQ(hx.at(1), 4);

    auto hy = project(h, 1_c);
    BOOST_TEST_EQ(hy.rank(), 1);
    BOOST_TEST_EQ(sum(hy), 6);
    BOOST_TEST_EQ(hy.axis(), h.axis(1_c));
    BOOST_TEST_EQ(hy.at(0), 2);
    BOOST_TEST_EQ(hy.at(1), 2);
    BOOST_TEST_EQ(hy.at(2), 2);

    auto hyx = project(h, 1_c, 0_c);
    BOOST_TEST_EQ(hyx.rank(), 2);
    BOOST_TEST_EQ(sum(hyx), 6);
    BOOST_TEST_EQ(hyx.axis(0_c), h.axis(1_c));
    BOOST_TEST_EQ(hyx.axis(1_c), h.axis(0_c));
    BOOST_TEST_EQ(hyx.at(0, 0), 1);
    BOOST_TEST_EQ(hyx.at(1, 0), 1);
    BOOST_TEST_EQ(hyx.at(2, 0), 0);
    BOOST_TEST_EQ(hyx.at(0, 1), 1);
    BOOST_TEST_EQ(hyx.at(1, 1), 1);
    BOOST_TEST_EQ(hyx.at(2, 1), 2);

    // explicit coverage::all should match default behavior
    auto hx_all = project(h, coverage::all, 0_c);
    BOOST_TEST_EQ(sum(hx_all), sum(hx));

    // coverage::inner excludes underflow/overflow; for integer axes with default
    // options there are no underflow/overflow bins, so inner gives same result
    auto hx_inner = project(h, coverage::inner, 0_c);
    BOOST_TEST_EQ(sum(hx_inner), 6);
    BOOST_TEST_EQ(hx_inner.at(0), 2);
    BOOST_TEST_EQ(hx_inner.at(1), 4);
  }

  {
    auto h =
        make(Tag(), axis::integer<>(0, 2), axis::integer<>(0, 3), axis::integer<>(0, 4));
    h(0, 0, 0);
    h(0, 1, 0);
    h(0, 1, 1);
    h(0, 0, 2);
    h(1, 0, 2);

    auto h_0 = project(h, 0_c);
    BOOST_TEST_EQ(h_0.rank(), 1);
    BOOST_TEST_EQ(sum(h_0), 5);
    BOOST_TEST_EQ(h_0.at(0), 4);
    BOOST_TEST_EQ(h_0.at(1), 1);
    BOOST_TEST_EQ(h_0.axis(), axis::integer<>(0, 2));

    auto h_1 = project(h, 1_c);
    BOOST_TEST_EQ(h_1.rank(), 1);
    BOOST_TEST_EQ(sum(h_1), 5);
    BOOST_TEST_EQ(h_1.at(0), 3);
    BOOST_TEST_EQ(h_1.at(1), 2);
    BOOST_TEST_EQ(h_1.axis(), axis::integer<>(0, 3));

    auto h_2 = project(h, 2_c);
    BOOST_TEST_EQ(h_2.rank(), 1);
    BOOST_TEST_EQ(sum(h_2), 5);
    BOOST_TEST_EQ(h_2.at(0), 2);
    BOOST_TEST_EQ(h_2.at(1), 1);
    BOOST_TEST_EQ(h_2.at(2), 2);
    BOOST_TEST_EQ(h_2.axis(), axis::integer<>(0, 4));

    auto h_01 = project(h, 0_c, 1_c);
    BOOST_TEST_EQ(h_01.rank(), 2);
    BOOST_TEST_EQ(sum(h_01), 5);
    BOOST_TEST_EQ(h_01.at(0, 0), 2);
    BOOST_TEST_EQ(h_01.at(0, 1), 2);
    BOOST_TEST_EQ(h_01.at(1, 0), 1);
    BOOST_TEST_EQ(h_01.axis(0_c), axis::integer<>(0, 2));
    BOOST_TEST_EQ(h_01.axis(1_c), axis::integer<>(0, 3));

    auto h_02 = project(h, 0_c, 2_c);
    BOOST_TEST_EQ(h_02.rank(), 2);
    BOOST_TEST_EQ(sum(h_02), 5);
    BOOST_TEST_EQ(h_02.at(0, 0), 2);
    BOOST_TEST_EQ(h_02.at(0, 1), 1);
    BOOST_TEST_EQ(h_02.at(0, 2), 1);
    BOOST_TEST_EQ(h_02.at(1, 2), 1);
    BOOST_TEST_EQ(h_02.axis(0_c), axis::integer<>(0, 2));
    BOOST_TEST_EQ(h_02.axis(1_c), axis::integer<>(0, 4));

    auto h_12 = project(h, 1_c, 2_c);
    BOOST_TEST_EQ(h_12.rank(), 2);
    BOOST_TEST_EQ(sum(h_12), 5);
    BOOST_TEST_EQ(h_12.at(0, 0), 1);
    BOOST_TEST_EQ(h_12.at(1, 0), 1);
    BOOST_TEST_EQ(h_12.at(1, 1), 1);
    BOOST_TEST_EQ(h_12.at(0, 2), 2);
    BOOST_TEST_EQ(h_12.axis(0_c), axis::integer<>(0, 3));
    BOOST_TEST_EQ(h_12.axis(1_c), axis::integer<>(0, 4));

    auto h_210 = project(h, 2_c, 1_c, 0_c);
    BOOST_TEST_EQ(h_210.at(0, 0, 0), 1);
    BOOST_TEST_EQ(h_210.at(0, 1, 0), 1);
    BOOST_TEST_EQ(h_210.at(1, 1, 0), 1);
    BOOST_TEST_EQ(h_210.at(2, 0, 0), 1);
    BOOST_TEST_EQ(h_210.at(2, 0, 1), 1);
  }

  {
    // regular axes have underflow/overflow by default
    auto h = make(Tag(), axis::regular<>(2, 0.0, 2.0), axis::regular<>(3, 0.0, 3.0));
    h(-1, -1); // underflow,underflow
    h(0.5, 0.5);
    h(0.5, 1.5);
    h(1.5, 0.5);
    h(1.5, 1.5);
    h(1.5, 3.5); // overflow on second axis
    h(2.5, 0.5); // overflow on first axis

    auto hx_all = project(h, coverage::all, 0_c);
    BOOST_TEST_EQ(hx_all.rank(), 1);
    // all bins summed: 7 entries total
    BOOST_TEST_EQ(sum(hx_all), 7);
    // hx has underflow + 2 bins + overflow
    BOOST_TEST_EQ(hx_all.at(-1), 1);
    BOOST_TEST_EQ(hx_all.at(0), 2);
    BOOST_TEST_EQ(hx_all.at(1), 3);
    BOOST_TEST_EQ(hx_all.at(2), 1);

    // coverage::inner skips the flow bins of the removed axis only
    auto hx_inner = project(h, coverage::inner, 0_c);
    BOOST_TEST_EQ(hx_inner.rank(), 1);
    BOOST_TEST_EQ(sum(hx_inner), 5);
    BOOST_TEST_EQ(hx_inner.at(-1), 0);
    BOOST_TEST_EQ(hx_inner.at(0), 2);
    BOOST_TEST_EQ(hx_inner.at(1), 2);
    BOOST_TEST_EQ(hx_inner.at(2), 1);

    // no axis is removed, so nothing is skipped
    BOOST_TEST_EQ(project(h, coverage::inner, 1_c, 0_c), project(h, 1_c, 0_c));
  }

  // removed axis without bins: coverage::inner has nothing to sum
  {
    auto h1 = make(Tag(), axis::regular<>(2, 0.0, 2.0), axis::integer<>(0, 0));
    auto h2 = make(Tag(), axis::integer<>(0, 0), axis::regular<>(2, 0.0, 2.0));
    for (auto x : {-1.0, 0.5, 1.5, 2.5}) {
      h1(x, x < 1 ? -1 : 0);
      h2(x < 1 ? -1 : 0, x);
    }
    BOOST_TEST_EQ(sum(project(h1, coverage::all, 0_c)), 4);
    BOOST_TEST_EQ(sum(project(h2, coverage::all, 1_c)), 4);
    BOOST_TEST_EQ(sum(project(h1, coverage::inner, 0_c)), 0);
    BOOST_TEST_EQ(sum(project(h2, coverage::inner, 1_c)), 0);
    BOOST_TEST_EQ(sum(project(h1, coverage::inner, std::vector<int>{0})), 0);
    BOOST_TEST_EQ(sum(project(h2, coverage::inner, std::vector<int>{1})), 0);
  }

  // mixed flow options and reordered remaining axes
  {
    using under = axis::integer<int, axis::null_type, axis::option::underflow_t>;
    using over = axis::integer<int, axis::null_type, axis::option::overflow_t>;
    auto h = make(Tag(), under(0, 2), axis::integer<>(0, 2), over(0, 2));
    int w = 0;
    for (int i = -1; i < 3; ++i)
      for (int j = -1; j < 3; ++j)
        for (int k = -1; k < 3; ++k) h(i, j, k, weight(++w));

    auto ref = project(h, 2_c, 0_c);
    ref.reset();
    for (auto&& x : indexed(h, coverage::all))
      if (0 <= x.index(1) && x.index(1) < 2) ref.at(x.index(2), x.index(0)) += *x;

    BOOST_TEST_EQ(project(h, coverage::inner, 2_c, 0_c), ref);
    BOOST_TEST_EQ(project(h, coverage::inner, std::vector<int>{2, 0}), ref);

    std::istringstream input("2 0");
    BOOST_TEST_EQ(project(h, coverage::inner, axis_indices{input}), ref);
    const unsigned order[] = {2, 0};
    BOOST_TEST_EQ(project(h, order), project(h, 2_c, 0_c));
  }
}

// split out dynamic tests as workaround for compiler bug in
// Visual Studio 2019 14.29.30133 (19.29.30145.0), see PR 388 by Ed Catmur
void run_dynamic_tests() {
  {
    auto h = make(dynamic_tag(), axis::integer<>(0, 2), axis::integer<>(0, 3));
    h(0, 0);
    h(0, 1);
    h(1, 0);
    h(1, 1);
    h(1, 2);
    h(1, 2);

    std::vector<int> x;

    x = {0};
    auto hx = project(h, x);
    BOOST_TEST_EQ(hx.rank(), 1);
    BOOST_TEST_EQ(sum(hx), 6);
    BOOST_TEST_EQ(hx.at(0), 2);
    BOOST_TEST_EQ(hx.at(1), 4);
    BOOST_TEST(hx.axis() == h.axis(0_c));

    x = {1};
    auto hy = project(h, x);
    BOOST_TEST_EQ(hy.rank(), 1);
    BOOST_TEST_EQ(sum(hy), 6);
    BOOST_TEST_EQ(hy.at(0), 2);
    BOOST_TEST_EQ(hy.at(1), 2);
    BOOST_TEST_EQ(hy.at(2), 2);
    BOOST_TEST(hy.axis() == h.axis(1_c));

    x = {1, 0};
    auto hyx = project(h, x);
    BOOST_TEST_EQ(hyx.rank(), 2);
    BOOST_TEST_EQ(hyx.axis(0_c), h.axis(1_c));
    BOOST_TEST_EQ(hyx.axis(1_c), h.axis(0_c));
    BOOST_TEST_EQ(sum(hyx), 6);
    BOOST_TEST_EQ(hyx.at(0, 0), 1);
    BOOST_TEST_EQ(hyx.at(1, 0), 1);
    BOOST_TEST_EQ(hyx.at(0, 1), 1);
    BOOST_TEST_EQ(hyx.at(1, 1), 1);
    BOOST_TEST_EQ(hyx.at(2, 1), 2);

    // explicit coverage::all should match default behavior
    x = {0};
    auto hx_all = project(h, coverage::all, x);
    BOOST_TEST_EQ(sum(hx_all), sum(hx));

    // coverage::inner excludes underflow/overflow; for integer axes with default
    // options there are no underflow/overflow bins, so inner gives same result
    x = {0};
    auto hx_inner = project(h, coverage::inner, x);
    BOOST_TEST_EQ(sum(hx_inner), 6);
    BOOST_TEST_EQ(hx_inner.at(0), 2);
    BOOST_TEST_EQ(hx_inner.at(1), 4);

    {
      auto hf =
          make(dynamic_tag(), axis::regular<>(2, 0.0, 2.0), axis::regular<>(3, 0.0, 3.0));
      hf(-1, -1); // underflow,underflow
      hf(0.5, 0.5);
      hf(1.5, 3.5); // overflow on second axis
      hf(2.5, 0.5); // overflow on first axis

      // coverage::inner skips the flow bins of the removed axis only
      x = {0};
      auto hfx = project(hf, coverage::inner, x);
      BOOST_TEST_EQ(sum(hfx), 2);
      BOOST_TEST_EQ(hfx.at(-1), 0);
      BOOST_TEST_EQ(hfx.at(0), 1);
      BOOST_TEST_EQ(hfx.at(1), 0);
      BOOST_TEST_EQ(hfx.at(2), 1);

      x = {1, 0};
      BOOST_TEST_EQ(project(hf, coverage::inner, x), project(hf, x));
    }

    // indices must be unique
    x = {0, 0};
    BOOST_TEST_THROWS((void)project(h, x), std::invalid_argument);

    // indices must be valid
    x = {2, 1};
    BOOST_TEST_THROWS((void)project(h, x), std::invalid_argument);
  }

  // iterable indices with static histogram of identical axis types
  {
    auto h = make(static_tag(), axis::integer<>(0, 2), axis::integer<>(0, 3));
    h(0, 0);
    h(1, 2);
    h(1, 2);

    auto hy = project(h, std::vector<int>{1});
    BOOST_TEST_EQ(hy.rank(), 1);
    BOOST_TEST_EQ(hy.axis(), h.axis(1_c));
    BOOST_TEST_EQ(hy.at(0), 1);
    BOOST_TEST_EQ(hy.at(1), 0);
    BOOST_TEST_EQ(hy.at(2), 2);
  }
}

int main() {
  run_tests<static_tag>();
  run_tests<dynamic_tag>();
  run_dynamic_tests();

  return boost::report_errors();
}

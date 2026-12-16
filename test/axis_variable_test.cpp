// Copyright 2015-2017 Hans Dembinski
//
// Distributed under the Boost Software License, Version 1.0.
// (See accompanying file LICENSE_1_0.txt
// or copy at http://www.boost.org/LICENSE_1_0.txt)

#include <boost/core/lightweight_test.hpp>
#include <boost/histogram/axis/ostream.hpp>
#include <boost/histogram/axis/variable.hpp>
#include <cmath>
#include <limits>
#include <sstream>
#include <type_traits>
#include <vector>
#include "axis.hpp"
#include "is_close.hpp"
#include "ostream.hpp"
#include "str.hpp"
#include "throw_exception.hpp"

using namespace boost::histogram;
namespace op = boost::histogram::axis::option;

int main() {
  constexpr auto inf = std::numeric_limits<double>::infinity();
  constexpr auto nan = std::numeric_limits<double>::quiet_NaN();

  BOOST_TEST(std::is_nothrow_move_assignable<axis::variable<>>::value);
  BOOST_TEST(std::is_nothrow_move_constructible<axis::variable<>>::value);

  // bad_ctors
  {
    BOOST_TEST_THROWS(axis::variable<>(std::vector<double>{}), std::invalid_argument);
    BOOST_TEST_THROWS(axis::variable<>({1.0}), std::invalid_argument);
    BOOST_TEST_THROWS(axis::variable<>({1.0, 1.0}), std::invalid_argument);
    BOOST_TEST_THROWS(axis::variable<>({1.0, -1.0}), std::invalid_argument);
    BOOST_TEST_THROWS((axis::variable<>{{1.0, 2.0, nan}}), std::invalid_argument);
    BOOST_TEST_THROWS((axis::variable<>{{1.0, nan, 2.0}}), std::invalid_argument);
    BOOST_TEST_THROWS((axis::variable<>{{nan, 1.0, 2.0}}), std::invalid_argument);
    BOOST_TEST_THROWS((axis::variable<>{{inf, inf}}), std::invalid_argument);
  }

  // axis::variable
  {
    axis::variable<> a{{-1, 0, 1}, "foo"};
    BOOST_TEST_EQ(a.size(), 2);
    BOOST_TEST_EQ(a.metadata(), "foo");
    BOOST_TEST_EQ(static_cast<const axis::variable<>&>(a).metadata(), "foo");
    a.metadata() = "bar";
    BOOST_TEST_EQ(static_cast<const axis::variable<>&>(a).metadata(), "bar");
    BOOST_TEST_EQ(a.bin(-1).lower(), -inf);
    BOOST_TEST_EQ(a.bin(a.size()).upper(), inf);
    BOOST_TEST_EQ(a.value(0), -1);
    BOOST_TEST_EQ(a.value(0.5), -0.5);
    BOOST_TEST_EQ(a.value(1), 0);
    BOOST_TEST_EQ(a.value(1.5), 0.5);
    BOOST_TEST_EQ(a.value(2), 1);
    BOOST_TEST_EQ(a.index(-10), -1);
    BOOST_TEST_EQ(a.index(-1), 0);
    BOOST_TEST_EQ(a.index(0), 1);
    BOOST_TEST_EQ(a.index(1), 2);
    BOOST_TEST_EQ(a.index(10), 2);
    BOOST_TEST_EQ(a.index(-inf), -1);
    BOOST_TEST_EQ(a.index(inf), 2);
    BOOST_TEST_EQ(a.index(nan), 2);

    BOOST_TEST_EQ(str(a),
                  "variable(-1, 0, 1, metadata=\"bar\", options=underflow | overflow)");

    axis::variable<> b;
    BOOST_TEST_NE(a, b);
    b = a;
    BOOST_TEST_EQ(a, b);
    axis::variable<> c = std::move(b);
    BOOST_TEST_EQ(c, a);
    axis::variable<> d;
    BOOST_TEST_NE(c, d);
    d = std::move(c);
    BOOST_TEST_EQ(d, a);
    axis::variable<> e{-2, 0, 2};
    BOOST_TEST_NE(a, e);
  }

  // infinity values in constructor
  {
    axis::variable<> a{{-inf, 1.0, 2.0, inf}};
    BOOST_TEST_EQ(a.index(-inf), 0);
    BOOST_TEST_EQ(a.index(0.0), 0);
    BOOST_TEST_EQ(a.index(1.0), 1);
    BOOST_TEST_EQ(a.index(2.0), 2);
    BOOST_TEST_EQ(a.index(inf), 3);

    BOOST_TEST_EQ(a.value(-1), -inf);
    BOOST_TEST_EQ(a.value(-0.5), -inf);
    BOOST_TEST_EQ(a.value(0), -inf);
    BOOST_TEST_EQ(a.value(0.5), -inf);
    BOOST_TEST_EQ(a.value(1), 1.0);
    BOOST_TEST_EQ(a.value(1.5), 1.5);
    BOOST_TEST_EQ(a.value(2), 2.0);
    BOOST_TEST_EQ(a.value(2.5), inf);
    BOOST_TEST_EQ(a.value(3), inf);
    BOOST_TEST_EQ(a.value(4), inf);

    BOOST_TEST_EQ(str(a), "variable(-inf, 1, 2, inf, options=underflow | overflow)");
  }

  // axis::variable circular
  {
    axis::variable<double, axis::null_type, op::circular_t> a{-1, 1, 2};
    BOOST_TEST_EQ(a.value(-2), -4);
    BOOST_TEST_EQ(a.value(-1), -2);
    BOOST_TEST_EQ(a.value(0), -1);
    BOOST_TEST_EQ(a.value(1), 1);
    BOOST_TEST_EQ(a.value(2), 2);
    BOOST_TEST_EQ(a.value(3), 4);
    BOOST_TEST_EQ(a.value(4), 5);
    BOOST_TEST_EQ(a.index(-3), 0); // -3 + 3 = 0
    BOOST_TEST_EQ(a.index(-2), 1); // -2 + 3 = 1
    BOOST_TEST_EQ(a.index(-1), 0);
    BOOST_TEST_EQ(a.index(0), 0);
    BOOST_TEST_EQ(a.index(1), 1);
    BOOST_TEST_EQ(a.index(2), 0);
    BOOST_TEST_EQ(a.index(3), 0); // 3 - 3 = 0
    BOOST_TEST_EQ(a.index(4), 1); // 4 - 3 = 1
  }

  // axis::variable circular with size > 2 and non-equidistant bins;
  // the error in value() cancels for size == 2 and integer arguments
  {
    axis::variable<double, axis::null_type, op::circular_t> a{0, 1, 3, 4};
    BOOST_TEST_EQ(a.value(-1), -1); // vec_[2] - period
    BOOST_TEST_EQ(a.value(0), 0);
    BOOST_TEST_EQ(a.value(1), 1);
    BOOST_TEST_EQ(a.value(2), 3);
    BOOST_TEST_EQ(a.value(3), 4);
    BOOST_TEST_EQ(a.value(4), 5);
    BOOST_TEST_EQ(a.value(0.5), 0.5);
    BOOST_TEST_EQ(a.value(1.5), 2);
    BOOST_TEST_EQ(a.value(2.5), 3.5);
  }

  // axis::variable circular with float, see issue #380
  {
    using A = axis::variable<float, axis::null_type, op::circular_t>;
    constexpr auto finf = std::numeric_limits<float>::infinity();
    constexpr auto fnan = std::numeric_limits<float>::quiet_NaN();

    // period 199999999 is not representable as float
    A a{1.f, 1e8f, 2e8f};
    BOOST_TEST_EQ(a.index(1.f), 0);
    BOOST_TEST_EQ(a.index(1e8f), 1);
    BOOST_TEST_EQ(a.index(2e8f), 0);
    BOOST_TEST_EQ(a.index(4e8f), 0);  // wraps to 2
    BOOST_TEST_EQ(a.index(0.f), 1);   // wraps to 199999999
    BOOST_TEST_EQ(a.index(-1e8f), 0); // wraps to 99999999, just below edge
    BOOST_TEST_EQ(a.index(finf), 2);
    BOOST_TEST_EQ(a.index(-finf), 2);
    BOOST_TEST_EQ(a.index(fnan), 2);

    A b{-2e8f, -1e8f, -1.f};
    BOOST_TEST_EQ(b.index(-2e8f), 0);
    BOOST_TEST_EQ(b.index(-1e8f), 1);
    BOOST_TEST_EQ(b.index(-1.f), 0);
    BOOST_TEST_EQ(b.index(0.f), 0);   // wraps to -199999999
    BOOST_TEST_EQ(b.index(-4e8f), 1); // wraps to -2

    // offset is large compared to period
    A c{100000000.f, 100000008.f, 100000024.f};
    BOOST_TEST_EQ(c.index(-16.f), 1); // wraps to 100000016
    BOOST_TEST_EQ(c.index(-8.f), 0);  // wraps to 100000000
    BOOST_TEST_EQ(c.index(0.f), 1);   // wraps to 100000008
    BOOST_TEST_EQ(c.index(16.f), 0);  // wraps to 100000000

    // tiny distance to an edge must not be rounded away
    A d{1.f, 2.f, 3.f};
    BOOST_TEST_EQ(d.index(-1e-30f), 0); // just below 2
    BOOST_TEST_EQ(d.index(0.f), 1);
    BOOST_TEST_EQ(d.index(1e-30f), 1);
    A e{-1.f, 0.f, 1.f};
    BOOST_TEST_EQ(e.index(-1e-30f), 0);

    // large magnitude
    A f{0.f, 1.f, 2.f, 3.f};
    BOOST_TEST_EQ(f.index(std::ldexp(1.f, 100)), 1);
    BOOST_TEST_EQ(f.index(std::ldexp(1.f, 101)), 2);
    BOOST_TEST_EQ(f.index(-std::ldexp(1.f, 100)), 2);
    BOOST_TEST_EQ(f.index(-std::ldexp(1.f, 101)), 1);

    // period overflows float, but not double
    A g{-3e38f, 0.f, 3e38f};
    BOOST_TEST_EQ(g.index(-1.f), 0);
    BOOST_TEST_EQ(g.index(1.f), 1);
    BOOST_TEST_EQ(g.index(3.2e38f), 0); // wraps to about -2.8e38

    // infinite period: all values are out of range
    A h{-finf, 0.f, finf};
    BOOST_TEST_EQ(h.index(0.f), 2);

    // The endpoints differ too much in magnitude for an exact double period.
    const auto tiny = std::ldexp(1.f, -40);
    const auto large = std::ldexp(1.f, 40);
    BOOST_TEST_EQ(A({tiny, 1.f, large}).index(0.f), 1);
    BOOST_TEST_EQ(A({-large, -1.f, -tiny}).index(0.f), 0);
  }

  // axis::regular with growth
  {
    using pii_t = std::pair<axis::index_type, axis::index_type>;
    axis::variable<double, axis::null_type, op::growth_t> a{0, 1};
    BOOST_TEST_EQ(a.size(), 1);
    BOOST_TEST_EQ(a.update(0), pii_t(0, 0));
    BOOST_TEST_EQ(a.size(), 1);
    BOOST_TEST_EQ(a.update(1.1), pii_t(1, -1));
    BOOST_TEST_EQ(a.size(), 2);
    BOOST_TEST_EQ(a.value(0), 0);
    BOOST_TEST_EQ(a.value(1), 1);
    BOOST_TEST_EQ(a.value(2), 1.5);
    BOOST_TEST_EQ(a.update(-0.1), pii_t(0, 1));
    BOOST_TEST_EQ(a.value(0), -0.5);
    BOOST_TEST_EQ(a.size(), 3);
    BOOST_TEST_EQ(a.update(10), pii_t(3, -1));
    BOOST_TEST_EQ(a.size(), 4);
    BOOST_TEST_IS_CLOSE(a.value(4), 10, 1e-9);
    BOOST_TEST_EQ(a.update(-10), pii_t(0, 1));
    BOOST_TEST_EQ(a.size(), 5);
    BOOST_TEST_IS_CLOSE(a.value(0), -10, 1e-9);

    BOOST_TEST_EQ(a.update(-inf), pii_t(-1, 0));
    BOOST_TEST_EQ(a.update(inf), pii_t(a.size(), 0));
    BOOST_TEST_EQ(a.update(nan), pii_t(a.size(), 0));
  }

  // axis with overflow bin represents open interval
  {
    axis::variable<double, boost::use_default, op::overflow_t> a{0.0, 0.5, 1.0};
    BOOST_TEST_EQ(a.index(0), 0);
    BOOST_TEST_EQ(a.index(0.49), 0);
    BOOST_TEST_EQ(a.index(0.50), 1);
    BOOST_TEST_EQ(a.index(0.99), 1);
    BOOST_TEST_EQ(a.index(1), 2);   // overflow bin
    BOOST_TEST_EQ(a.index(1.1), 2); // overflow bin
  }

  // axis without overflow bin represents a closed interval
  {
    axis::variable<double, boost::use_default, op::none_t> a{0.0, 0.5, 1.0};
    BOOST_TEST_EQ(a.index(0), 0);
    BOOST_TEST_EQ(a.index(0.49), 0);
    BOOST_TEST_EQ(a.index(0.50), 1);
    BOOST_TEST_EQ(a.index(0.99), 1);
    BOOST_TEST_EQ(a.index(1), 1);   // last ordinary bin
    BOOST_TEST_EQ(a.index(1.1), 2); // out of range
  }

  // iterators
  {
    test_axis_iterator(axis::variable<>{1, 2, 3}, 0, 2);
    test_axis_iterator(axis::variable<double, axis::null_type, op::circular_t>{1, 2, 3},
                       0, 2);
  }

  // shrink and rebin
  {
    using A = axis::variable<>;
    auto a = A({0, 1, 2, 3, 4, 5});
    auto b = A(a, 1, 4, 1);
    BOOST_TEST_EQ(b.size(), 3);
    BOOST_TEST_EQ(b.value(0), 1);
    BOOST_TEST_EQ(b.value(3), 4);
    auto c = A(a, 0, 4, 2);
    BOOST_TEST_EQ(c.size(), 2);
    BOOST_TEST_EQ(c.value(0), 0);
    BOOST_TEST_EQ(c.value(2), 4);
    auto e = A(a, 1, 5, 2);
    BOOST_TEST_EQ(e.size(), 2);
    BOOST_TEST_EQ(e.value(0), 1);
    BOOST_TEST_EQ(e.value(2), 5);
  }

  // shrink and rebin with circular option
  {
    using A = axis::variable<double, axis::null_type, op::circular_t>;
    auto a = A({1, 2, 3, 4, 5});
    BOOST_TEST_THROWS(A(a, 1, 4, 1), std::invalid_argument);
    BOOST_TEST_THROWS(A(a, 0, 3, 1), std::invalid_argument);
    auto b = A(a, 0, 4, 2);
    BOOST_TEST_EQ(b.size(), 2);
    BOOST_TEST_EQ(b.value(0), 1);
    BOOST_TEST_EQ(b.value(2), 5);
  }

  return boost::report_errors();
}

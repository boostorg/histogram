// Copyright 2018 Hans Dembinski
//
// Distributed under the Boost Software License, Version 1.0.
// (See accompanying file LICENSE_1_0.txt
// or copy at http://www.boost.org/LICENSE_1_0.txt)

#include <array>
#include <boost/core/lightweight_test.hpp>
#include <boost/histogram/algorithm/reduce.hpp>
#include <boost/histogram/algorithm/sum.hpp>
#include <boost/histogram/axis/category.hpp>
#include <boost/histogram/axis/integer.hpp>
#include <boost/histogram/axis/ostream.hpp>
#include <boost/histogram/axis/regular.hpp>
#include <boost/histogram/axis/variable.hpp>
#include <boost/histogram/indexed.hpp>
#include <boost/histogram/ostream.hpp>
#include <boost/histogram/unlimited_storage.hpp>
#include <boost/histogram/unsafe_access.hpp>
#include <vector>
#include "histogram.hpp"
#include "throw_exception.hpp"

using namespace boost::histogram;
using namespace boost::histogram::algorithm;

struct unreducible {
  axis::index_type index(int) const { return 0; }
  axis::index_type size() const { return 1; }
  friend std::ostream& operator<<(std::ostream& os, const unreducible&) {
    os << "unreducible";
    return os;
  }
};

template <typename Tag>
void run_tests() {
  // limitations: shrink does not work with arguments not convertible to double

  using R = axis::regular<double>;
  using ID = axis::integer<double, axis::empty_type>;
  using V = axis::variable<double, axis::empty_type>;
  using CI = axis::category<int, axis::empty_type>;

  // various failures
  {
    auto h = make(Tag(), R(4, 1, 5), R(3, -1, 2));

    // not allowed: invalid axis index
    BOOST_TEST_THROWS((void)reduce(h, slice(10, 2, 3)), std::invalid_argument);
    // not allowed: more positional commands than axes
    BOOST_TEST_THROWS((void)reduce(h, rebin(1), rebin(1), rebin(1)),
                      std::invalid_argument);
    // two slice requests for same axis not allowed
    BOOST_TEST_THROWS((void)reduce(h, slice(1, 0, 2), slice(1, 1, 3)),
                      std::invalid_argument);
    // two rebin requests for same axis not allowed
    BOOST_TEST_THROWS((void)reduce(h, rebin(0, 2), rebin(0, 2)), std::invalid_argument);
    // rebin and slice_and_rebin with merge > 1 requests for same axis cannot be fused
    BOOST_TEST_THROWS((void)reduce(h, slice_and_rebin(0, 1, 3, 2), rebin(0, 2)),
                      std::invalid_argument);
    BOOST_TEST_THROWS((void)reduce(h, shrink(1, 0, 2), crop(1, 0, 2)),
                      std::invalid_argument);
    // not allowed: slice with begin >= end
    BOOST_TEST_THROWS((void)reduce(h, slice(0, 1, 1)), std::invalid_argument);
    BOOST_TEST_THROWS((void)reduce(h, slice(0, 2, 1)), std::invalid_argument);
    // not allowed: shrink with lower == upper
    BOOST_TEST_THROWS((void)reduce(h, shrink(0, 0, 0)), std::invalid_argument);
    // not allowed: crop with lower == upper
    BOOST_TEST_THROWS((void)reduce(h, crop(0, 0, 0)), std::invalid_argument);
    // not allowed: shrink axis to zero size
    BOOST_TEST_THROWS((void)reduce(h, shrink(0, 10, 11)), std::invalid_argument);
    // not allowed: shrink with lower > upper
    BOOST_TEST_THROWS((void)reduce(h, shrink(1, 1.5, -0.5)), std::invalid_argument);
    // not allowed: slice which starts after the last bin
    BOOST_TEST_THROWS((void)reduce(h, slice(0, 5, 6)), std::invalid_argument);
    // same for an axis which does not check the range itself
    auto hv = make(Tag(), R(4, 1, 5), V({0, 1, 2, 3, 4, 5, 6, 7}));
    BOOST_TEST_THROWS((void)reduce(hv, shrink(1, 3.0, 0.5)), std::invalid_argument);
    BOOST_TEST_THROWS((void)reduce(hv, slice(1, 9, 10)), std::invalid_argument);
    // not allowed: rebin with zero merge
    BOOST_TEST_THROWS((void)reduce(h, rebin(0, 0)), std::invalid_argument);
    // not allowed: reducing unreducible axis
    BOOST_TEST_THROWS((void)reduce(make(Tag(), unreducible{}), slice(0, 1)),
                      std::invalid_argument);
    // not allowed: pick with empty index list
    BOOST_TEST_THROWS((void)pick(0, {}), std::invalid_argument);
    // not allowed: pick with duplicated indices
    BOOST_TEST_THROWS((void)pick(0, {1, 1}), std::invalid_argument);
    // not allowed: pick on axis which is not pickable
    BOOST_TEST_THROWS((void)reduce(h, pick(0, {1})), std::invalid_argument);
    // not allowed: pick combined with any other command for the same axis
    BOOST_TEST_THROWS((void)reduce(h, pick(0, {1}), rebin(0, 2)), std::invalid_argument);
    BOOST_TEST_THROWS((void)reduce(h, slice(0, 0, 2), pick(0, {1})),
                      std::invalid_argument);
    BOOST_TEST_THROWS((void)reduce(h, pick(0, {1}), pick(0, {2})), std::invalid_argument);
  }

  // shrink and crop behavior when value on edge and not on edge is inclusive:
  // - lower edge of shrink: pick bin which contains edge, lower <= x < upper
  // - upper edge of shrink: pick bin which contains edge + 1, lower < x <= upper
  {
    auto h = make(Tag(), ID(0.0, 3.0));
    const auto& ax = h.axis();
    BOOST_TEST_EQ(ax.value(0), 0.0);
    BOOST_TEST_EQ(ax.value(3), 3.0);
    BOOST_TEST_EQ(ax.index(-1.0), -1);
    BOOST_TEST_EQ(ax.index(3.0), 3);

    BOOST_TEST_EQ(reduce(h, shrink(-1, 5)).axis(), ID(0.0, 3.0));
    BOOST_TEST_EQ(reduce(h, shrink(0, 3)).axis(), ID(0.0, 3.0));
    BOOST_TEST_EQ(reduce(h, shrink(1, 3)).axis(), ID(1.0, 3.0));
    BOOST_TEST_EQ(reduce(h, shrink(1.001, 3)).axis(), ID(1.0, 3.0));
    BOOST_TEST_EQ(reduce(h, shrink(1.999, 3)).axis(), ID(1.0, 3.0));
    BOOST_TEST_EQ(reduce(h, shrink(2, 3)).axis(), ID(2.0, 3.0));
    BOOST_TEST_EQ(reduce(h, shrink(0, 2.999)).axis(), ID(0.0, 3.0));
    BOOST_TEST_EQ(reduce(h, shrink(0, 2.001)).axis(), ID(0.0, 3.0));
    BOOST_TEST_EQ(reduce(h, shrink(0, 2)).axis(), ID(0.0, 2.0));
    BOOST_TEST_EQ(reduce(h, shrink(0, 1.999)).axis(), ID(0.0, 2.0));

    BOOST_TEST_EQ(reduce(h, crop(-1, 5)).axis(), ID(0.0, 3.0));
    BOOST_TEST_EQ(reduce(h, crop(0, 3)).axis(), ID(0.0, 3.0));
    BOOST_TEST_EQ(reduce(h, crop(1, 3)).axis(), ID(1.0, 3.0));
    BOOST_TEST_EQ(reduce(h, crop(1.001, 3)).axis(), ID(1.0, 3.0));
    BOOST_TEST_EQ(reduce(h, crop(1.999, 3)).axis(), ID(1.0, 3.0));
    BOOST_TEST_EQ(reduce(h, crop(2, 3)).axis(), ID(2.0, 3.0));
    BOOST_TEST_EQ(reduce(h, crop(0, 2.999)).axis(), ID(0.0, 3.0));
    BOOST_TEST_EQ(reduce(h, crop(0, 2.001)).axis(), ID(0.0, 3.0));
    BOOST_TEST_EQ(reduce(h, crop(0, 2)).axis(), ID(0.0, 2.0));
    BOOST_TEST_EQ(reduce(h, crop(0, 1.999)).axis(), ID(0.0, 2.0));
  }

  // shrink and rebin
  {
    auto h = make_s(Tag(), std::vector<int>(), R(4, 1.0, 5.0, "1"), R(3, -1.0, 2.0, "2"));

    /*
      matrix layout:
      x ->
    y 1 0 1 0
    | 1 1 0 0
    v 0 2 1 3
    */
    h.at(0, 0) = 1;
    h.at(0, 1) = 1;
    h.at(1, 1) = 1;
    h.at(1, 2) = 2;
    h.at(2, 0) = 1;
    h.at(2, 2) = 1;
    h.at(3, 2) = 3;
    h.at(-1, -1) = 1; // underflow
    h.at(4, 3) = 1;   // overflow

    // should do nothing, index order does not matter
    auto hr = reduce(h, shrink(1, -1, 2), rebin(0, 1));
    BOOST_TEST_EQ(hr.rank(), 2);
    BOOST_TEST_EQ(sum(hr), 12);
    BOOST_TEST_EQ(hr.axis(0), R(4, 1, 5, "1"));
    BOOST_TEST_EQ(hr.axis(1), R(3, -1, 2, "2"));
    BOOST_TEST_EQ(hr, h);

    // noop slice
    hr = reduce(h, slice(1, 0, 4), slice(0, 0, 4));
    BOOST_TEST_EQ(hr, h);

    // shrinking along first axis
    hr = reduce(h, shrink(0, 2, 4));
    BOOST_TEST_EQ(hr.rank(), 2);
    BOOST_TEST_EQ(sum(hr), 12);
    BOOST_TEST_EQ(hr.axis(0), R(2, 2, 4, "1"));
    BOOST_TEST_EQ(hr.axis(1), R(3, -1, 2, "2"));
    BOOST_TEST_EQ(hr.at(-1, 0), 1); // underflow
    BOOST_TEST_EQ(hr.at(0, 0), 0);
    BOOST_TEST_EQ(hr.at(1, 0), 1);
    BOOST_TEST_EQ(hr.at(2, 0), 0); // overflow
    BOOST_TEST_EQ(hr.at(-1, 1), 1);
    BOOST_TEST_EQ(hr.at(0, 1), 1);
    BOOST_TEST_EQ(hr.at(1, 1), 0);
    BOOST_TEST_EQ(hr.at(2, 1), 0);
    BOOST_TEST_EQ(hr.at(-1, 2), 0);
    BOOST_TEST_EQ(hr.at(0, 2), 2);
    BOOST_TEST_EQ(hr.at(1, 2), 1);
    BOOST_TEST_EQ(hr.at(2, 2), 3);

    /*
      matrix layout:
      x
    y 1 0 1 0
      1 1 0 0
      0 2 1 3
    */

    hr = reduce(h, shrink_and_rebin(0, 2, 5, 2), rebin(1, 3));
    BOOST_TEST_EQ(hr.rank(), 2);
    BOOST_TEST_EQ(sum(hr), 12);
    BOOST_TEST_EQ(hr.axis(0), R(1, 2, 4, "1"));
    BOOST_TEST_EQ(hr.axis(1), R(1, -1, 2, "2"));
    BOOST_TEST_EQ(hr.at(-1, 0), 2); // underflow
    BOOST_TEST_EQ(hr.at(0, 0), 5);
    BOOST_TEST_EQ(hr.at(1, 0), 3); // overflow

    // test overload that accepts iterable and test option fusion
    std::vector<reduce_command> opts{{shrink(0, 2, 5), rebin(0, 2), rebin(1, 3)}};
    auto hr2 = reduce(h, opts);
    BOOST_TEST_EQ(hr2, hr);
    reduce_command opts2[3] = {rebin(1, 3), rebin(0, 2), shrink(0, 2, 5)};
    auto hr3 = reduce(h, opts2);
    BOOST_TEST_EQ(hr3, hr);

    // test positional args
    auto hr4 = reduce(h, shrink_and_rebin(2, 5, 2), rebin(3));
    BOOST_TEST_EQ(hr4, hr);
  }

  // crop and rebin
  {
    auto h = make_s(Tag(), std::vector<int>(), R(4, 1, 5), R(3, 1, 4));

    /*
      matrix layout:
      x ->
    y 1 0 1 0
    | 1 1 0 0
    v 0 2 1 3
    */
    h.at(0, 0) = 1;
    h.at(0, 1) = 1;
    h.at(1, 1) = 1;
    h.at(1, 2) = 2;
    h.at(2, 0) = 1;
    h.at(2, 2) = 1;
    h.at(3, 2) = 3;
    h.at(-1, -1) = 1; // underflow
    h.at(4, 3) = 1;   // overflow

    /*
      crop first and last column in x and y
      matrix layout after:
      x
    y 3 1
    */

    auto hr = reduce(h, crop(2, 4), crop_and_rebin(2, 4, 2));
    BOOST_TEST_EQ(hr.rank(), 2);
    BOOST_TEST_EQ(sum(hr), 4);
    BOOST_TEST_EQ(hr.axis(0), R(2, 2, 4));
    BOOST_TEST_EQ(hr.axis(1), R(1, 2, 4));
    BOOST_TEST_EQ(hr.at(0, 0), 3);
    BOOST_TEST_EQ(hr.at(1, 0), 1);

    // slice with crop mode
    auto hr2 = reduce(h, slice(1, 3, slice_mode::crop),
                      slice_and_rebin(1, 3, 2, slice_mode::crop));
    BOOST_TEST_EQ(hr, hr2);

    // explicit axis indices
    auto hr3 = reduce(h, crop_and_rebin(1, 2, 4, 2), crop(0, 2, 4));
    BOOST_TEST_EQ(hr, hr3);
    auto hr4 = reduce(h, slice_and_rebin(1, 1, 3, 2, slice_mode::crop),
                      slice(0, 1, 3, slice_mode::crop));
    BOOST_TEST_EQ(hr, hr4);
  }

  // one-sided crop
  {
    auto h = make_s(Tag(), std::vector<int>(), ID(1, 4));
    std::fill(h.begin(), h.end(), 1);
    // underflow: 1
    // index 0, x 1: 1
    // index 1, x 2: 1
    // index 2, x 3: 1
    // overflow: 1
    BOOST_TEST_EQ(sum(h), 5);
    BOOST_TEST_EQ(h.size(), 5);

    // keep underflow
    auto hr1 = reduce(h, crop(0, 3));
    BOOST_TEST_EQ(hr1, reduce(h, slice(-1, 2, slice_mode::crop)));
    BOOST_TEST_EQ(sum(hr1), 3);
    BOOST_TEST_EQ(hr1.size(), 4); // flow bins are not physically removed, only zeroed

    // remove underflow
    auto hr2 = reduce(h, crop(1, 3));
    BOOST_TEST_EQ(hr2, reduce(h, slice(0, 2, slice_mode::crop)));
    BOOST_TEST_EQ(sum(hr2), 2);
    BOOST_TEST_EQ(hr2.size(), 4); // flow bins are not physically removed, only zeroed

    // keep overflow
    auto hr3 = reduce(h, crop(2, 5));
    BOOST_TEST_EQ(hr3, reduce(h, slice(1, 4, slice_mode::crop)));
    BOOST_TEST_EQ(sum(hr3), 3);
    BOOST_TEST_EQ(hr3.size(), 4); // flow bins are not physically removed, only zeroed

    // remove overflow
    auto hr4 = reduce(h, crop(2, 4));
    BOOST_TEST_EQ(hr4, reduce(h, slice(1, 3, slice_mode::crop)));
    BOOST_TEST_EQ(sum(hr4), 2);
    BOOST_TEST_EQ(hr4.size(), 4); // flow bins are not physically removed, only zeroed
  }

  // one-sided crop and rebin with regular axis
  {
    auto h = make_s(Tag(), std::vector<int>(), R(4, 1, 5));
    std::fill(h.begin(), h.end(), 1);
    // underflow: 1
    // index 0, x [1, 2): 1
    // index 1, x [2, 3): 1
    // index 2, x [3, 4): 1
    // index 3, x [4, 5): 1
    // overflow: 1
    BOOST_TEST_EQ(sum(h), 6);
    BOOST_TEST_EQ(h.size(), 6);

    // keep underflow
    auto hr1 = reduce(h, crop_and_rebin(0, 5, 2));
    BOOST_TEST_EQ(sum(hr1), 5);
    BOOST_TEST_EQ(hr1.size(), 4); // flow bins are not physically removed, only zeroed
    auto hr2 = reduce(h, crop_and_rebin(0, 3, 2));
    BOOST_TEST_EQ(sum(hr2), 3);
    BOOST_TEST_EQ(hr2.size(), 3); // flow bins are not physically removed, only zeroed

    // remove underflow but keep overflow
    auto hr3 = reduce(h, crop_and_rebin(1, 6, 2));
    BOOST_TEST_EQ(sum(hr3), 5);
    BOOST_TEST_EQ(hr3.size(), 4); // flow bins are not physically removed, only zeroed

    // remove underflow and overflow
    auto hr4 = reduce(h, crop_and_rebin(1, 3, 2));
    BOOST_TEST_EQ(sum(hr4), 2);
    BOOST_TEST_EQ(hr4.size(), 3); // flow bins are not physically removed, only zeroed
  }

  // mixed axis types
  {
    R r(5, 0.0, 5.0);
    V v{{1., 2., 3.}};
    CI c{{1, 2, 3}};
    unreducible u;

    auto h = make(Tag(), r, v, c, u);
    auto hr = algorithm::reduce(h, shrink(0, 2, 4), slice(2, 1, 3));
    BOOST_TEST_EQ(hr.axis(0), (R{2, 2, 4}));
    BOOST_TEST_EQ(hr.axis(1), (V{{1., 2., 3.}}));
    BOOST_TEST_EQ(hr.axis(2), (CI{{2, 3}}));
    BOOST_TEST_EQ(hr.axis(3), u);
    BOOST_TEST_THROWS((void)algorithm::reduce(h, rebin(2, 2)), std::invalid_argument);

    auto hr2 = algorithm::reduce(h, shrink(0, 2, 4), pick(2, {2, 0}));
    BOOST_TEST_EQ(hr2.axis(0), (R{2, 2, 4}));
    BOOST_TEST_EQ(hr2.axis(1), (V{{1., 2., 3.}}));
    BOOST_TEST_EQ(hr2.axis(2), (CI{{3, 1}}));
    BOOST_TEST_EQ(hr2.axis(3), u);
  }

  // reduce on integer axis, rebin must fail
  {
    auto h = make(Tag(), axis::integer<>(1, 4));
    BOOST_TEST_THROWS((void)reduce(h, rebin(2)), std::invalid_argument);
    auto hr = reduce(h, shrink(2, 3));
    BOOST_TEST_EQ(hr.axis().size(), 1);
    BOOST_TEST_EQ(hr.axis().bin(0), 2);
    BOOST_TEST_EQ(hr.axis().bin(1), 3);
  }

  // reduce on circular axis, shrink must fail, also rebin with remainder
  {
    auto h = make(Tag(), axis::circular<>(4, 1, 4));
    BOOST_TEST_THROWS((void)reduce(h, shrink(0, 2)), std::invalid_argument);
    BOOST_TEST_THROWS((void)reduce(h, rebin(3)), std::invalid_argument);
    auto hr = reduce(h, rebin(2));
    BOOST_TEST_EQ(hr.axis().size(), 2);
    BOOST_TEST_EQ(hr.axis().bin(0).lower(), 1);
    BOOST_TEST_EQ(hr.axis().bin(1).upper(), 4);
  }

  // reduce on variable axis
  {
    auto h = make(Tag(), V({0, 1, 2, 3, 4, 5, 6}));
    auto hr = reduce(h, shrink_and_rebin(1, 5, 2));
    BOOST_TEST_EQ(hr.axis().size(), 2);
    BOOST_TEST_EQ(hr.axis().value(0), 1);
    BOOST_TEST_EQ(hr.axis().value(1), 3);
    BOOST_TEST_EQ(hr.axis().value(2), 5);
  }

  // reduce on axis with inverted range
  {
    auto h = make(Tag(), R(4, 2, -2));
    const auto& ax = h.axis();
    BOOST_TEST_EQ(ax.index(-0.999), 2);
    BOOST_TEST_EQ(ax.index(-1.0), 3);
    BOOST_TEST_EQ(ax.index(-1.5), 3);

    BOOST_TEST_EQ(reduce(h, shrink(3, -3)).axis(), R(4, 2, -2));
    BOOST_TEST_EQ(reduce(h, shrink(2, -2)).axis(), R(4, 2, -2));
    BOOST_TEST_EQ(reduce(h, shrink(1.999, -2)).axis(), R(4, 2, -2));
    BOOST_TEST_EQ(reduce(h, shrink(1.001, -2)).axis(), R(4, 2, -2));
    BOOST_TEST_EQ(reduce(h, shrink(1, -2)).axis(), R(3, 1, -2));
    BOOST_TEST_EQ(reduce(h, shrink(2, -1.999)).axis(), R(4, 2, -2));
    BOOST_TEST_EQ(reduce(h, shrink(2, -1.001)).axis(), R(4, 2, -2));
    BOOST_TEST_EQ(reduce(h, shrink(2, -1)).axis(), R(3, 2, -1));
  }

  // reduce on histogram with axis without flow bins, see GitHub issue #257
  {
    auto h = make(Tag(), axis::integer<int, use_default, axis::option::underflow_t>(0, 3),
                  axis::integer<int, use_default, axis::option::overflow_t>(0, 3));

    std::fill(h.begin(), h.end(), 1);

    /*
    Original histogram:
                x
         -1  0  1  2
       -------------
      0|  1  1  1  1
    x 1|  1  1  1  1
      2|  1  1  1  1
      3|  1  1  1  1

    Shrunk histogram:
         -1  0
       -------
      0|  2  1
      1|  4  2
    */

    auto hr = reduce(h, slice(0, 1, 2), slice(1, 1, 2));
    BOOST_TEST_EQ(hr.size(), 2 * 2);
    BOOST_TEST_EQ(hr.axis(0).size(), 1);
    BOOST_TEST_EQ(hr.axis(1).size(), 1);
    BOOST_TEST_EQ(hr.axis(0).bin(0), 1);
    BOOST_TEST_EQ(hr.axis(1).bin(0), 1);

    BOOST_TEST_EQ(hr.at(-1, 0), 2);
    BOOST_TEST_EQ(hr.at(0, 0), 1);
    BOOST_TEST_EQ(hr.at(-1, 1), 4);
    BOOST_TEST_EQ(hr.at(0, 1), 2);
  }

  // reduce on category axis: removed bins are added to overflow bin
  {
    auto h = make(Tag(), CI{{1, 2, 3}});
    std::fill(h.begin(), h.end(), 1);
    // original: [1: 1, 2: 1, 3: 1, overflow: 1]
    auto hr = reduce(h, slice(1, 2));
    // reduced: [2: 1, overflow: 3]
    BOOST_TEST_EQ(hr[0], 1);
    BOOST_TEST_EQ(hr[1], 3);
  }

  // pick on category axis: bins which are not picked are added to overflow bin
  {
    auto h = make(Tag(), CI{{1, 2, 3}});
    std::fill(h.begin(), h.end(), 1);
    // original: [1: 1, 2: 1, 3: 1, overflow: 1]

    // not allowed: pick index out of range
    BOOST_TEST_THROWS((void)reduce(h, pick({3})), std::invalid_argument);
    BOOST_TEST_THROWS((void)reduce(h, pick({-1})), std::invalid_argument);

    auto hr = reduce(h, pick({0, 2}));
    // reduced: [1: 1, 3: 1, overflow: 2]
    BOOST_TEST_EQ(hr.axis(), (CI{{1, 3}}));
    BOOST_TEST_EQ(hr[0], 1);
    BOOST_TEST_EQ(hr[1], 1);
    BOOST_TEST_EQ(hr[2], 2);
    BOOST_TEST_EQ(sum(hr), 4);

    // picked bins are returned in the order in which the indices are given
    auto hr2 = reduce(h, pick({2, 0}));
    BOOST_TEST_EQ(hr2.axis(), (CI{{3, 1}}));
    BOOST_TEST_EQ(hr2[0], 1);
    BOOST_TEST_EQ(hr2[1], 1);
    BOOST_TEST_EQ(hr2[2], 2);

    // test overload that accepts iterable
    std::vector<reduce_command> opts{{pick(0, {0, 2})}};
    auto hr3 = reduce(h, opts);
    BOOST_TEST_EQ(hr3, hr);

    // crop mode discards counts in unpicked bins and in the original overflow bin
    auto hr4 = reduce(h, pick({0, 2}, slice_mode::crop));
    BOOST_TEST_EQ(hr4.axis(), (CI{{1, 3}}));
    BOOST_TEST_EQ(hr4[0], 1);
    BOOST_TEST_EQ(hr4[1], 1);
    BOOST_TEST_EQ(hr4[2], 0);
    BOOST_TEST_EQ(sum(hr4), 2);
  }

  // pick on category axis without overflow bin: bins which are not picked are discarded
  {
    using CIN = axis::category<int, axis::empty_type, axis::option::none_t>;
    auto h = make(Tag(), CIN{{1, 2, 3}});
    std::fill(h.begin(), h.end(), 1);
    // original: [1: 1, 2: 1, 3: 1]
    auto hr = reduce(h, pick({1}));
    // reduced: [2: 1]
    BOOST_TEST_EQ(hr.axis(), (CIN{{2}}));
    BOOST_TEST_EQ(hr.size(), 1);
    BOOST_TEST_EQ(hr[0], 1);
    BOOST_TEST_EQ(sum(hr), 1);
  }

  // pick on category axis of 2d histogram: other axes are not affected
  {
    auto h = make_s(Tag(), std::vector<int>(), CI{{1, 2, 3}}, ID(0, 2));

    /*
      matrix layout:
            x (category) ->
    y       1  2  3  of
    |    0  1  2  3  6
    v    1  4  0  5  0
    */
    h.at(0, 0) = 1;
    h.at(1, 0) = 2;
    h.at(2, 0) = 3;
    h.at(3, 0) = 6; // overflow of category axis
    h.at(0, 1) = 4;
    h.at(2, 1) = 5;

    auto hr = reduce(h, pick(0, {2, 0}));
    BOOST_TEST_EQ(hr.rank(), 2);
    BOOST_TEST_EQ(sum(hr), 21);
    BOOST_TEST_EQ(hr.axis(0), (CI{{3, 1}}));
    BOOST_TEST_EQ(hr.axis(1), ID(0, 2));
    BOOST_TEST_EQ(hr.at(0, 0), 3);
    BOOST_TEST_EQ(hr.at(1, 0), 1);
    BOOST_TEST_EQ(hr.at(2, 0), 8); // not picked + original overflow
    BOOST_TEST_EQ(hr.at(0, 1), 5);
    BOOST_TEST_EQ(hr.at(1, 1), 4);
    BOOST_TEST_EQ(hr.at(2, 1), 0);
  }

  // large axes
  {
    auto h = make_s(Tag(), std::vector<int>(), R(300, 0, 300), ID(0, 300));
    for (auto&& x : indexed(h, coverage::all)) *x = x.index(0) + 1;
    auto hr = reduce(h, shrink_and_rebin(0, 10, 290, 10), slice(1, 100, 200));
    BOOST_TEST_EQ(hr.axis(0), R(28, 10, 290));
    BOOST_TEST_EQ(hr.axis(1), ID(100, 200));
    BOOST_TEST_EQ(sum(hr), sum(h));
    // bin k of axis 0 merges original bins 10k+10..10k+19 of weight (index + 1)
    for (int k = 0; k < 28; ++k) BOOST_TEST_EQ(hr.at(k, 0), 10 * (10 * k + 11) + 45);
    BOOST_TEST_EQ(hr.at(-1, 0), 10 * 1 + 45); // bins 0..9, original underflow is 0
    BOOST_TEST_EQ(hr.at(28, 0), 10 * 291 + 45 + 301); // bins 290..299 + original overflow
  }
}

// compare reduce with a cell-by-cell reference; crop[k] is true if axis k is cropped
template <class H>
void check_reduce(const H& h, const std::vector<reduce_command>& cmds,
                  std::array<bool, 3> crop) {
  const auto hr = reduce(h, cmds);
  auto ref = hr;
  ref.reset();
  for (auto&& x : indexed(h, coverage::all)) {
    std::array<int, 3> idx;
    bool keep = true;
    for (unsigned k = 0; k < 3; ++k) {
      const int j = x.index(k);
      const auto& a = hr.axis(k);
      // flow bins stay flow bins, other bins are found via their center
      idx[k] = j < 0                   ? -1
               : j >= h.axis(k).size() ? a.size()
                                       : a.index(h.axis(k).value(j + 0.5));
      const unsigned flow =
          idx[k] < 0 ? axis::option::underflow_t::value : axis::option::overflow_t::value;
      if ((idx[k] < 0 || idx[k] >= a.size()) && (crop[k] || !(a.options() & flow)))
        keep = false;
    }
    if (keep) ref.at(idx) += *x;
  }
  BOOST_TEST_EQ(hr, ref);
}

template <class Tag, class Storage>
void run_reference_tests() {
  using R = axis::regular<double>;
  using RN =
      axis::regular<double, boost::use_default, boost::use_default, axis::option::none_t>;
  using V = axis::variable<double, axis::empty_type>;

  auto h = make_s(Tag(), Storage(), R(7, 0, 7), RN(4, 0, 4), V({0, 1, 2, 3, 4, 5}));
  int n = 0;
  for (auto&& x : indexed(h, coverage::all)) *x = ++n;

  check_reduce(h, {}, {{false, false, false}});
  check_reduce(h, {rebin(0, 2)}, {{false, false, false}});
  check_reduce(h, {shrink(0, 2, 5), rebin(2, 2)}, {{false, false, false}});
  check_reduce(h, {crop(0, 1, 6), slice(1, 1, 3)}, {{true, false, false}});
  check_reduce(h, {slice_and_rebin(0, 1, 6, 2), crop(2, 1, 4)}, {{false, false, true}});
  check_reduce(h, {shrink_and_rebin(2, 1, 5, 3), rebin(1, 2), shrink(0, 3, 4)},
               {{false, false, false}});
  check_reduce(h, {rebin(0, 3), rebin(1, 3), rebin(2, 2)}, {{false, false, false}});
}

int main() {
  run_tests<static_tag>();
  run_tests<dynamic_tag>();

  // arithmetic cells and cells behind a proxy reference use different loops
  run_reference_tests<static_tag, std::vector<int>>();
  run_reference_tests<dynamic_tag, std::vector<int>>();
  run_reference_tests<static_tag, unlimited_storage<>>();
  run_reference_tests<dynamic_tag, unlimited_storage<>>();

  // zero-dimensional histogram
  {
    auto h = make_histogram(std::vector<axis::regular<>>());
    BOOST_TEST_EQ(h.rank(), 0);
    unsafe_access::storage(h)[0] = 3;
    auto hr = reduce(h, std::vector<reduce_command>());
    BOOST_TEST_EQ(hr.rank(), 0);
    BOOST_TEST_EQ(unsafe_access::storage(hr)[0], 3);
  }

  return boost::report_errors();
}

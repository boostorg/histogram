// Copyright 2015-2018 Hans Dembinski
//
// Distributed under the Boost Software License, Version 1.0.
// (See accompanying file LICENSE_1_0.txt
// or copy at http://www.boost.org/LICENSE_1_0.txt)

#ifndef BOOST_HISTOGRAM_ALGORITHM_PROJECT_HPP
#define BOOST_HISTOGRAM_ALGORITHM_PROJECT_HPP

#include <algorithm>
#include <array>
#include <boost/histogram/axis/variant.hpp>
#include <boost/histogram/detail/detect.hpp>
#include <boost/histogram/detail/make_default.hpp>
#include <boost/histogram/detail/static_if.hpp>
#include <boost/histogram/histogram.hpp>
#include <boost/histogram/indexed.hpp>
#include <boost/histogram/unsafe_access.hpp>
#include <boost/mp11/list.hpp>
#include <boost/mp11/set.hpp>
#include <boost/mp11/utility.hpp>
#include <boost/throw_exception.hpp>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace boost {
namespace histogram {
namespace detail {

// index ranges for indexed(); coverage applies to the removed axes only
template <class H, class Kept>
auto make_project_ranges(const H& h, coverage cov, const Kept& kept) {
  auto ranges =
      make_stack_buffer<std::array<axis::index_type, 2>>(unsafe_access::axes(h));
  h.for_each_axis([&, d = 0u](const auto& a) mutable {
    // indexed() reduces a range that is too wide
    const axis::index_type flow = cov == coverage::all || kept[d] ? 1 : 0;
    ranges[d++] = {{-flow, static_cast<axis::index_type>(a.size()) + flow}};
  });
  return ranges;
}

} // namespace detail

namespace algorithm {

/**
  Returns a lower-dimensional histogram, summing over removed axes.

  Arguments are the source histogram and compile-time numbers, the remaining indices of
  the axes. Returns a new histogram which only contains the subset of axes. The source
  histogram is summed over the removed axes.

  The coverage argument selects the cells that are summed. With coverage::inner, the
  underflow and overflow bins of the removed axes are skipped. The bins of the remaining
  axes are always kept, including their underflow and overflow bins.
*/
template <class A, class S, unsigned N, typename... Ns>
auto project(const histogram<A, S>& h, coverage cov, std::integral_constant<unsigned, N>,
             Ns...) {
  using LN = mp11::mp_list<std::integral_constant<unsigned, N>, Ns...>;
  static_assert(mp11::mp_is_set<LN>::value, "indices must be unique");

  const auto& old_axes = unsafe_access::axes(h);
  auto axes = detail::static_if<detail::is_tuple<A>>(
      [&](const auto& old_axes) {
        return std::make_tuple(std::get<N>(old_axes), std::get<Ns::value>(old_axes)...);
      },
      [&](const auto& old_axes) {
        return std::decay_t<decltype(old_axes)>({old_axes[N], old_axes[Ns::value]...});
      },
      old_axes);

  const auto& old_storage = unsafe_access::storage(h);
  using A2 = decltype(axes);
  auto result = histogram<A2, S>(std::move(axes), detail::make_default(old_storage));
  auto idx = detail::make_stack_buffer<int>(unsafe_access::axes(result));
  auto kept = detail::make_stack_buffer(old_axes, false);
  mp11::mp_for_each<LN>([&kept](auto J) { kept[J] = true; });
  for (auto&& x : indexed(h, detail::make_project_ranges(h, cov, kept))) {
    auto i = idx.begin();
    mp11::mp_for_each<LN>([&i, &x](auto J) { *i++ = x.index(J); });
    result.at(idx) += *x;
  }
  return result;
}

/**
  Returns a lower-dimensional histogram, summing over removed axes.

  This overload uses coverage::all by default.
*/
template <class A, class S, unsigned N, typename... Ns>
auto project(const histogram<A, S>& h, std::integral_constant<unsigned, N> n, Ns... ns) {
  return project(h, coverage::all, n, ns...);
}

/**
  Returns a lower-dimensional histogram, summing over removed axes.

  This version accepts a source histogram and an iterable range containing the remaining
  indices. See the overload above for the meaning of the coverage argument.
*/
template <class A, class S, class Iterable, class = detail::requires_iterable<Iterable>>
auto project(const histogram<A, S>& h, coverage cov, const Iterable& c) {
  using namespace boost::mp11;
  const auto& old_axes = unsafe_access::axes(h);

  // The input range may be single-pass. Save its order once, not once per bin.
  auto order = detail::make_stack_buffer<unsigned>(old_axes);
  auto seen = detail::make_stack_buffer(old_axes, false);
  unsigned rank = 0;
  for (auto d : c) {
    if (static_cast<unsigned>(d) >= h.rank())
      BOOST_THROW_EXCEPTION(std::invalid_argument("invalid axis index"));
    if (seen[d]) BOOST_THROW_EXCEPTION(std::invalid_argument("indices are not unique"));
    seen[d] = true;
    order[rank++] = static_cast<unsigned>(d);
  }

  // axes is always std::vector<...>, even if A is tuple
  auto axes = detail::make_empty_dynamic_axes(old_axes);
  axes.reserve(rank);
  for (unsigned i = 0; i < rank; ++i)
    axis::visit([&axes](const auto& a) { axes.emplace_back(a); },
                detail::axis_get(old_axes, order[i]));

  const auto& old_storage = unsafe_access::storage(h);
  auto result =
      histogram<decltype(axes), S>(std::move(axes), detail::make_default(old_storage));
  auto idx = detail::make_stack_buffer<int>(unsafe_access::axes(result));
  for (auto&& x : indexed(h, detail::make_project_ranges(h, cov, seen))) {
    for (unsigned i = 0; i < rank; ++i) idx[i] = x.index(order[i]);
    result.at(idx) += *x;
  }

  return result;
}

/**
  Returns a lower-dimensional histogram, summing over removed axes.

  This overload uses coverage::all by default.
*/
template <class A, class S, class Iterable, class = detail::requires_iterable<Iterable>>
auto project(const histogram<A, S>& h, const Iterable& c) {
  return project(h, coverage::all, c);
}

} // namespace algorithm
} // namespace histogram
} // namespace boost

#endif

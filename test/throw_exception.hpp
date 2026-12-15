// Copyright 2026 Hans Dembinski
//
// Distributed under the Boost Software License, Version 1.0.
// (See accompanying file LICENSE_1_0.txt
// or copy at http://www.boost.org/LICENSE_1_0.txt)

#include <boost/core/lightweight_test.hpp>

#ifndef BOOST_NO_EXCEPTIONS

#define BOOST_TEST_THROWS_MSG(expr, type, msg)                                         \
  do {                                                                                 \
    try {                                                                              \
      expr;                                                                            \
      BOOST_ERROR(#expr " did not throw " #type);                                      \
    } catch (const type& ex) {                                                         \
      BOOST_TEST_CSTR_EQ(ex.what(), msg);                                              \
    } catch (...) {                                                                    \
      BOOST_ERROR(#expr " threw an exception other than " #type);                      \
    }                                                                                  \
  } while (false)

#else

#define BOOST_TEST_THROWS_MSG(expr, type, msg) ((void)0)

#include <boost/assert/source_location.hpp>
#include <cstdlib> // std::abort
#include <exception>
#include <iostream>

namespace boost {

// dummy implementation for user-defined function from boost/throw_exception.hpp
inline void throw_exception(std::exception const& e, boost::source_location const& l) {
  std::cerr << l.file_name() << ":" << l.line() << ":" << l.column() << ": exception in '"
            << l.function_name() << " \"" << e.what() << "\"" << std::endl;
  std::abort();
}

} // namespace boost

#endif

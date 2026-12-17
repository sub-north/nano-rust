// The verifier's header for designed C++ files (plain C++11). A designed file includes it, includes the
// project's public headers, and only registers what the verifier's runner (nanolize_runner.cpp) is to run.
// It defines no main and starts nothing itself.
//
// A test file (test_<name>.cpp) states behaviour a user relies on:
//
//     NANOLIZE_TEST(sum_of_two) { NANOLIZE_CHECK(add(2, 3) == 5); }
//
//   Each case runs in a process of its own. It passes when every check held and the case returned.
//   NANOLIZE_CHECK(condition) ends the case where the condition is false. NANOLIZE_THROWS(expression) is true
//   where evaluating the expression throws.
//
// A scenario file (scenario_<name>.cpp) only gives inputs: what a case prints and the text it returns are
// recorded on the original and compared on a candidate. It asserts nothing.
//
//     NANOLIZE_SCENARIO(empty_input) { return describe(parse("")); }      // returns a std::string
//
// A benchmark file (bench_<name>.cpp) only runs workloads; it asserts nothing, and what it prints is dropped.
//
//     NANOLIZE_SETUP(sort_1e6) { return fresh_numbers(); }   // optional: before every call, outside the timed part
//     NANOLIZE_BENCH(sort_1e6) { sort_them(data); }          // `data` is what the setup returned, else a null pointer
//
// A C project's designed files are C++ files too: include its headers inside extern "C" { } where they do not
// say so themselves.
#ifndef NANOLIZE_H
#define NANOLIZE_H

#include <string>

// The file a case is reported under: the verifier names it when it compiles the file.
#ifndef NANOLIZE_FILE
#define NANOLIZE_FILE __FILE__
#endif

namespace nanolize {

struct entry {
    const char *kind;  // "test", "scenario", "benchmark" or "setup"
    const char *name;
    const char *file;
    int line;
    void (*test)();
    std::string (*scenario)();
    void (*benchmark)(void *);
    void *(*setup)();
    entry *next;
};

// Both are the runner's.
void add(entry *item);
void failed(const char *expression, const char *file, int line);

// What a registration and a check call: the runner's two functions by their addresses, each read where it is
// called. A header of a project that a designed file includes may give a function of one of those names a
// body of its own (an inline one: the compiler takes it for every call by name in the file, and the linker,
// which keeps the runner's, says nothing). A call through an address that is read at run time is none by
// name: the address is the one the linker keeps, the runner's. A second definition of one of the two
// addresses is a compile error at the file that makes it.
__attribute__((unused)) static void (*const volatile add_at)(entry *) = &add;
__attribute__((unused)) static void (*const volatile failed_at)(const char *, const char *, int) = &failed;

struct registration {
    explicit registration(entry *item) { add_at(item); }
};

}  // namespace nanolize

#define NANOLIZE_TEST(NAME)                                                                                  \
    static void nanolize_test_##NAME();                                                                      \
    static ::nanolize::entry nanolize_entry_test_##NAME = {"test", #NAME, NANOLIZE_FILE, __LINE__,           \
                                                           nanolize_test_##NAME, 0, 0, 0, 0};                \
    static ::nanolize::registration nanolize_registration_test_##NAME(&nanolize_entry_test_##NAME);          \
    static void nanolize_test_##NAME()

#define NANOLIZE_CHECK(CONDITION)                                                                            \
    do {                                                                                                     \
        if (!(CONDITION)) ::nanolize::failed_at(#CONDITION, __FILE__, __LINE__);                             \
    } while (0)

#define NANOLIZE_THROWS(EXPRESSION)                                                                          \
    ([&]() -> bool {                                                                                         \
        try {                                                                                                \
            (void) (EXPRESSION);                                                                             \
        } catch (...) {                                                                                      \
            return true;                                                                                     \
        }                                                                                                    \
        return false;                                                                                        \
    }())

#define NANOLIZE_SCENARIO(NAME)                                                                              \
    static std::string nanolize_scenario_##NAME();                                                           \
    static ::nanolize::entry nanolize_entry_scenario_##NAME = {"scenario", #NAME, NANOLIZE_FILE, __LINE__,   \
                                                               0, nanolize_scenario_##NAME, 0, 0, 0};        \
    static ::nanolize::registration nanolize_registration_scenario_##NAME(&nanolize_entry_scenario_##NAME);  \
    static std::string nanolize_scenario_##NAME()

#define NANOLIZE_BENCH(NAME)                                                                                 \
    static void nanolize_bench_##NAME(void *data);                                                           \
    static ::nanolize::entry nanolize_entry_bench_##NAME = {"benchmark", #NAME, NANOLIZE_FILE, __LINE__,     \
                                                            0, 0, nanolize_bench_##NAME, 0, 0};              \
    static ::nanolize::registration nanolize_registration_bench_##NAME(&nanolize_entry_bench_##NAME);        \
    static void nanolize_bench_##NAME(void *data)

#define NANOLIZE_SETUP(NAME)                                                                                 \
    static void *nanolize_setup_##NAME();                                                                    \
    static ::nanolize::entry nanolize_entry_setup_##NAME = {"setup", #NAME, NANOLIZE_FILE, __LINE__,         \
                                                            0, 0, 0, nanolize_setup_##NAME, 0};              \
    static ::nanolize::registration nanolize_registration_setup_##NAME(&nanolize_entry_setup_##NAME);        \
    static void *nanolize_setup_##NAME()

#endif  // NANOLIZE_H

// The verifier's runner of designed C++ files (see nanolize.h for what such a file holds).
//
//   <program> --report <path> [--only a,b] [--case name] [--case-seconds S]
//             [--calls {"bench_a": 30}] [--sample-seconds S] [--max-call-seconds S]
//   <program> --list                                  what the program registered: kind, file, name (a line each)
//
// The verifier compiles this file with the designed files of one kind into one program (NANOLIZE_KIND names the
// kind), so it is no file of the tree it is built against and the code under test cannot change it. It runs in
// the same program as that code, like a test runner: what it writes is evidence, not proof.
//
// Every case runs in a process of its own (fork), so a case that crashes, exits or enters knocked-out code
// ends itself alone, and what the library runs while the program is loaded (static initialisers) runs once,
// as written, before any case. A case's process dies with the runner (where the system can be told so: Linux),
// and what a case left running is ended when the case has ended or its time is over. The report is written
// about once a second while cases run and when the last has ended, so that a run that is stopped leaves what
// it reached. --only names the cases to run (an empty list: none); without it every case runs. A text a case
// printed, returned or raised is written as UTF-8, a byte that is none as \xNN, the path of the working
// directory (the tree) as <root> and the case's own directory as <tmp>.
//
//   benchmark: the report of benchmark_runner.py, field for field. For every function, in the order of the
//     file: one call that is not timed, then `calls` timed calls (the number the verifier names, else so many
//     that they take about --sample-seconds together, between MIN_CALLS and MAX_CALLS), and two times of each
//     call: the seconds that passed (a steady clock) and the processor time the process used meanwhile. What
//     NANOLIZE_SETUP builds before a call is in neither. What the workload prints is dropped. With
//     --max-call-seconds, a function whose first two calls both take longer is not timed (too_slow).
//   test: a JUnit file, one testcase a case: classname is the designed file, name is test_<name>. A case passes
//     when it returned; it fails when a check did not hold, when it threw, exited, was ended by a signal, took
//     longer than --case-seconds or entered knocked-out code.
//   scenario: the report of scenario_runner.py: for every case what it printed and the text it returned, or how
//     it ended instead ("raised": type "exception", "exit", "signal" or "timeout"). As there, the address of a
//     default representation (" at 0x7f...") is written 0x..., and a text longer than MAX_KEPT characters is
//     kept by its start, its length and its digest: the length and the digest are of the whole text, however
//     long it is (it is read as a stream and never held whole). (A moment of the run that a case printed is
//     masked by whoever reads the report: nanolize.compiled.finish.)
//   Exit status: 0 when everything ran (a test: every case passed; a benchmark: no function failed), 1
//   otherwise, 2 where the runner itself could not work (no report, no temporary file or directory).
//
// The knockout of a leaf changes no source: its own files are compiled with -finstrument-functions, so every
// function of them calls __cyg_profile_func_enter when it is entered. The hook below ends the process with
// status 86 when that happens while a case runs; it is armed from the start of a case to its end only.
// NANOLIZE_TMP names a directory of the case's own, removed when the case has ended.
//
// What a case's process tells the runner, and what the runner takes of it. The code under test runs in the
// case's process and, before any case, in the runner's own. So:
// - A case's process tells how the case ended through a pipe on a descriptor that is none of the first sixty,
//   and what it tells starts with a word the runner made for that case alone from the system's random bytes
//   before the fork. It is written nowhere but in the two processes. What comes without it is no record: a
//   function that writes "returned" to every descriptor and leaves has ended the case, and the case did not
//   return.
// - The runner reads what a record holds and writes the report itself. A benchmark's record is numbers: the
//   number of calls must be the one the verifier named (else one the runner would fix), the two lists hold that
//   many numbers, every number is finite and not negative; anything else is no record. No text of a case's
//   process goes into a report but as a text, bounded and written by the runner.
// - The runner leaves with _exit after its last report was written: no exit function and no destructor of the
//   tree runs in the runner's process after it.
// What stays, as for a test runner of any language: the code under test shares the runner's memory. Code that
// reads the word out of the process's memory can tell a record of its own in the right form, and code that runs
// while the program is loaded can change the runner itself. That takes a program written against this runner;
// it is a stated limit, and the job reads a candidate's source for a reach to the verifier's names.
#include "nanolize.h"

#include <cctype>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <exception>
#include <string>
#include <typeinfo>
#include <vector>

#include <fcntl.h>
#include <ftw.h>
#include <limits.h>
#include <stdint.h>
#include <poll.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#if defined(__linux__)
#include <sys/prctl.h>
#endif

#if defined(__GNUG__)
#include <cxxabi.h>
#endif

#if defined(__cpp_exceptions) || defined(__EXCEPTIONS)
#define NANOLIZE_EXCEPTIONS 1
#else
#define NANOLIZE_EXCEPTIONS 0
#endif

namespace {

const int KNOCKED = 86;          // the status of a case that entered knocked-out code
const int MIN_CALLS = 5;         // timed calls of a function in one run, at least: a median needs them
const double LONG = 0.5;         // seconds: a call that takes longer is a long one
const int LONG_CALLS = 3;        // timed calls of a long call, at least
const int TRIES = 3;             // calls from which the number of calls is fixed; one for a long call
const int MAX_CALLS = 1000;      // and at most, however short one call is
const size_t MAX_KEPT = 16 * 1024;         // characters kept of one text of a scenario (scenario_runner.MAX_TEXT)
const size_t MAX_SAID = 8u * 1024 * 1024;  // bytes kept of what a case's process tells this one
const size_t MAX_TYPE = 200;               // bytes kept of the type a case's process names (an exception's)
const size_t MAX_MESSAGE = 4000;           // bytes of a failed test's message
const int FIRST_DESCRIPTORS = 60;          // the pipe of a case is none of these
const double WRITE_EVERY = 1.0;            // seconds between two writes of the report while cases run

nanolize::entry *first_entry = 0;
nanolize::entry *last_entry = 0;
volatile sig_atomic_t armed = 0;
int tell_fd = -1;      // in a case's process: where it tells the runner how the case ended
int returned_fd = -1;  // in a scenario case's process: where the text the case returned is written
std::string tell_token;  // the word of the case that runs: in front of what its process tells, and nowhere else

struct options {
    std::string kind, report, only, single, calls, root;
    double sample_seconds, max_call_seconds, case_seconds;
    bool list, only_given;
    options() : sample_seconds(0.2), max_call_seconds(-1), case_seconds(0), list(false), only_given(false) {}
};

// The runner's way out: what it printed is written, and nothing of the tree runs after it (no exit function, no
// destructor of an object the tree made while the program was loaded).
void leave(int status) {
    fflush(0);
    _exit(status);
}

double wall_seconds() {
    timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return now.tv_sec + now.tv_nsec / 1e9;
}

double processor_seconds() {
    timespec now;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &now);
    return now.tv_sec + now.tv_nsec / 1e9;
}

bool write_all(int fd, const char *data, size_t size) {
    while (size > 0) {
        ssize_t done = write(fd, data, size);
        if (done < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        data += done;
        size -= (size_t) done;
    }
    return true;
}

// A word nobody can guess, for one case: 32 hexadecimal digits of the system's random bytes.
std::string fresh_token() {
    unsigned char bytes[16];
    size_t got = 0;
    int fd = open("/dev/urandom", O_RDONLY | O_CLOEXEC);
    while (fd >= 0 && got < sizeof bytes) {
        ssize_t more = read(fd, bytes + got, sizeof bytes - got);
        if (more > 0)
            got += (size_t) more;
        else if (more == 0 || errno != EINTR)
            break;
    }
    if (fd >= 0) close(fd);
    if (got < sizeof bytes) {
        // A system without that device: the clocks and the process's number, which is less than a secret.
        timespec now;
        clock_gettime(CLOCK_REALTIME, &now);
        uint64_t mixed = (uint64_t) now.tv_nsec * 6364136223846793005ULL + (uint64_t) now.tv_sec + (uint64_t) getpid();
        for (; got < sizeof bytes; got++) {
            mixed = mixed * 6364136223846793005ULL + 1442695040888963407ULL;
            bytes[got] = (unsigned char) (mixed >> 56);
        }
    }
    std::string token;
    char two[4];
    for (size_t index = 0; index < sizeof bytes; index++) {
        snprintf(two, sizeof two, "%02x", (unsigned) bytes[index]);
        token += two;
    }
    return token;
}

// What a case's process tells the runner: the case's word, then how it ended, a type and a text, each on a line
// of its own except the text, which is the rest.
void tell(const char *word, const std::string &type, const std::string &text) {
    if (tell_fd < 0) return;
    std::string all = tell_token + "\n" + word + "\n" + type + "\n" + text;
    write_all(tell_fd, all.data(), all.size());
}

// How many bytes of `data` at `index` are one character of UTF-8, or 0 where they are none.
size_t character(const char *data, size_t size, size_t index) {
    unsigned char lead = (unsigned char) data[index];
    size_t length = lead < 0x80 ? 1 : lead >= 0xc2 && lead < 0xe0 ? 2 : lead >= 0xe0 && lead < 0xf0 ? 3 :
                    lead >= 0xf0 && lead < 0xf5 ? 4 : 0;
    if (length == 0 || index + length > size) return 0;
    for (size_t more = 1; more < length; more++)
        if (((unsigned char) data[index + more] & 0xc0) != 0x80) return 0;
    unsigned char second = length > 1 ? (unsigned char) data[index + 1] : 0;
    if ((lead == 0xe0 && second < 0xa0) || (lead == 0xed && second > 0x9f) || (lead == 0xf0 && second < 0x90) ||
        (lead == 0xf4 && second > 0x8f))
        return 0;  // an overlong form, a surrogate, beyond the last code point
    return length;
}

// `data` as text: UTF-8 as it is, a byte that is none as \xNN (four characters).
std::string decoded(const std::string &data) {
    std::string out;
    char escaped[8];
    for (size_t index = 0; index < data.size();) {
        size_t length = character(data.data(), data.size(), index);
        if (length == 0) {
            snprintf(escaped, sizeof escaped, "\\x%02x", (unsigned) (unsigned char) data[index]);
            out += escaped;
            index++;
        } else {
            out.append(data, index, length);
            index += length;
        }
    }
    return out;
}

// The text `text` (UTF-8) as the content of a JSON string (`json`) or of XML.
void put_content(std::string &out, const std::string &text, bool json) {
    char escaped[12];
    for (size_t index = 0; index < text.size(); index++) {
        unsigned char byte = (unsigned char) text[index];
        if (!json && byte == 0xef && index + 2 < text.size() && (unsigned char) text[index + 1] == 0xbf &&
            ((unsigned char) text[index + 2] | 1) == 0xbf) {
            // U+FFFE and U+FFFF are UTF-8 and no character of XML: a file that held one could not be read at all.
            out += (unsigned char) text[index + 2] == 0xbe ? "\\ufffe" : "\\uffff";
            index += 2;
        } else if (json && (byte == '"' || byte == '\\')) {
            out += '\\';
            out += (char) byte;
        } else if (json && (byte < 0x20 || byte == 0x7f)) {
            snprintf(escaped, sizeof escaped, "\\u%04x", (unsigned) byte);
            out += escaped;
        } else if (!json && byte == '&') {
            out += "&amp;";
        } else if (!json && byte == '<') {
            out += "&lt;";
        } else if (!json && byte == '>') {
            out += "&gt;";
        } else if (!json && byte == '"') {
            out += "&quot;";
        } else if (!json && (byte == '\n' || byte == '\r' || byte == '\t')) {
            snprintf(escaped, sizeof escaped, "&#%u;", (unsigned) byte);
            out += escaped;
        } else if (!json && (byte < 0x20 || byte == 0x7f)) {
            snprintf(escaped, sizeof escaped, "\\x%02x", (unsigned) byte);  // XML has no form for it
            out += escaped;
        } else {
            out += (char) byte;
        }
    }
}

void put_text(std::string &out, const std::string &text) {
    out += '"';
    put_content(out, decoded(text), true);
    out += '"';
}

void put_attribute(std::string &out, const char *name, const std::string &text) {
    out += std::string(" ") + name + "=\"";
    put_content(out, decoded(text), false);
    out += '"';
}

// SHA-256 of what it is fed, piece by piece (FIPS 180-4).
class digest {
public:
    digest() : size_(0), filled_(0) {
        static const uint32_t start[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                                          0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
        memcpy(state_, start, sizeof state_);
    }

    void feed(const char *data, size_t size) {
        size_ += size;
        while (size > 0) {
            size_t take = sizeof block_ - filled_ < size ? sizeof block_ - filled_ : size;
            memcpy(block_ + filled_, data, take);
            filled_ += take;
            data += take;
            size -= take;
            if (filled_ == sizeof block_) {
                compress();
                filled_ = 0;
            }
        }
    }

    // The digest in hexadecimal; nothing is fed after it.
    std::string hex() {
        uint64_t bits = size_ * 8;
        unsigned char padding[72];
        size_t length = 0;
        padding[length++] = 0x80;
        while ((filled_ + length) % 64 != 56) padding[length++] = 0;
        for (int shift = 56; shift >= 0; shift -= 8) padding[length++] = (unsigned char) ((bits >> shift) & 0xff);
        feed((const char *) padding, length);
        std::string text;
        char two[4];
        for (int index = 0; index < 8; index++)
            for (int shift = 24; shift >= 0; shift -= 8) {
                snprintf(two, sizeof two, "%02x", (unsigned) ((state_[index] >> shift) & 0xff));
                text += two;
            }
        return text;
    }

private:
    void compress() {
        static const uint32_t K[64] = {
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98,
            0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
            0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8,
            0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
            0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819,
            0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
            0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
            0xc67178f2};
        uint32_t w[64];
        for (int index = 0; index < 16; index++) {
            const unsigned char *at = block_ + 4 * index;
            w[index] = ((uint32_t) at[0] << 24) | ((uint32_t) at[1] << 16) | ((uint32_t) at[2] << 8) | (uint32_t) at[3];
        }
#define NANOLIZE_ROTATE(VALUE, BITS) (((VALUE) >> (BITS)) | ((VALUE) << (32 - (BITS))))
        for (int index = 16; index < 64; index++) {
            uint32_t low = NANOLIZE_ROTATE(w[index - 15], 7) ^ NANOLIZE_ROTATE(w[index - 15], 18) ^ (w[index - 15] >> 3);
            uint32_t high = NANOLIZE_ROTATE(w[index - 2], 17) ^ NANOLIZE_ROTATE(w[index - 2], 19) ^ (w[index - 2] >> 10);
            w[index] = w[index - 16] + low + w[index - 7] + high;
        }
        uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
        uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
        for (int index = 0; index < 64; index++) {
            uint32_t one = h + (NANOLIZE_ROTATE(e, 6) ^ NANOLIZE_ROTATE(e, 11) ^ NANOLIZE_ROTATE(e, 25)) + ((e & f) ^ (~e & g)) +
                           K[index] + w[index];
            uint32_t two = (NANOLIZE_ROTATE(a, 2) ^ NANOLIZE_ROTATE(a, 13) ^ NANOLIZE_ROTATE(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
            h = g, g = f, f = e, e = d + one, d = c, c = b, b = a, a = one + two;
        }
#undef NANOLIZE_ROTATE
        state_[0] += a, state_[1] += b, state_[2] += c, state_[3] += d;
        state_[4] += e, state_[5] += f, state_[6] += g, state_[7] += h;
    }

    uint32_t state_[8];
    uint64_t size_;
    unsigned char block_[64];
    size_t filled_;
};

// A text of a scenario goes through these in pieces, so that a text of any length is recorded by the length
// and the digest of the whole of it and is never held whole: each takes bytes, changes what it is for, and
// hands on what can no longer change (what could still be the start of something it looks for, it keeps).
struct stage {
    virtual void feed(const char *data, size_t size) = 0;
    virtual void finish() = 0;
    virtual ~stage() {}
};

// The end: the first MAX_KEPT characters, the number of characters and the digest of everything.
struct kept_text : stage {
    std::string start;
    size_t characters;
    bool cut;
    digest whole;

    kept_text() : characters(0), cut(false) {}

    void feed(const char *data, size_t size) {
        whole.feed(data, size);
        for (size_t index = 0; index < size; index++) {
            if (((unsigned char) data[index] & 0xc0) != 0x80 && characters++ == MAX_KEPT) cut = true;
            if (!cut) start += data[index];
        }
    }

    void finish() {}
};

// The address of a default representation masked: after " at ", 0x and six hexadecimal digits at least become
// 0x... (a shorter number there is one the code wrote, and stays).
struct unaddress : stage {
    stage *next;
    size_t matched;      // how much of " at 0x" the last bytes are, not handed on yet
    std::string digits;  // after " at 0x": the digits seen, as long as they are fewer than six
    int state;           // 0: looking for " at 0x"; 1: counting the digits after it; 2: passing over the rest of them
    std::string out;

    explicit unaddress(stage *following) : next(following), matched(0), state(0) {}

    void feed(const char *data, size_t size) {
        static const char pattern[] = " at 0x";
        // Of the pattern's starts, only the one after " at " is also its beginning (the blank).
        static const size_t again[6] = {0, 0, 0, 0, 1, 0};
        out.clear();
        for (size_t index = 0; index < size; index++) {
            char byte = data[index];
            if (state == 2) {
                if (isxdigit((unsigned char) byte)) continue;
                state = 0;
            } else if (state == 1) {
                if (isxdigit((unsigned char) byte)) {
                    digits += byte;
                    if (digits.size() == 6) {
                        out += "...";
                        digits.clear();
                        state = 2;
                    }
                    continue;
                }
                out += digits;
                digits.clear();
                state = 0;
            }
            while (matched > 0 && byte != pattern[matched]) {
                out.append(pattern, matched - again[matched]);
                matched = again[matched];
            }
            if (byte == pattern[matched]) {
                if (++matched == 6) {
                    out.append(pattern, 6);
                    matched = 0;
                    state = 1;
                }
            } else {
                out += byte;
            }
        }
        if (!out.empty()) next->feed(out.data(), out.size());
    }

    void finish() {
        static const char pattern[] = " at 0x";
        out.assign(pattern, matched);
        out += digits;
        if (!out.empty()) next->feed(out.data(), out.size());
        next->finish();
    }
};

// Bytes as text: UTF-8 as it is, a byte that is none as \xNN (four characters).
struct decode : stage {
    stage *next;
    std::string carry;  // the start of a character whose end has not come yet

    explicit decode(stage *following) : next(following) {}

    void take(bool last) {
        std::string out;
        char escaped[8];
        size_t index = 0;
        while (index < carry.size()) {
            unsigned char lead = (unsigned char) carry[index];
            size_t wanted = lead < 0x80 ? 1 : lead >= 0xc2 && lead < 0xe0 ? 2 : lead >= 0xe0 && lead < 0xf0 ? 3 :
                            lead >= 0xf0 && lead < 0xf5 ? 4 : 0;
            if (!last && wanted > 1 && index + wanted > carry.size()) {
                // Whether these bytes start a character is known when the next piece is there, unless one of
                // them already says that they do not.
                bool possible = true;
                for (size_t more = index + 1; more < carry.size(); more++)
                    possible = possible && ((unsigned char) carry[more] & 0xc0) == 0x80;
                if (possible) break;
            }
            size_t length = character(carry.data(), carry.size(), index);
            if (length == 0) {
                snprintf(escaped, sizeof escaped, "\\x%02x", (unsigned) lead);
                out += escaped;
                index++;
            } else {
                out.append(carry, index, length);
                index += length;
            }
        }
        carry.erase(0, index);
        if (!out.empty()) next->feed(out.data(), out.size());
    }

    void feed(const char *data, size_t size) {
        carry.append(data, size);
        take(false);
    }

    void finish() {
        take(true);
        next->finish();
    }
};

// Every `path` written as `name` (a path of fewer than two bytes is none).
struct rename_path : stage {
    stage *next;
    std::string path, name, carry;

    rename_path(const std::string &from, const char *to, stage *following) : next(following), path(from), name(to) {}

    void take(bool last) {
        std::string out;
        size_t index = 0;
        if (path.size() >= 2) {
            for (size_t at = carry.find(path); at != std::string::npos; at = carry.find(path, index)) {
                out.append(carry, index, at - index);
                out += name;
                index = at + path.size();
            }
        }
        // What is left may end with the start of the path: so much is kept for the next piece.
        size_t keep = last || path.size() < 2 ? 0 : path.size() - 1;
        size_t rest = carry.size() - index;
        size_t hand = rest > keep ? rest - keep : 0;
        out.append(carry, index, hand);
        carry.erase(0, index + hand);
        if (!out.empty()) next->feed(out.data(), out.size());
    }

    void feed(const char *data, size_t size) {
        carry.append(data, size);
        take(false);
    }

    void finish() {
        take(true);
        next->finish();
    }
};

// A text of a scenario as its report holds it: the case's directory as <tmp>, the tree as <root>, bytes that are
// no UTF-8 written out, an address masked; then itself, or, of one longer than MAX_KEPT characters, its start,
// its length in characters and the digest of the whole (scenario_runner.bounded).
struct recorded {
    kept_text end;
    unaddress masked;
    decode text;
    rename_path root, tmp;

    recorded(const std::string &directory, const std::string &tree)
        : masked(&end), text(&masked), root(tree, "<root>", &text), tmp(directory, "<tmp>", &root) {}

    void feed(const char *data, size_t size) { tmp.feed(data, size); }

    // What was written to `fd`, from its start. False where it could not be read.
    bool feed_file(int fd) {
        if (fd < 0 || lseek(fd, 0, SEEK_SET) < 0) return false;
        char buffer[65536];
        for (;;) {
            ssize_t got = read(fd, buffer, sizeof buffer);
            if (got < 0 && errno == EINTR) continue;
            if (got < 0) return false;
            if (got == 0) return true;
            feed(buffer, (size_t) got);
        }
    }

    void put(std::string &out) {
        tmp.finish();
        out += end.cut ? "{\"start\": \"" : "\"";
        put_content(out, end.start, true);
        if (end.cut) {
            char length[48];
            snprintf(length, sizeof length, "\", \"length\": %lu, \"sha256\": \"", (unsigned long) end.characters);
            out += length + end.whole.hex() + "\"}";
        } else {
            out += '"';
        }
    }
};

// What an author may be told as the type of an error: a word of letters, digits, _ and . (a C++ type's :: is
// written as a dot).
std::string as_word(const std::string &type) {
    std::string word;
    for (size_t index = 0; index < type.size() && word.size() < 100; index++) {
        char c = type[index];
        if (c == ':' && index + 1 < type.size() && type[index + 1] == ':') {
            word += '.';
            index++;
        } else {
            word += isalnum((unsigned char) c) || c == '_' || c == '.' ? c : '_';
        }
    }
    if (word.empty() || !(isalpha((unsigned char) word[0]) || word[0] == '_')) word = "_" + word;
    return word.substr(0, 100);
}

// `text` with every `path` in it written as `name`.
std::string placed(std::string text, const std::string &path, const char *name) {
    if (path.size() < 2) return text;
    for (size_t at = text.find(path); at != std::string::npos; at = text.find(path, at + strlen(name)))
        text.replace(at, path.size(), name);
    return text;
}

const char *base_name(const char *path) {
    const char *slash = strrchr(path, '/');
    return slash ? slash + 1 : path;
}

std::string type_name(const std::type_info &type) {
#if defined(__GNUG__)
    int status = 0;
    char *plain = abi::__cxa_demangle(type.name(), 0, 0, &status);
    if (status == 0 && plain) {
        std::string name(plain);
        free(plain);
        return name;
    }
#endif
    return type.name();
}

bool listed(const std::string &names, const std::string &name) {
    size_t start = 0;
    while (start <= names.size()) {
        size_t end = names.find(',', start);
        if (end == std::string::npos) end = names.size();
        if (names.compare(start, end - start, name) == 0 && end - start == name.size()) return true;
        start = end + 1;
    }
    return false;
}

// The number --calls names for `name` ({"bench_a": 30, "bench_b": 12}), or 0. A name is an identifier, so it
// is found as it stands between its quotes.
int named_calls(const std::string &calls, const std::string &name) {
    std::string key = "\"" + name + "\"";
    for (size_t at = calls.find(key); at != std::string::npos; at = calls.find(key, at + 1)) {
        size_t next = at + key.size();
        while (next < calls.size() && (calls[next] == ' ' || calls[next] == '\t' || calls[next] == '\n')) next++;
        if (next >= calls.size() || calls[next] != ':') continue;
        double number = strtod(calls.c_str() + next + 1, 0);
        return number < 1 ? 0 : number > MAX_CALLS ? MAX_CALLS : (int) number;
    }
    return 0;
}

const char *prefix_of(const std::string &kind) {
    return kind == "test" ? "test_" : kind == "scenario" ? "scenario_" : "bench_";
}

struct ended {
    bool exited, timed_out;
    int status, signal_number;
    std::string word, type, text;  // what the case's process told before it ended
    ended() : exited(false), timed_out(false), status(0), signal_number(0) {}
};

// Where a case's process writes: its standard output and error (-1: where the runner's go), the text a scenario
// returned, and the directory NANOLIZE_TMP names.
struct places {
    int out, err, returned;
    std::string directory;
    places() : out(-1), err(-1), returned(-1) {}
};

int remove_one(const char *path, const struct stat *, int, struct FTW *) { return remove(path); }

void remove_tree(const std::string &path) {
    if (!path.empty()) nftw(path.c_str(), remove_one, 16, FTW_DEPTH | FTW_PHYS);
}

const char *temporary_base() {
    const char *base = getenv("TMPDIR");
    return base && *base ? base : "/tmp";
}

// The runner cannot work without a place for what a case writes: an error of the machine is no recording of a
// case that printed nothing.
void no_temporary(const char *what) {
    fprintf(stderr, "nanolize runner: no temporary %s can be made in %s (%s); the run ends here\n", what,
            temporary_base(), strerror(errno));
    leave(2);
}

std::string temporary_directory() {
    std::string pattern = std::string(temporary_base()) + "/nanolize-case-XXXXXX";
    std::vector<char> name(pattern.begin(), pattern.end());
    name.push_back(0);
    if (!mkdtemp(&name[0])) no_temporary("directory");
    return std::string(&name[0]);
}

int temporary_file() {
    std::string pattern = std::string(temporary_base()) + "/nanolize-out-XXXXXX";
    std::vector<char> name(pattern.begin(), pattern.end());
    name.push_back(0);
    int fd = mkstemp(&name[0]);
    if (fd < 0) no_temporary("file");
    unlink(&name[0]);
    return fd;
}

// What the case's process told, where it told it with the case's word in front; else nothing: what any code
// wrote to the pipe without the word is no record.
void told(const std::string &said, ended *result) {
    size_t at = tell_token.empty() ? std::string::npos : said.find(tell_token + "\n");
    if (at == std::string::npos) return;
    size_t start = at + tell_token.size() + 1;
    size_t one = said.find('\n', start);
    size_t two = one == std::string::npos ? one : said.find('\n', one + 1);
    if (two == std::string::npos) return;
    std::string word = said.substr(start, one - start);
    if (word != "returned" && word != "raised" && word != "check" && word != "timed" && word != "too_slow" && word != "lost")
        return;
    result->word = word;
    result->type = said.substr(one + 1, two - one - 1 < MAX_TYPE ? two - one - 1 : MAX_TYPE);
    result->text = said.substr(two + 1);
}

// One case in a process of its own. `body` runs there with its standard output and error where `where` says and
// NANOLIZE_TMP naming its directory; the process and whatever it left running are ended when the case has ended
// or took longer than `limit` seconds (0: no limit).
ended in_a_process(void (*body)(nanolize::entry *, nanolize::entry *, const options &), nanolize::entry *item,
                   nanolize::entry *setup, const options &given, double limit, const places &where) {
    ended result;
    int pipes[2];
    if (pipe(pipes) != 0) {
        result.word = "runner";
        result.text = "no pipe";
        return result;
    }
    tell_token = fresh_token();
    pid_t runner = getpid();
    fflush(0);
    pid_t child = fork();
    if (child < 0) {
        close(pipes[0]);
        close(pipes[1]);
        result.word = "runner";
        result.text = "no process";
        return result;
    }
    if (child == 0) {
#if defined(__linux__)
        // The case dies with its runner: a runner that was ended (its time was over) leaves no case behind. A
        // system that cannot be told so leaves the case to whoever ends the run's processes.
        prctl(PR_SET_PDEATHSIG, SIGKILL);
        if (getppid() != runner) _exit(1);
#else
        (void) runner;
#endif
        setpgid(0, 0);
        close(pipes[0]);
        // The pipe goes where code that writes to the first descriptors does not reach it.
        int high = fcntl(pipes[1], F_DUPFD, FIRST_DESCRIPTORS + 4 + ((unsigned char) tell_token[0] * 31 + (unsigned char) tell_token[1]) % 120);
        if (high >= 0) {
            close(pipes[1]);
            tell_fd = high;
        } else {
            tell_fd = pipes[1];
        }
        if (where.out >= 0) {
            dup2(where.out, 1);
            close(where.out);
        }
        if (where.err >= 0) {
            dup2(where.err, 2);
            close(where.err);
        }
        returned_fd = where.returned;
        if (!where.directory.empty()) setenv("NANOLIZE_TMP", where.directory.c_str(), 1);
        body(item, setup, given);
        fflush(0);
        _exit(0);
    }
    setpgid(child, child);
    close(pipes[1]);
    double started = wall_seconds();
    std::string said;
    bool open = true;
    long pause = 100 * 1000;  // nanoseconds, between two looks at a process whose pipe is closed
    char buffer[65536];
    for (;;) {
        // Whether the case's process has ended is asked without taking it away: while it is still there, its
        // number names its group and no other process's.
        siginfo_t ended_child;
        ended_child.si_pid = 0;
        int asked = waitid(P_PID, (id_t) child, &ended_child, WEXITED | WNOHANG | WNOWAIT);
        if ((asked == 0 && ended_child.si_pid == child) || (asked < 0 && errno != EINTR)) break;
        double left = limit > 0 ? limit - (wall_seconds() - started) : 0;
        if (limit > 0 && left <= 0) {
            result.timed_out = true;
            break;
        }
        if (open) {
            // The pipe closes when the process ends. A process the case left running may hold it open, so the
            // case's own end is asked for again after a short while.
            struct pollfd waiting = {pipes[0], POLLIN, 0};
            int wait = limit > 0 && left < 0.02 ? (int) (left * 1000) + 1 : 20;
            if (poll(&waiting, 1, wait) > 0) {
                ssize_t got = read(pipes[0], buffer, sizeof buffer);
                if (got > 0)
                    said.append(buffer, (size_t) got < MAX_SAID - said.size() ? (size_t) got : MAX_SAID - said.size());
                else if (got == 0 || errno != EINTR)
                    open = false;
            }
        } else {
            struct timespec little = {0, pause};
            nanosleep(&little, 0);
            if (pause < 2 * 1000 * 1000) pause *= 2;
        }
    }
    // What the case left running is ended with it, and the case itself where its time is over; then the
    // process is taken away.
    kill(-child, SIGKILL);
    if (result.timed_out) kill(child, SIGKILL);
    int status = 0;
    while (waitpid(child, &status, 0) < 0 && errno == EINTR) {
    }
    if (open) {
        // What is left in the pipe, without waiting for anybody.
        fcntl(pipes[0], F_SETFL, fcntl(pipes[0], F_GETFL) | O_NONBLOCK);
        ssize_t got;
        while ((got = read(pipes[0], buffer, sizeof buffer)) > 0)
            said.append(buffer, (size_t) got < MAX_SAID - said.size() ? (size_t) got : MAX_SAID - said.size());
    }
    close(pipes[0]);
    if (WIFEXITED(status)) {
        result.exited = true;
        result.status = WEXITSTATUS(status);
    } else if (WIFSIGNALED(status)) {
        result.signal_number = WTERMSIG(status);
    }
    told(said, &result);
    return result;
}

// How a case ended that did not return: {type, message}.
void how_it_ended(const ended &result, double limit, std::string *type, std::string *message) {
    char text[80];
    if (result.timed_out) {
        *type = "timeout";
        snprintf(text, sizeof text, "took longer than %g seconds", limit);
        *message = text;
    } else if (result.word == "raised") {
        *type = "exception";
        *message = result.text.empty() ? result.type : result.type + ": " + result.text;
    } else if (result.word == "check") {
        *type = "check";
        *message = result.text;
    } else if (result.exited) {
        *type = "exit";
        snprintf(text, sizeof text, "status %d", result.status);
        *message = text;
    } else if (result.signal_number) {
        *type = "signal";
        snprintf(text, sizeof text, "signal %d", result.signal_number);
        *message = text;
    } else {
        *type = "runner";
        *message = result.text;
    }
}

void told_exception() {
#if NANOLIZE_EXCEPTIONS
    try {
        throw;
    } catch (const std::exception &error) {
        tell("raised", type_name(typeid(error)), error.what());
    } catch (...) {
        tell("raised", "exception", "");
    }
#endif
}

void test_body(nanolize::entry *item, nanolize::entry *, const options &) {
#if NANOLIZE_EXCEPTIONS
    try {
#endif
        armed = 1;
        item->test();
        armed = 0;
#if NANOLIZE_EXCEPTIONS
    } catch (...) {
        armed = 0;
        told_exception();
        fflush(0);
        _exit(1);
    }
#endif
    tell("returned", "", "");
}

void scenario_body(nanolize::entry *item, nanolize::entry *, const options &) {
    std::string text;
#if NANOLIZE_EXCEPTIONS
    try {
#endif
        armed = 1;
        text = item->scenario();
        armed = 0;
#if NANOLIZE_EXCEPTIONS
    } catch (...) {
        armed = 0;
        told_exception();
        fflush(0);
        _exit(1);
    }
#endif
    // The text goes to a file of the runner's, like what the case printed: it may be of any length.
    tell(write_all(returned_fd, text.data(), text.size()) ? "returned" : "lost", "", "");
}

struct sample {
    double passed, used, built;
};

sample once(nanolize::entry *item, nanolize::entry *setup) {
    sample result;
    double before = wall_seconds();
    void *data = setup ? setup->setup() : 0;
    result.built = wall_seconds() - before;
    double used = processor_seconds();
    double started = wall_seconds();
    item->benchmark(data);
    result.passed = wall_seconds() - started;
    result.used = processor_seconds() - used;
    return result;
}

void put_number(std::string &out, double value) {
    char text[40];
    snprintf(text, sizeof text, "%.9g", value > 0 && std::isfinite(value) ? value : 0.0);
    out += text;
}

// A benchmark function's calls, told to the runner as numbers alone: "too_slow" and the seconds of the second
// call, or "timed" and lines: `calls N`, `first S`, then for each call the seconds that passed and the processor
// seconds.
void timed(nanolize::entry *item, nanolize::entry *setup, const options &given) {
    std::string name = std::string("bench_") + item->name;
    std::string numbers;
    double first = once(item, setup).passed;
    if (given.max_call_seconds >= 0 && first > given.max_call_seconds) {
        // A first call pays for what only a first call pays for: the limit is held against a second.
        double again = once(item, setup).passed;
        if (again > given.max_call_seconds) {
            put_number(numbers, again);
            tell("too_slow", "", numbers);
            return;
        }
    }
    int calls = named_calls(given.calls, name);
    if (calls == 0) {
        // From calls after the first. What the setup takes before every call counts with the call: a sample
        // is the time a run spends on the function.
        double single = 0, built = 0;
        for (int index = 0, tries = first < LONG ? TRIES : 1; index < tries; index++) {
            sample tried = once(item, setup);
            if (index == 0 || tried.passed < single) single = tried.passed;
            if (index == 0 || tried.built < built) built = tried.built;
        }
        double each = single + built > 1e-9 ? single + built : 1e-9;
        double wanted = std::ceil(given.sample_seconds / each);
        int least = single < LONG ? MIN_CALLS : LONG_CALLS;
        calls = wanted > MAX_CALLS ? MAX_CALLS : wanted < least ? least : (int) wanted;
    }
    std::vector<sample> times;
    times.reserve((size_t) calls);
    for (int index = 0; index < calls; index++) times.push_back(once(item, setup));
    char text[40];
    snprintf(text, sizeof text, "calls %d\nfirst ", calls);
    numbers += text;
    put_number(numbers, first);
    numbers += "\n";
    for (int index = 0; index < calls; index++) {
        put_number(numbers, times[(size_t) index].passed);
        numbers += " ";
        put_number(numbers, times[(size_t) index].used);
        numbers += "\n";
    }
    tell("timed", "", numbers);
}

// One number of what a benchmark's process told, where it is one a report may hold: finite and not negative.
bool told_number(const char **at, double *value) {
    char *end = 0;
    if (!isdigit((unsigned char) **at)) return false;  // no sign, no blank, no word (inf, nan)
    *value = strtod(*at, &end);
    if (end == *at || !std::isfinite(*value) || *value < 0) return false;
    *at = end;
    return true;
}

// The fields of a timed function's record, written by the runner from the numbers its process told, where they
// are what a run of that function gives: `asked` calls where the verifier named a number (else as many as the
// runner would fix itself), the seconds and the processor seconds of exactly that many calls. False for
// anything else: such a record says nothing.
bool timed_record(const std::string &told_text, int asked, std::string *fields) {
    const char *at = told_text.c_str();
    if (strncmp(at, "calls ", 6) != 0 || !isdigit((unsigned char) at[6])) return false;
    char *end = 0;
    long calls = strtol(at + 6, &end, 10);
    if (*end != '\n' || calls < 1 || calls > MAX_CALLS || (asked > 0 ? calls != asked : calls < LONG_CALLS)) return false;
    at = end + 1;
    double first = 0;
    if (strncmp(at, "first ", 6) != 0) return false;
    at += 6;
    if (!told_number(&at, &first) || *at++ != '\n') return false;
    std::vector<double> passed((size_t) calls), used((size_t) calls);
    for (long index = 0; index < calls; index++) {
        if (!told_number(&at, &passed[(size_t) index]) || *at++ != ' ') return false;
        if (!told_number(&at, &used[(size_t) index]) || *at++ != '\n') return false;
    }
    if (*at != 0 || (size_t) (at - told_text.c_str()) != told_text.size()) return false;
    char text[40];
    snprintf(text, sizeof text, ", \"calls\": %ld, \"seconds\": [", calls);
    *fields = text;
    for (long index = 0; index < calls; index++) {
        if (index) *fields += ", ";
        put_number(*fields, passed[(size_t) index]);
    }
    *fields += "], \"processor_seconds\": [";
    for (long index = 0; index < calls; index++) {
        if (index) *fields += ", ";
        put_number(*fields, used[(size_t) index]);
    }
    *fields += "], \"first_seconds\": ";
    put_number(*fields, first);
    return true;
}

void benchmark_body(nanolize::entry *item, nanolize::entry *setup, const options &given) {
    // What the workload prints goes nowhere: it is no evidence here.
    int saved = dup(2);
    int null = open("/dev/null", O_WRONLY);
    if (null >= 0) {
        dup2(null, 1);
        dup2(null, 2);
        close(null);
    }
#if NANOLIZE_EXCEPTIONS
    try {
#endif
        timed(item, setup, given);
#if NANOLIZE_EXCEPTIONS
    } catch (...) {
        told_exception();
        fflush(0);
        if (saved >= 0) {
            std::string line = std::string("bench_") + item->name + " raised an exception\n";
            write_all(saved, line.data(), line.size());
        }
        _exit(1);
    }
#endif
}

bool write_file(const std::string &path, const std::string &text) {
    std::string temporary = path + ".tmp";
    FILE *out = fopen(temporary.c_str(), "w");
    if (!out) return false;
    bool written = fwrite(text.data(), 1, text.size(), out) == text.size();
    written = fclose(out) == 0 && written;
    return written && rename(temporary.c_str(), path.c_str()) == 0;
}

// The report of the cases so far: a JUnit file for tests, else the JSON report of the Python runners.
bool write_report(const options &given, const std::vector<std::string> &cases, int failures, bool complete) {
    std::string text;
    if (given.kind == "test") {
        char counts[120];
        snprintf(counts, sizeof counts, " tests=\"%d\" failures=\"%d\" errors=\"0\" skipped=\"0\"", (int) cases.size(),
                 failures);
        text = std::string("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<testsuite name=\"nanolize\"") + counts + ">\n";
        for (size_t index = 0; index < cases.size(); index++) text += "  " + cases[index] + "\n";
        text += "</testsuite>\n";
    } else {
        text = "{\"schema_version\": 1, \"loaded\": true, \"cases\": [";
        for (size_t index = 0; index < cases.size(); index++) text += (index ? ",\n " : "\n ") + cases[index];
        text += complete ? "\n], \"complete\": true}\n" : "\n]}\n";
    }
    return write_file(given.report, text);
}

bool chosen(const options &given, const nanolize::entry *item, const std::string &name) {
    if (!given.single.empty() && given.single != name && given.single != item->name &&
        given.single != std::string(item->file) + "::" + name)
        return false;
    // A list that was given names the cases to run, an empty one none; no list: every case.
    return !given.only_given || listed(given.only, name) || listed(given.only, item->name);
}

std::string benchmark_case(nanolize::entry *item, const std::string &name, const options &given, bool *failed) {
    nanolize::entry *setup = 0;
    for (nanolize::entry *other = first_entry; other; other = other->next)
        if (std::string(other->kind) == "setup" && std::string(other->name) == item->name &&
            std::string(other->file) == item->file)
            setup = other;
    std::string record = "{\"name\": ";
    put_text(record, name);
    ended result = in_a_process(benchmark_body, item, setup, given, 0, places());
    const bool returned = result.exited && result.status == 0;
    std::string fields;
    if (returned && result.word == "timed" && timed_record(result.text, named_calls(given.calls, name), &fields))
        return record + fields + "}";
    const char *at = result.text.c_str();
    double slow = 0;
    // (Not below the limit: the number was written with nine digits, and one just above the limit may read as it.)
    if (returned && result.word == "too_slow" && given.max_call_seconds >= 0 && told_number(&at, &slow) && *at == 0 &&
        slow >= given.max_call_seconds) {
        record += ", \"too_slow\": ";
        put_number(record, slow);
        return record + "}";
    }
    std::string type, message;
    how_it_ended(result, 0, &type, &message);
    if (returned && (result.word == "timed" || result.word == "too_slow")) {
        type = "runner";
        message = "invalid_record";  // told with the case's word, and not what a run of the function gives
    }
    *failed = true;
    fprintf(stderr, "%s did not run: %s: %s\n", name.c_str(), type.c_str(), message.substr(0, 400).c_str());
    record += ", \"error\": {\"type\": ";
    put_text(record, as_word(type == "exception" ? result.type : type == "check" ? "check_failed" : message));
    return record + ", \"importing\": false}}";
}

std::string scenario_case(nanolize::entry *item, const std::string &name, const options &given) {
    places where;
    where.directory = temporary_directory();
    where.out = temporary_file();
    where.err = temporary_file();
    where.returned = temporary_file();
    ended result = in_a_process(scenario_body, item, 0, given, given.case_seconds, where);
    if (result.word == "lost") {
        fprintf(stderr, "nanolize runner: the text %s returned could not be written in %s; the run ends here\n",
                name.c_str(), temporary_base());
        leave(2);
    }
    std::string record = "{\"name\": ";
    put_text(record, name);
    record += ", \"observed\": {";
    bool read = true;
    if (result.word == "returned" && result.exited && result.status == 0) {
        recorded text(where.directory, given.root);
        read = text.feed_file(where.returned);
        record += "\"returned\": ";
        text.put(record);
    } else {
        std::string type, message;
        how_it_ended(result, given.case_seconds, &type, &message);
        recorded text(where.directory, given.root);
        text.feed(message.data(), message.size());
        record += "\"raised\": {\"type\": ";
        put_text(record, type);
        record += ", \"message\": ";
        text.put(record);
        record += "}";
    }
    recorded printed(where.directory, given.root), complained(where.directory, given.root);
    read = printed.feed_file(where.out) && read;
    read = complained.feed_file(where.err) && read;
    record += ", \"stdout\": ";
    printed.put(record);
    record += ", \"stderr\": ";
    complained.put(record);
    close(where.out);
    close(where.err);
    close(where.returned);
    remove_tree(where.directory);
    if (!read) {
        fprintf(stderr, "nanolize runner: what %s wrote could not be read back from %s; the run ends here\n", name.c_str(),
                temporary_base());
        leave(2);
    }
    return record + ", \"warnings\": []}, \"importing\": false}";
}

std::string test_case(nanolize::entry *item, const std::string &name, const options &given, bool *failed) {
    places where;
    where.directory = temporary_directory();
    double started = wall_seconds();
    ended result = in_a_process(test_body, item, 0, given, given.case_seconds, where);
    remove_tree(where.directory);
    char seconds[40];
    snprintf(seconds, sizeof seconds, "%.3f", wall_seconds() - started);
    std::string record = "<testcase";
    put_attribute(record, "classname", item->file);
    put_attribute(record, "name", name);
    put_attribute(record, "time", seconds);
    if (result.word == "returned" && result.exited && result.status == 0) {
        printf("%s::%s passed\n", item->file, name.c_str());
        return record + "/>";
    }
    std::string type, message;
    how_it_ended(result, given.case_seconds, &type, &message);
    if (type == "exit" && result.status == KNOCKED) message = "entered knocked-out code";
    message = placed(message.substr(0, MAX_MESSAGE), given.root, "<root>");
    *failed = true;
    printf("%s::%s failed: %s: %s\n", item->file, name.c_str(), type.c_str(), message.substr(0, 400).c_str());
    record += "><failure";
    put_attribute(record, "type", type);
    put_attribute(record, "message", message);
    return record + "/></testcase>";
}

int run(const options &given) {
    const std::string prefix = prefix_of(given.kind);
    const bool benchmark = given.kind == "benchmark", scenario = given.kind == "scenario";
    std::vector<std::string> cases, seen;
    int failures = 0;
    if (!write_report(given, cases, failures, false)) {
        fprintf(stderr, "nanolize runner: cannot write %s\n", given.report.c_str());
        return 2;
    }
    double written = wall_seconds();
    bool failed = false, found = given.single.empty();
    for (nanolize::entry *item = first_entry; item; item = item->next) {
        if (given.kind != item->kind) continue;
        std::string name = prefix + item->name;
        if (!chosen(given, item, name)) continue;
        found = true;
        std::string identity = benchmark || scenario ? name : std::string(item->file) + "::" + name;
        bool twice = false;
        for (size_t index = 0; index < seen.size(); index++) twice = twice || seen[index] == identity;
        if (twice) {
            fprintf(stderr, "nanolize runner: %s is registered twice; the second is not run\n", identity.c_str());
            failed = true;
            continue;
        }
        seen.push_back(identity);
        bool this_failed = false;
        cases.push_back(benchmark ? benchmark_case(item, name, given, &this_failed)
                        : scenario ? scenario_case(item, name, given)
                                   : test_case(item, name, given, &this_failed));
        failures += this_failed;
        failed = failed || this_failed;
        // A run that is stopped leaves what it reached about a second ago; a report of thousands of cases is
        // not written again after each of them.
        if (wall_seconds() - written >= WRITE_EVERY) {
            fflush(stdout);
            write_report(given, cases, failures, false);
            written = wall_seconds();
        }
    }
    if (!found) {
        fprintf(stderr, "nanolize runner: no case %s\n", given.single.c_str());
        failed = true;
    }
    if (!write_report(given, cases, failures, true)) return 2;
    return failed ? 1 : 0;
}

}  // namespace

namespace nanolize {

void add(entry *item) {
    item->next = 0;
    if (last_entry)
        last_entry->next = item;
    else
        first_entry = item;
    last_entry = item;
}

void failed(const char *expression, const char *file, int line) {
    armed = 0;
    char place[400];
    snprintf(place, sizeof place, " (%s:%d)", base_name(file), line);
    std::string text = std::string("check failed: ") + expression + place;
    if (tell_fd < 0) fprintf(stderr, "%s\n", text.c_str());
    tell("check", "check", text);
    fflush(0);
    _exit(1);
}

}  // namespace nanolize

extern "C" {
__attribute__((no_instrument_function)) void __cyg_profile_func_enter(void *, void *) {
    if (armed) _exit(KNOCKED);
}
__attribute__((no_instrument_function)) void __cyg_profile_func_exit(void *, void *) {}
}

// No core file. Where a system writes one into the working directory of a process that died by a signal, a
// case that crashed would leave a file in the tree, and a tree with a new file in it is one whose checks
// changed their inputs. The limit is the program's own from before anything of the tree runs in it (the
// library's static initialisers too: this runs before them), whoever started the program, and every case's
// process has it from the runner.
__attribute__((constructor(101))) static void nanolize_no_core_file() {
    struct rlimit none;
    none.rlim_cur = 0;
    none.rlim_max = 0;
    setrlimit(RLIMIT_CORE, &none);
}

#ifndef NANOLIZE_KIND
#define NANOLIZE_KIND ""
#endif

int main(int count, char **words) {
    options given;
    given.kind = NANOLIZE_KIND;
    char resolved[PATH_MAX];
    if (realpath(".", resolved)) given.root = resolved;
    for (int index = 1; index < count; index++) {
        std::string word = words[index];
        const char *value = index + 1 < count ? words[index + 1] : 0;
        if (word == "--list") {
            given.list = true;
        } else if (!value) {
            fprintf(stderr, "nanolize runner: %s needs a value\n", word.c_str());
            leave(2);
        } else if (word == "--kind") {
            given.kind = value, index++;
        } else if (word == "--report") {
            given.report = value, index++;
        } else if (word == "--only") {
            given.only = value, given.only_given = true, index++;
        } else if (word == "--case") {
            given.single = value, index++;
        } else if (word == "--calls") {
            given.calls = value, index++;
        } else if (word == "--sample-seconds") {
            given.sample_seconds = atof(value), index++;
        } else if (word == "--max-call-seconds") {
            given.max_call_seconds = atof(value), index++;
        } else if (word == "--case-seconds") {
            given.case_seconds = atof(value), index++;
        } else {
            fprintf(stderr, "nanolize runner: unknown option %s\n", word.c_str());
            leave(2);
        }
    }
    if (given.list) {
        for (nanolize::entry *item = first_entry; item; item = item->next)
            if (std::string(item->kind) != "setup")
                printf("%s\t%s\t%s%s\n", item->kind, item->file, prefix_of(item->kind), item->name);
        leave(0);
    }
    if (given.kind.empty()) {
        // A program that was not told its kind is of the kind of what it registered.
        for (nanolize::entry *item = first_entry; item; item = item->next)
            if (std::string(item->kind) != "setup" && given.kind.empty()) given.kind = item->kind;
    }
    if ((given.kind != "test" && given.kind != "scenario" && given.kind != "benchmark") || given.report.empty()) {
        fprintf(stderr, "usage: %s --report <path> [--only a,b] [--case name] [--calls <json>]\n", words[0]);
        leave(2);
    }
    // The runner leaves here, with what it printed written: nothing of the tree runs in this process after the
    // last report (an exit function a static initialiser registered, a destructor of one of its objects).
    leave(run(given));
    return 2;
}

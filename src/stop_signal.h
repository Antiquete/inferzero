// A stop (SIGTERM, Ctrl+C's SIGINT) on Linux, received by a thread of our own.
//
// The graphics driver's compiler (IGC) puts handlers of its own on these signals while it compiles a kernel, for the
// whole process, and several compiles at once put them back in the wrong order. A server told to stop during its first
// start then ended with "IGC: Internal Compiler Error: Termination request sent to the program" and error -11, or went
// on running (1 of 14 tries, 2026-12-25). Here both signals are blocked in every thread, so no handler ever runs, and
// one thread waits for them (sigwait) and ends the process as the signal would. Programs the server starts get an empty
// mask (posix_spawnattr_setsigmask). Windows has no SIGTERM and is left as it was.
#pragma once
#ifndef _WIN32
#include <atomic>
#include <csignal>
#include <pthread.h>
#include <thread>
#include <unistd.h>

namespace stopsig {

// asked before a signal ends the process: true, somebody else sees to it (a file being written, zero/expert_store.h)
inline std::atomic<bool (*)(int)> taken{nullptr};
inline bool on = false;  // (start() ran: set before any other thread exists)

// Ends the process as signal s does by default. As a container's first process, PID 1, a signal has no default action
// (#102): exit status 128 + s
[[noreturn]] inline void end(int s) {
  if (getpid() != 1) {
    std::signal(s, SIG_DFL);
    sigset_t one;
    sigemptyset(&one);
    sigaddset(&one, s);
    pthread_sigmask(SIG_UNBLOCK, &one, nullptr);
    std::raise(s);
  }
  _exit(128 + s);
}

// First in main, before any thread: they inherit the mask. A signal the process ignores (nohup's or a background
// shell's SIGINT) stays ignored
inline void start() {
  sigset_t set;
  sigemptyset(&set);
  bool any = false;
  for (int s : {SIGTERM, SIGINT}) {
    struct sigaction was{};
    if (sigaction(s, nullptr, &was) == 0 && was.sa_handler != SIG_IGN) sigaddset(&set, s), any = true;
  }
  if (!any || pthread_sigmask(SIG_BLOCK, &set, nullptr) != 0) return;
  try {
    std::thread([set] {
      for (int s = 0;;) {
        if (sigwait(&set, &s) != 0) continue;
        bool (*const f)(int) = taken.load();
        if (!f || !f(s)) end(s);
      }
    }).detach();
    on = true;
  } catch (...) {
    pthread_sigmask(SIG_UNBLOCK, &set, nullptr);  // (no thread to be had: the default action, as before)
  }
}

// both signals let through on this thread, for a popen (its child inherits the mask)
struct Unblocked {
  sigset_t was;
  Unblocked() {
    sigset_t set;
    sigemptyset(&set);
    sigaddset(&set, SIGTERM);
    sigaddset(&set, SIGINT);
    pthread_sigmask(SIG_UNBLOCK, &set, &was);
  }
  ~Unblocked() { pthread_sigmask(SIG_SETMASK, &was, nullptr); }
  Unblocked(const Unblocked&) = delete;
  Unblocked& operator=(const Unblocked&) = delete;
};

}  // namespace stopsig
#endif

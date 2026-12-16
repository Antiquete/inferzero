// The check before an encoder's upload (src/encoder_room.h), and the driver watcher's limit (src/driver_watch.h) as
// ARC_GPU_WAIT_S gives it: test_encoder_room <limit expected>. No GPU.
#include "../src/driver_watch.h"
#include "../src/encoder_room.h"
#include <cstdio>

int main(int argc, char** argv) {
  const uint64_t G = 1ull << 30;
  int bad = 0;
  const auto check = [&](bool ok, const char* what) {
    if (!ok) printf("FAIL %s\n", what), ++bad;
  };
  check(encoder_room_error(G, 2 * G, "image").empty(), "it fits");
  check(encoder_room_error(G, G, "image").empty(), "it just fits");
  check(encoder_room_error(0, 0, "image").empty(), "nothing to upload on a full card");
  const std::string e = encoder_room_error(G + G / 2, G / 4, "image");
  check(e.find("1.50 GiB more, 0.25 GiB") != std::string::npos, "both figures in the message");
  check(gpufail::call_limit_s() == (argc > 1 ? atof(argv[1]) : 180.0), "the watcher's limit");
  printf("test_encoder_room: %s\n", bad ? "FAILED" : "ALL OK");
  return bad != 0;
}

#!/bin/sh
# Cargo runner for Android: runs one test program on the device adb reaches.
#
#   CARGO_TARGET_X86_64_LINUX_ANDROID_RUNNER=$PWD/crates/opale/tests/device/android.sh
#
# The program runs from the device's shell, not inside an app. ANDROID_LIBCXX
# names the NDK's libc++_shared.so, which the FLIP comparison links.
set -eu
program=$1
shift
here=$(cd "$(dirname "$0")" && pwd)
remote=/data/local/tmp/opale
adb shell "mkdir -p $remote/references"
adb push "$program" "$remote/test" >/dev/null
adb push "$ANDROID_LIBCXX" "$remote/" >/dev/null
adb push "$here"/../references/*.pfm "$remote/references/" >/dev/null
adb shell "cd $remote && chmod 755 test && LD_LIBRARY_PATH=$remote OPALE_ADAPTER=vulkan OPALE_REFERENCES=$remote/references ./test $*"

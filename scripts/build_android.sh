#!/usr/bin/env bash
# One-shot cross-compile for Android.
# Builds:
#   libbasalt.so          : vit_tracker interface (轻量)
#   libbasalt_bridge.so   : Unity P/Invoke 完整 C ABI (VIO + Mapper)
#
# Required environment variables:
#   ANDROID_NDK          Path to Android NDK (r20b and newer both work).
#   OPENCV_ANDROID_SDK   Path to extracted OpenCV-android-sdk/ directory.
#
# Optional:
#   ABI             Target ABI (default: arm64-v8a).
#   API             Minimum Android API level (default: 24, i.e. Android 7.0).
#   BUILD_DIR       Output directory (default: build-android-${ABI}).
#   WITH_MAPPER     ON/OFF (default: ON). 控制是否编译 NfrMapper + OnlineSparseMapper.
#                   需要 opengv submodule 已 init (默认子模块一起拉).
#                   OFF 得到 VIO-only 极简构建 (.so 更小, mapper APIs 返回 -2).
#
# Usage from a fresh clone:
#   git submodule update --init --recursive
#   export ANDROID_NDK=/path/to/android-ndk
#   export OPENCV_ANDROID_SDK=/path/to/OpenCV-android-sdk
#   bash scripts/build_android.sh
#
#   # 或 VIO-only 极简构建:
#   WITH_MAPPER=OFF bash scripts/build_android.sh

set -euo pipefail

# Always run from repo root, regardless of where the script was invoked from.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

ABI="${ABI:-arm64-v8a}"
API="${API:-24}"
BUILD_DIR="${BUILD_DIR:-build-android-${ABI}}"
WITH_MAPPER="${WITH_MAPPER:-ON}"

# ---- sanity checks -----------------------------------------------------------

if [[ -z "${ANDROID_NDK:-}" ]]; then
  cat >&2 <<EOF
ERROR: ANDROID_NDK is not set.

Download the NDK (r20b works, r23+ also fine) from Google:
  https://dl.google.com/android/repository/android-ndk-r20b-linux-x86_64.zip

Then:
  export ANDROID_NDK=/path/to/android-ndk-r20b
  bash scripts/build_android.sh
EOF
  exit 1
fi

if [[ ! -f "$ANDROID_NDK/build/cmake/android.toolchain.cmake" ]]; then
  echo "ERROR: ANDROID_NDK does not look like a valid NDK: $ANDROID_NDK" >&2
  echo "       Expected: \$ANDROID_NDK/build/cmake/android.toolchain.cmake" >&2
  exit 1
fi

if [[ -z "${OPENCV_ANDROID_SDK:-}" ]]; then
  cat >&2 <<EOF
ERROR: OPENCV_ANDROID_SDK is not set.

Download OpenCV Android SDK 4.x from:
  https://github.com/opencv/opencv/releases/download/4.9.0/opencv-4.9.0-android-sdk.zip

Then:
  unzip opencv-4.9.0-android-sdk.zip
  export OPENCV_ANDROID_SDK=/path/to/OpenCV-android-sdk
  bash scripts/build_android.sh
EOF
  exit 1
fi

if [[ ! -d "$OPENCV_ANDROID_SDK/sdk/native/jni" ]]; then
  echo "ERROR: OPENCV_ANDROID_SDK does not look valid: $OPENCV_ANDROID_SDK" >&2
  echo "       Expected: \$OPENCV_ANDROID_SDK/sdk/native/jni/OpenCVConfig.cmake" >&2
  exit 1
fi

if [[ ! -f "$OPENCV_ANDROID_SDK/sdk/native/libs/$ABI/libopencv_java4.so" ]]; then
  echo "ERROR: OpenCV lib for ABI=$ABI not found:" >&2
  echo "       $OPENCV_ANDROID_SDK/sdk/native/libs/$ABI/libopencv_java4.so" >&2
  exit 1
fi

# Verify submodules are initialized. Spot-check the two Android-specific ones
# plus basalt-headers (always needed) + opengv (if WITH_MAPPER=ON).
REQUIRED_SUBMODULES=(thirdparty/fmt thirdparty/oneTBB thirdparty/basalt-headers)
if [[ "$WITH_MAPPER" == "ON" ]]; then
  REQUIRED_SUBMODULES+=(thirdparty/opengv)
fi
for sub in "${REQUIRED_SUBMODULES[@]}"; do
  if [[ ! -f "$sub/CMakeLists.txt" ]]; then
    cat >&2 <<EOF
ERROR: Submodule '$sub' is not initialized.

Run once after cloning:
  git submodule update --init --recursive

Then rerun this script.
EOF
    exit 1
  fi
done

# ---- configure & build -------------------------------------------------------

echo "=== Basalt Android build ==="
echo "  NDK:         $ANDROID_NDK"
echo "  OpenCV:      $OPENCV_ANDROID_SDK"
echo "  ABI:         $ABI"
echo "  API:         android-$API"
echo "  Output:      $BUILD_DIR/"
echo "  WITH_MAPPER: $WITH_MAPPER"
echo

cmake -S . -B "$BUILD_DIR" \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI="$ABI" \
  -DANDROID_PLATFORM="android-$API" \
  -DANDROID_STL=c++_shared \
  -DCMAKE_BUILD_TYPE=Release \
  -DBASALT_BUILD_SHARED_LIBRARY_ONLY=ON \
  -DBASALT_WITH_MAPPER="$WITH_MAPPER" \
  -DBASALT_INSTANTIATIONS_FLOAT=ON \
  -DBASALT_INSTANTIATIONS_DOUBLE=OFF \
  -DOpenCV_DIR="$OPENCV_ANDROID_SDK/sdk/native/jni"

cmake --build "$BUILD_DIR" -j"$(nproc)"

# ---- summary + stripped artifacts -------------------------------------------

STRIP="$ANDROID_NDK/toolchains/llvm/prebuilt/linux-x86_64/aarch64-linux-android/bin/strip"

echo
echo "=== Built artifacts ==="
for LIB in "$BUILD_DIR/libbasalt.so" "$BUILD_DIR/libbasalt_bridge.so"; do
  if [[ ! -f "$LIB" ]]; then
    echo "  WARNING: $LIB not produced" >&2
    continue
  fi
  echo "  Unstripped: $LIB ($(du -h "$LIB" | cut -f1))"
  file "$LIB" | sed 's/^/     /'
  if [[ -x "$STRIP" ]]; then
    STRIPPED="${LIB%.so}_stripped.so"
    "$STRIP" -o "$STRIPPED" "$LIB"
    echo "  Stripped:   $STRIPPED ($(du -h "$STRIPPED" | cut -f1))"
  fi
done

if [[ ! -x "$STRIP" ]]; then
  echo
  echo "  (strip tool not found at $STRIP; run strip manually before shipping)"
fi

echo
echo "=== 下一步 ==="
echo "  复制 libbasalt_bridge.so 到 Unity 工程:"
echo "    <Unity>/Assets/Plugins/Android/libs/$ABI/libbasalt_bridge.so"
echo "  见 basalt-notes/UNITY_BRIDGE_ZH.md 第六节."

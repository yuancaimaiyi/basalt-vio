cmake_minimum_required(VERSION 3.10...3.18)

add_library(nlohmann::json INTERFACE IMPORTED GLOBAL)
set_property(TARGET nlohmann::json PROPERTY INTERFACE_INCLUDE_DIRECTORIES ${CMAKE_CURRENT_SOURCE_DIR}/json/)

if(ANDROID)
  # basalt-headers' perf comparison / sandbox pull in host-only tooling
  set(SKIP_PERFORMANCE_COMPARISON ON CACHE BOOL "" FORCE)
  set(BUILD_SANDBOX OFF CACHE BOOL "" FORCE)
  # Eigen's blas/ and lapack/ subdirs call enable_language(Fortran) at configure
  # time (via project()). The NDK has no Fortran compiler. Skip those subdirs by
  # intercepting add_subdirectory for the duration of basalt-headers' include.
  macro(add_subdirectory _dir)
    if("${_dir}" STREQUAL "blas" OR "${_dir}" STREQUAL "lapack")
      message(STATUS "ANDROID: skipping eigen subdirectory '${_dir}'")
    else()
      _add_subdirectory(${_dir} ${ARGN})
    endif()
  endmacro()
endif()
add_subdirectory(basalt-headers EXCLUDE_FROM_ALL)
# NOTE: 原本这里有一段 "if(ANDROID) 重定义 add_subdirectory 回默认" 的 "restore" 块,
#   但 CMake 宏重定义规则下它会自我递归 (v2.body 调 _add_subdirectory = v1, v1 再调
#   _add_subdirectory = v1 本身, 无限循环). 因为 v1 的 blas/lapack filter 本来就会把
#   其它子目录透传, 干脆不 restore —— 后续所有 add_subdirectory 都用 v1, 效果一样.
#   (之前没暴露是因为 Android 侧从未 add_subdirectory(opengv) 或 Pangolin, v2 从未
#    被实际触发.)

if(NOT BASALT_BUILD_SHARED_LIBRARY_ONLY)
  add_subdirectory(ros EXCLUDE_FROM_ALL)
  ignore_external_warnings(rosbag)

  add_subdirectory(apriltag EXCLUDE_FROM_ALL)
  ignore_external_warnings(apriltag)
endif()

set(BUILD_SHARED_LIBS OFF CACHE BOOL "Enable BUILD_SHARED_LIBS")
set(BUILD_TESTS OFF CACHE BOOL "Enable BUILD_TESTS")
set(BUILD_TOOLS OFF CACHE BOOL "Enable BUILD_TOOLS")
set(CMAKE_EXPORT_NO_PACKAGE_REGISTRY ON)

set(BUILD_PANGOLIN_LIBOPENEXR OFF CACHE BOOL "Enable BUILD_PANGOLIN_LIBOPENEXR")
set(BUILD_PANGOLIN_PYTHON OFF CACHE BOOL "Enable BUILD_PANGOLIN_PYTHON")
set(BUILD_EXAMPLES OFF CACHE BOOL "Enable BUILD_EXAMPLES")
set(BUILD_PANGOLIN_REALSENSE OFF CACHE BOOL "Enable librealsense")
set(BUILD_PANGOLIN_REALSENSE2 OFF CACHE BOOL "Enable librealsense2")
set(BUILD_PANGOLIN_LIBTIFF OFF CACHE BOOL "Enable libtiff")

# disable ffmpeg b/c build is broken on macOS since 2022-02
# see: https://github.com/stevenlovegrove/Pangolin/issues/737
set(BUILD_PANGOLIN_FFMPEG OFF CACHE BOOL "Build support for ffmpeg video input")

set(EIGEN_INCLUDE_DIR "${EIGEN3_INCLUDE_DIR}")
set(EIGEN_INCLUDE_DIRS "${EIGEN3_INCLUDE_DIR}")

# opengv: needed by NfrMapper / OnlineSparseMapper (controlled by BASALT_WITH_MAPPER).
# Pangolin: host tools only (calibration, UI). Still gated by SHARED_LIBRARY_ONLY.
if(BASALT_WITH_MAPPER)
  # Hack to disable march=native in opengv (Android arm64 doesn't support it)
  macro(add_definitions)
    if(NOT ${ARGV0} STREQUAL "-march=native")
      _add_definitions(${ARGN})
    endif()
  endmacro()
  add_subdirectory(opengv EXCLUDE_FROM_ALL)

  # fix opengv: c++17 and debug postfix
  set_target_properties(opengv PROPERTIES CXX_STANDARD 17 DEBUG_POSTFIX "")

  # fix opengv: compile options (CMAKE_CXX_FLAGS is overwritten by Opengv)
  target_compile_options(opengv PRIVATE ${BASALT_MARCH_FLAGS} "SHELL:${BASALT_PASSED_CXX_FLAGS}")
  ignore_external_warnings(opengv)
endif()

if(NOT BASALT_BUILD_SHARED_LIBRARY_ONLY)
  # Hack to disable CPack in Pangolin.
  macro(include)
    if(NOT ${ARGV0} STREQUAL "CPack")
      _include(${ARGN})
    endif()
  endmacro()

  # Add pangolin and create an INTERFACE SYSTEM library out of it
  add_subdirectory(Pangolin EXCLUDE_FROM_ALL)

  get_property(pangolin_targets DIRECTORY Pangolin PROPERTY BUILDSYSTEM_TARGETS)
  foreach(_target ${pangolin_targets})
    ignore_external_warnings(${_target})
  endforeach()

  add_library(pangolin INTERFACE)
  target_link_libraries(pangolin INTERFACE ${pangolin_targets})
  target_include_directories(pangolin SYSTEM INTERFACE ${pangolin_targets})
endif()

# TODO: enable once mpark issue is fixed upstream pangolin
#set_target_properties(pangolin PROPERTIES
#  CXX_STANDARD 17)

# opengv 和 pangolin 把 eigen include path (在 submodule 源码树内) 写进了
# INTERFACE_INCLUDE_DIRECTORIES, cmake 会报 "contains path prefixed in source dir".
# 用 $<BUILD_INTERFACE:...> wrap 让它只在 build 期生效.
#
# 需要对每个存在的 target 跑一遍:
#   - opengv: BASALT_WITH_MAPPER=ON 时存在 (包括 Android)
#   - pangolin: 只在 desktop (NOT SHARED_LIBRARY_ONLY) 存在
if(EIGEN3_INCLUDE_DIR MATCHES "^${CMAKE_SOURCE_DIR}.*")
  set(_eigen_patch_targets)
  if(BASALT_WITH_MAPPER AND TARGET opengv)
    list(APPEND _eigen_patch_targets opengv)
  endif()
  if(NOT BASALT_BUILD_SHARED_LIBRARY_ONLY AND TARGET pangolin)
    list(APPEND _eigen_patch_targets pangolin)
  endif()
  foreach(_target ${_eigen_patch_targets})
    get_target_property(_include_dirs ${_target} INTERFACE_INCLUDE_DIRECTORIES)
    set(_include_dirs_new "")
    foreach(_dir IN LISTS _include_dirs)
      if(_dir MATCHES ".*/eigen(/unsupported)?$")
        string(REGEX REPLACE "(^${CMAKE_SOURCE_DIR}.*$)" "$<BUILD_INTERFACE:\\1>" _dir "${_dir}")
      endif()
      list(APPEND _include_dirs_new "${_dir}")
    endforeach()
    set_target_properties(${_target} PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "${_include_dirs_new}")
  endforeach()
endif()

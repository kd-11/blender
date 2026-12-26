# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: BSD-3-Clause

# Find the MLDN SDK. This modules defines
#  MLDN_INCLUDE_DIR, where to find the MLDN headers
#  MLDN_FOUND, if the MLDN SDK is found.
#
# Only headers are needed, the library is loaded at run-time.

find_path(MLDN_INCLUDE_DIR
    NAMES
        "nr_mldn_loader.h"
    PATHS
        "${MLDN_SDK_ROOT}/include"
        "$ENV{MLDN_SDK_ROOT}/include"
)

include(FindPackageHandleStandardArgs)

find_package_handle_standard_args(MLDN REQUIRED_VARS MLDN_INCLUDE_DIR)

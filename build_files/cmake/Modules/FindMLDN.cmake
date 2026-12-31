# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: BSD-3-Clause

# Find the MLDN SDK. This module defines
#  MLDN_INCLUDE_DIR, where to find the MLDN headers
#  MLDN_LIBRARY_DLL, the library, which is loaded at run-time
#  MLDN_LICENSE_FILE, the license of the library
#  MLDN_NOTICES_FILE, the third-party notices of the library
#  MLDN_FOUND, if the MLDN SDK is found.
#
# The library is not free software and not part of Blender. It is installed from
# the SDK, always together with its license.

find_path(MLDN_INCLUDE_DIR
    NAMES
        "nr_mldn_loader.h"
    PATHS
        "${MLDN_SDK_ROOT}/include"
        "$ENV{MLDN_SDK_ROOT}/include"
)

# The other files have to come from the same SDK as the headers.
if(MLDN_INCLUDE_DIR)
  get_filename_component(_mldn_sdk_dir "${MLDN_INCLUDE_DIR}" DIRECTORY)
  find_file(MLDN_LIBRARY_DLL
      NAMES "nr_mldn.dll" PATHS "${_mldn_sdk_dir}/bin" NO_DEFAULT_PATH)
  find_file(MLDN_LICENSE_FILE
      NAMES "LICENSE.md" PATHS "${_mldn_sdk_dir}" NO_DEFAULT_PATH)
  find_file(MLDN_NOTICES_FILE
      NAMES "THIRD_PARTY_NOTICES.txt" PATHS "${_mldn_sdk_dir}" NO_DEFAULT_PATH)
  unset(_mldn_sdk_dir)
endif()

include(FindPackageHandleStandardArgs)

find_package_handle_standard_args(MLDN
    REQUIRED_VARS
        MLDN_INCLUDE_DIR
        MLDN_LIBRARY_DLL
        MLDN_LICENSE_FILE
        MLDN_NOTICES_FILE
)

mark_as_advanced(
    MLDN_INCLUDE_DIR
    MLDN_LIBRARY_DLL
    MLDN_LICENSE_FILE
    MLDN_NOTICES_FILE
)

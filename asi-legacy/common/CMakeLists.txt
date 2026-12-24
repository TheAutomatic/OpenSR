# SPDX-License-Identifier: GPL-3.0-or-later
# onr_asi: the shared ASI shell (static library) + MinHook (BSD-2, minhook/LICENSE.txt) + its own test.
# Use: add_subdirectory(<this folder> <binary dir>) and target_link_libraries(<your .asi> PRIVATE onr_asi).
cmake_minimum_required(VERSION 3.24)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(onr_asi LANGUAGES C CXX RC)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
else()
    enable_language(C)
    enable_language(RC)
endif()

add_library(onr_minhook STATIC
    minhook/src/buffer.c minhook/src/hook.c minhook/src/trampoline.c minhook/src/hde/hde64.c minhook/src/hde/hde32.c)
target_include_directories(onr_minhook PUBLIC minhook/include)

# Dear ImGui (MIT, imgui/LICENSE.txt) for the sidebar: the core and the D3D12 renderer backend
add_library(onr_imgui STATIC imgui/imgui.cpp imgui/imgui_draw.cpp imgui/imgui_tables.cpp imgui/imgui_widgets.cpp imgui/imgui_impl_dx12.cpp)
target_include_directories(onr_imgui PUBLIC imgui)
target_compile_definitions(onr_imgui PUBLIC IMGUI_DISABLE_DEFAULT_SHELL_FUNCTIONS IMGUI_DISABLE_WIN32_DEFAULT_IME_FUNCTIONS)

add_library(onr_asi STATIC src/asi.cpp src/ngx_hooks.cpp src/nvdll.cpp src/overlay.cpp src/sidebar.cpp src/input_guard.cpp src/opti_menu.cpp)
target_include_directories(onr_asi PUBLIC include)
target_compile_features(onr_asi PUBLIC cxx_std_20)
target_link_libraries(onr_asi PUBLIC onr_minhook onr_imgui version psapi user32 delayimp)
# the ImGui backend compiles its shaders with d3dcompiler_47 (System32), loaded when the sidebar first shows
target_link_options(onr_asi INTERFACE /DELAYLOAD:d3dcompiler_47.dll)
if(MSVC)
    target_compile_options(onr_asi PRIVATE /W4 /permissive-)
    target_compile_definitions(onr_asi PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()

option(ONR_ASI_TESTS "build the onr_asi test (fake host + sample plugin)" ON)
if(ONR_ASI_TESTS)
    set(T ${CMAKE_CURRENT_BINARY_DIR}/test)
    foreach(flavour official fork)
        add_library(fake_host_${flavour} SHARED test/fake_host.cpp test/fake_host_${flavour}.rc)
        target_link_libraries(fake_host_${flavour} PRIVATE onr_asi)
        set_target_properties(fake_host_${flavour} PROPERTIES OUTPUT_NAME fake_host
            RUNTIME_OUTPUT_DIRECTORY ${T}/${flavour} RUNTIME_OUTPUT_DIRECTORY_RELEASE ${T}/${flavour}
            RUNTIME_OUTPUT_DIRECTORY_DEBUG ${T}/${flavour} ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/lib-${flavour})
    endforeach()
    add_library(onr_asi_sample SHARED test/sample_asi.cpp)
    target_link_libraries(onr_asi_sample PRIVATE onr_asi)
    set_target_properties(onr_asi_sample PROPERTIES OUTPUT_NAME Sample SUFFIX ".asi"
        RUNTIME_OUTPUT_DIRECTORY ${T} RUNTIME_OUTPUT_DIRECTORY_RELEASE ${T} RUNTIME_OUTPUT_DIRECTORY_DEBUG ${T})
    add_executable(onr_asi_test test/test_main.cpp)
    target_link_libraries(onr_asi_test PRIVATE onr_asi)
    set_target_properties(onr_asi_test PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${T} RUNTIME_OUTPUT_DIRECTORY_RELEASE ${T} RUNTIME_OUTPUT_DIRECTORY_DEBUG ${T})
    add_dependencies(onr_asi_test onr_asi_sample fake_host_official fake_host_fork)
endif()

# SPDX-License-Identifier: GPL-3.0-or-later
# Native OptiScaler Plugin API v3 build of opensr-amd.asi (Win64 D3D12).
# Preferred Linux/WSL MinGW cross-build: bash asi/build/build_asi.sh
set(RT ${CMAKE_CURRENT_SOURCE_DIR}/../runtime)
set(MH ${CMAKE_CURRENT_SOURCE_DIR}/third_party/minhook)

add_library(OpenSR_asi SHARED
    src/osr_asi_main.cpp
    src/osr_opti_plugin.cpp
    ${RT}/src/runtime.cpp ${RT}/src/model_k.cpp ${RT}/src/model_rrl.cpp ${RT}/src/d3d12.cpp ${RT}/src/vkc.cpp ${RT}/src/vkexec.cpp ${RT}/src/vk_host.cpp ${RT}/src/vk_twin.cpp ${RT}/src/split.cpp
    ${RT}/src/weights.cpp ${RT}/src/weights_rrl.cpp ${RT}/src/dll_find.cpp
    ${MH}/src/hook.c ${MH}/src/trampoline.c ${MH}/src/buffer.c ${MH}/src/hde/hde64.c)
target_include_directories(OpenSR_asi PRIVATE
    ${RT}/include ${RT}/src ${CMAKE_CURRENT_SOURCE_DIR}/src ${MH}/include ${CMAKE_BINARY_DIR}/gen)
target_compile_definitions(OpenSR_asi PRIVATE OPENSR_STATIC)
target_link_libraries(OpenSR_asi PRIVATE Vulkan::Vulkan d3d12 dxgi shell32 ole32 bcrypt gdi32 version advapi32 cfgmgr32)
set_target_properties(OpenSR_asi PROPERTIES OUTPUT_NAME opensr-amd SUFFIX ".asi"
    RUNTIME_OUTPUT_DIRECTORY ${STAGE}/OptiScaler/plugins RUNTIME_OUTPUT_DIRECTORY_RELEASE ${STAGE}/OptiScaler/plugins
    RUNTIME_OUTPUT_DIRECTORY_DEBUG ${STAGE}/OptiScaler/plugins ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib-asi)
add_dependencies(OpenSR_asi rt_shaders rt_nop)
if(MSVC)
    target_compile_definitions(OpenSR_asi PRIVATE _CRT_SECURE_NO_WARNINGS)
    target_link_libraries(OpenSR_asi PRIVATE delayimp)
    target_link_options(OpenSR_asi PRIVATE /DELAYLOAD:vulkan-1.dll /DELAYLOAD:d3d12.dll /DELAYLOAD:dxgi.dll)
    target_compile_options(OpenSR_asi PRIVATE /W4 /permissive- /wd4324 /fp:precise)
    # the exports build_asi.sh's opensr.def gives the MinGW build (GNU ld exported everything unmarked)
    target_sources(OpenSR_asi PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/opensr-amd.def)
endif()
# menu texts beside the kernels, as build_asi.sh stages them (<stage>/opensr-amd/lang)
add_custom_command(TARGET OpenSR_asi POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory ${STAGE}/opensr-amd/lang/fonts
    COMMAND ${Python3_EXECUTABLE} -I ${CMAKE_CURRENT_SOURCE_DIR}/build/make_lang.py ${STAGE}/opensr-amd/lang/English.txt ${CMAKE_CURRENT_SOURCE_DIR}/src/osr_opti_plugin.cpp
    COMMAND ${CMAKE_COMMAND} -E copy ${CMAKE_CURRENT_SOURCE_DIR}/lang/zh-CN.txt ${CMAKE_CURRENT_SOURCE_DIR}/lang/ja.txt
            ${CMAKE_CURRENT_SOURCE_DIR}/lang/ko.txt ${CMAKE_CURRENT_SOURCE_DIR}/lang/pt-BR.txt ${STAGE}/opensr-amd/lang
    COMMAND ${CMAKE_COMMAND} -E copy ${CMAKE_CURRENT_SOURCE_DIR}/lang/fonts/README.txt ${CMAKE_CURRENT_SOURCE_DIR}/lang/fonts/Noto-CJK-LICENSE.txt
            ${STAGE}/opensr-amd/lang/fonts
    VERBATIM)

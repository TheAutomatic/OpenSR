# SPDX-License-Identifier: GPL-3.0-or-later
# OpenSR.asi (legacy, hooks mode for OptiScaler 0.9.x): the runtime's sources built into an OptiScaler plugin (onr_asi hooks mode), beside OpenSrRuntime.dll.
# Added by runtime/CMakeLists.txt (option OSR_ASI_LEGACY); output <build>/stage/plugins/OpenSR.asi, kernels in stage/opensr.
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/common ${CMAKE_BINARY_DIR}/onr_asi)

set(RT ${CMAKE_CURRENT_SOURCE_DIR}/../runtime)
add_library(OpenSR_asi_legacy SHARED opensr/opensr_asi.cpp
    ${RT}/src/runtime.cpp ${RT}/src/model_k.cpp ${RT}/src/model_rrl.cpp ${RT}/src/d3d12.cpp ${RT}/src/vkc.cpp ${RT}/src/vkexec.cpp ${RT}/src/vk_host.cpp ${RT}/src/split.cpp
    ${RT}/src/weights.cpp ${RT}/src/weights_rrl.cpp ${RT}/src/dll_find.cpp)
target_include_directories(OpenSR_asi_legacy PRIVATE ${RT}/include ${RT}/src ${CMAKE_BINARY_DIR}/gen)
# vulkan-1, d3d12 and dxgi load on first use: the plugin loads inside OptiScaler's DllMain, before the game made a device
target_link_libraries(OpenSR_asi_legacy PRIVATE onr_asi Vulkan::Vulkan d3d12 dxgi shell32 ole32 bcrypt gdi32 delayimp)
target_link_options(OpenSR_asi_legacy PRIVATE /DELAYLOAD:vulkan-1.dll /DELAYLOAD:d3d12.dll /DELAYLOAD:dxgi.dll)
set_target_properties(OpenSR_asi_legacy PROPERTIES OUTPUT_NAME OpenSR SUFFIX ".asi"
    RUNTIME_OUTPUT_DIRECTORY ${STAGE}/plugins RUNTIME_OUTPUT_DIRECTORY_RELEASE ${STAGE}/plugins
    RUNTIME_OUTPUT_DIRECTORY_DEBUG ${STAGE}/plugins ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib-asi)
add_dependencies(OpenSR_asi_legacy rt_shaders rt_nop)
if(MSVC)
    target_compile_definitions(OpenSR_asi_legacy PRIVATE _CRT_SECURE_NO_WARNINGS OPENSR_BUILD)
    target_compile_options(OpenSR_asi_legacy PRIVATE /W4 /permissive- /wd4324 /fp:precise)
endif()

# NGX driver of the plugin, out of game: osr_asi_smoke <host dll> ... (asi/test)
add_executable(osr_asi_smoke test/osr_asi_smoke.cpp)
target_include_directories(osr_asi_smoke PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/common/include ${RT}/include)
target_link_libraries(osr_asi_smoke PRIVATE d3d12 dxgi)
set_target_properties(osr_asi_smoke PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${STAGE} RUNTIME_OUTPUT_DIRECTORY_RELEASE ${STAGE})

# the sidebar's language files (asi/common/lang) beside the kernels
add_custom_command(TARGET OpenSR_asi_legacy POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_directory ${CMAKE_CURRENT_SOURCE_DIR}/common/lang ${STAGE}/opensr/lang)


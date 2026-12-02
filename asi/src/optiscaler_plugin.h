// SPDX-License-Identifier: MIT
// Copyright (c) 2026 OptiScaler contributors
// Ported from OpenRR (asi/src/optiscaler_plugin.h).

#ifndef OPTISCALER_PLUGIN_H
#define OPTISCALER_PLUGIN_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C"
{
#endif

#define OPTI_PLUGIN_API_VERSION 3

    typedef struct OptiPlugin OptiPlugin;
    typedef void (*OptiDrawTabFn)(void* userData);

    typedef enum OptiLogLevel
    {
        OptiLog_Debug = 0,
        OptiLog_Info = 1,
        OptiLog_Warn = 2,
        OptiLog_Error = 3,
    } OptiLogLevel;

    typedef enum OptiProviderKind
    {
        OptiProvider_Ffx = 0,
        OptiProvider_FfxVk = 1,
        OptiProvider_FfxFg = 2,
        OptiProvider_FfxFgVk = 3,
        OptiProvider_Dlss = 4,
        OptiProvider_Dlssg = 5,
        OptiProvider_Dlssd = 6,
    } OptiProviderKind;

    typedef void* (*OptiGetProcFn)(void* userData, const char* exportName);

    typedef struct OptiPluginApi
    {
        uint32_t size;
        uint32_t version;

        bool (*RegisterTab)(OptiPlugin* plugin, const char* name, const char* description, OptiDrawTabFn draw,
                            void* userData);

        void (*Section)(const char* title);
        void (*Separator)(void);
        void (*SameLine)(void);
        void (*Spacing)(void);
        void (*Disabled)(bool disabled);
        void (*ItemTooltip)(const char* text);
        bool (*ItemDeactivatedAfterEdit)(void);

        void (*Text)(const char* text);
        void (*TextDisabled)(const char* text);
        void (*TextColored)(float r, float g, float b, float a, const char* text);

        bool (*Button)(const char* label);
        bool (*Checkbox)(const char* label, bool* value);
        bool (*SliderFloat)(const char* label, float* value, float min, float max, const char* format);
        bool (*SliderInt)(const char* label, int32_t* value, int32_t min, int32_t max, const char* format);
        bool (*Combo)(const char* label, int32_t* current, const char* const* items, int32_t itemCount,
                      const bool* itemDisabled);
        bool (*InputText)(const char* label, char* buffer, size_t bufferSize);
        bool (*ColorEdit)(const char* label, float* rgba, bool withAlpha);

        bool (*IsMenuOpen)(void);

        bool (*GetBool)(OptiPlugin* plugin, const char* key, bool defaultValue);
        int32_t (*GetInt)(OptiPlugin* plugin, const char* key, int32_t defaultValue);
        float (*GetFloat)(OptiPlugin* plugin, const char* key, float defaultValue);
        bool (*GetString)(OptiPlugin* plugin, const char* key, char* buffer, size_t bufferSize,
                          const char* defaultValue);

        void (*SetBool)(OptiPlugin* plugin, const char* key, bool value);
        void (*SetInt)(OptiPlugin* plugin, const char* key, int32_t value);
        void (*SetFloat)(OptiPlugin* plugin, const char* key, float value);
        void (*SetString)(OptiPlugin* plugin, const char* key, const char* value);
        void (*ResetValue)(OptiPlugin* plugin, const char* key);

        bool (*SaveSettings)(OptiPlugin* plugin);

        void (*Log)(OptiPlugin* plugin, OptiLogLevel level, const char* message);

        // Version 2
        bool (*ReInitUpscalers)(OptiPlugin* plugin);

        // Version 3
        bool (*RegisterProvider)(OptiPlugin* plugin, const char* name, OptiProviderKind kind, OptiGetProcFn getProc,
                                 void* userData);
    } OptiPluginApi;

#define OPTI_API_HAS(api, field)                                                                                       \
    ((api) != NULL && (api)->size >= offsetof(OptiPluginApi, field) + sizeof((api)->field) && (api)->field != NULL)

    typedef bool (*PFN_OptiPluginInit)(const OptiPluginApi* api, OptiPlugin* plugin);

#define OPTI_PLUGIN_INIT_NAME "OptiPluginInit"

#ifdef __cplusplus
}
#endif

#endif // OPTISCALER_PLUGIN_H

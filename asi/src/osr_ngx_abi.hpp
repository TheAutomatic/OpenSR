// SPDX-License-Identifier: GPL-3.0-or-later
// What opensr-amd.asi needs of the NGX calling convention, written from the values and layouts a host passes at run
// time (the same facts as OpenRR's asi/src/rr_ngx_abi.hpp and the legacy plugin's onr_asi/ngx.h), under the names the
// plugin's sources use. Only what the plugin and its tests touch is declared; the rest of a struct is padding of the
// right size. This file is ours and replaces the header of TheAutomatic's OpenSR asi-plugin branch.
#pragma once

#if defined(__GNUC__) && defined(__x86_64__)
#define OSR_NGX_MSABI __attribute__((ms_abi))
#else
#define OSR_NGX_MSABI
#endif

#include <cstddef>
#include <cstdint>

struct ID3D11Resource;
struct ID3D12Resource;

// result codes: 1 is success, failures carry 0xBAD in the top bits and a reason below
enum NVSDK_NGX_Result : uint32_t {
    NVSDK_NGX_Result_Success = 0x1,
    NVSDK_NGX_Result_Fail = 0xBAD00000,
    NVSDK_NGX_Result_FAIL_FeatureNotSupported = NVSDK_NGX_Result_Fail | 1,
    NVSDK_NGX_Result_FAIL_FeatureNotFound = NVSDK_NGX_Result_Fail | 4,
    NVSDK_NGX_Result_FAIL_InvalidParameter = NVSDK_NGX_Result_Fail | 5,
    NVSDK_NGX_Result_FAIL_NotInitialized = NVSDK_NGX_Result_Fail | 7,
    NVSDK_NGX_Result_FAIL_MissingInput = NVSDK_NGX_Result_Fail | 10,
    NVSDK_NGX_Result_FAIL_UnableToInitializeFeature = NVSDK_NGX_Result_Fail | 11,
};
#define NVSDK_NGX_FAILED(r) ((uint32_t(r) & 0xFFF00000u) == uint32_t(NVSDK_NGX_Result_Fail))
#define NVSDK_NGX_SUCCEED(r) (!NVSDK_NGX_FAILED(r))

enum NVSDK_NGX_Feature : int32_t {
    NVSDK_NGX_Feature_SuperSampling = 1,
    NVSDK_NGX_Feature_FrameGeneration = 11,
    NVSDK_NGX_Feature_RayReconstruction = 13,
};

enum NVSDK_NGX_Version : uint32_t { NVSDK_NGX_Version_API = 0x15 };

enum NVSDK_NGX_EngineType : int32_t {
    NVSDK_NGX_ENGINE_TYPE_CUSTOM = 0,
    NVSDK_NGX_ENGINE_TYPE_UNREAL = 1,
    NVSDK_NGX_ENGINE_TYPE_UNITY = 2,
    NVSDK_NGX_ENGINE_TYPE_OMNIVERSE = 3,
};

// the quality value a game puts in PerfQualityValue
enum NVSDK_NGX_PerfQuality_Value : int32_t {
    NVSDK_NGX_PerfQuality_Value_MaxPerf = 0,
    NVSDK_NGX_PerfQuality_Value_Balanced = 1,
    NVSDK_NGX_PerfQuality_Value_MaxQuality = 2,
    NVSDK_NGX_PerfQuality_Value_UltraPerformance = 3,
    NVSDK_NGX_PerfQuality_Value_UltraQuality = 4,
    NVSDK_NGX_PerfQuality_Value_DLAA = 5,
};

// render preset hint: 0 is the default, then A = 1 ... K = 11, L = 12, M = 13
enum : uint32_t {
    NVSDK_NGX_DLSS_Hint_Render_Preset_Default = 0,
    NVSDK_NGX_DLSS_Hint_Render_Preset_K = 11,
    NVSDK_NGX_DLSS_Hint_Render_Preset_L = 12,
    NVSDK_NGX_DLSS_Hint_Render_Preset_M = 13,
};

// DLSS.Feature.Create.Flags bits the plugin reads
enum : int32_t {
    NVSDK_NGX_DLSS_Feature_Flags_IsHDR = 1 << 0,
    NVSDK_NGX_DLSS_Feature_Flags_MVLowRes = 1 << 1,
    NVSDK_NGX_DLSS_Feature_Flags_MVJittered = 1 << 2,
    NVSDK_NGX_DLSS_Feature_Flags_DepthInverted = 1 << 3,
    NVSDK_NGX_DLSS_Feature_Flags_AutoExposure = 1 << 6,
};

enum NVSDK_NGX_Feature_Support_Result : int32_t {
    NVSDK_NGX_FeatureSupportResult_Supported = 0,
    NVSDK_NGX_FeatureSupportResult_AdapterUnsupported = 4,
    NVSDK_NGX_FeatureSupportResult_NotImplemented = 16,
};

// Init's common info: the DLL search paths first
struct NVSDK_NGX_PathListInfo {
    const wchar_t* const* Path;
    unsigned int Length;
};
struct NVSDK_NGX_FeatureCommonInfo {
    NVSDK_NGX_PathListInfo PathListInfo;
    void* InternalData;
    void* LoggingCallback;
    int32_t MinimumLoggingLevel;
    bool DisableOtherLoggingSinks;
};

struct NVSDK_NGX_FeatureDiscoveryInfo {
    NVSDK_NGX_Version SDKVersion;
    NVSDK_NGX_Feature FeatureID;
    alignas(8) uint8_t Identifier[32];   // application id or project description, not read
    const wchar_t* ApplicationDataPath;
    const NVSDK_NGX_FeatureCommonInfo* FeatureInfo;
};
static_assert(offsetof(NVSDK_NGX_FeatureDiscoveryInfo, ApplicationDataPath) == 40 &&
              offsetof(NVSDK_NGX_FeatureDiscoveryInfo, FeatureInfo) == 48, "discovery layout");

struct NVSDK_NGX_FeatureRequirement {
    NVSDK_NGX_Feature_Support_Result FeatureSupported;
    unsigned int MinHWArchitecture;
    char MinOSVersion[255];
};

struct NVSDK_NGX_Handle {
    unsigned int Id;
};

struct NVSDK_NGX_Parameter;

// the parameter block's table: MSVC lays out the overloaded Set / Get members in this order
struct NVSDK_NGX_ParameterVtbl {
    void (OSR_NGX_MSABI* SetVoidPointer)(NVSDK_NGX_Parameter*, const char*, void*);
    void (OSR_NGX_MSABI* SetD3d12Resource)(NVSDK_NGX_Parameter*, const char*, ID3D12Resource*);
    void (OSR_NGX_MSABI* SetD3d11Resource)(NVSDK_NGX_Parameter*, const char*, ID3D11Resource*);
    void (OSR_NGX_MSABI* SetI)(NVSDK_NGX_Parameter*, const char*, int);
    void (OSR_NGX_MSABI* SetUI)(NVSDK_NGX_Parameter*, const char*, unsigned int);
    void (OSR_NGX_MSABI* SetD)(NVSDK_NGX_Parameter*, const char*, double);
    void (OSR_NGX_MSABI* SetF)(NVSDK_NGX_Parameter*, const char*, float);
    void (OSR_NGX_MSABI* SetULL)(NVSDK_NGX_Parameter*, const char*, unsigned long long);
    NVSDK_NGX_Result (OSR_NGX_MSABI* GetVoidPointer)(const NVSDK_NGX_Parameter*, const char*, void**);
    NVSDK_NGX_Result (OSR_NGX_MSABI* GetD3d12Resource)(const NVSDK_NGX_Parameter*, const char*, ID3D12Resource**);
    NVSDK_NGX_Result (OSR_NGX_MSABI* GetD3d11Resource)(const NVSDK_NGX_Parameter*, const char*, ID3D11Resource**);
    NVSDK_NGX_Result (OSR_NGX_MSABI* GetI)(const NVSDK_NGX_Parameter*, const char*, int*);
    NVSDK_NGX_Result (OSR_NGX_MSABI* GetUI)(const NVSDK_NGX_Parameter*, const char*, unsigned int*);
    NVSDK_NGX_Result (OSR_NGX_MSABI* GetD)(const NVSDK_NGX_Parameter*, const char*, double*);
    NVSDK_NGX_Result (OSR_NGX_MSABI* GetF)(const NVSDK_NGX_Parameter*, const char*, float*);
    NVSDK_NGX_Result (OSR_NGX_MSABI* GetULL)(const NVSDK_NGX_Parameter*, const char*, unsigned long long*);
    void (OSR_NGX_MSABI* Reset)(NVSDK_NGX_Parameter*);
};

struct NVSDK_NGX_Parameter {
    const NVSDK_NGX_ParameterVtbl* vtbl;

    void Set(const char* n, void* v) { vtbl->SetVoidPointer(this, n, v); }
    void Set(const char* n, ID3D12Resource* v) { vtbl->SetD3d12Resource(this, n, v); }
    void Set(const char* n, ID3D11Resource* v) { vtbl->SetD3d11Resource(this, n, v); }
    void Set(const char* n, int v) { vtbl->SetI(this, n, v); }
    void Set(const char* n, unsigned int v) { vtbl->SetUI(this, n, v); }
    void Set(const char* n, double v) { vtbl->SetD(this, n, v); }
    void Set(const char* n, float v) { vtbl->SetF(this, n, v); }
    void Set(const char* n, unsigned long long v) { vtbl->SetULL(this, n, v); }

    NVSDK_NGX_Result Get(const char* n, void** v) const { return vtbl->GetVoidPointer(this, n, v); }
    NVSDK_NGX_Result Get(const char* n, ID3D12Resource** v) const { return vtbl->GetD3d12Resource(this, n, v); }
    NVSDK_NGX_Result Get(const char* n, ID3D11Resource** v) const { return vtbl->GetD3d11Resource(this, n, v); }
    NVSDK_NGX_Result Get(const char* n, int* v) const { return vtbl->GetI(this, n, v); }
    NVSDK_NGX_Result Get(const char* n, unsigned int* v) const { return vtbl->GetUI(this, n, v); }
    NVSDK_NGX_Result Get(const char* n, double* v) const { return vtbl->GetD(this, n, v); }
    NVSDK_NGX_Result Get(const char* n, float* v) const { return vtbl->GetF(this, n, v); }
    NVSDK_NGX_Result Get(const char* n, unsigned long long* v) const { return vtbl->GetULL(this, n, v); }

    void Reset() { vtbl->Reset(this); }
};
static_assert(sizeof(NVSDK_NGX_Parameter) == sizeof(void*), "the parameter block is a table pointer");
static_assert(sizeof(NVSDK_NGX_ParameterVtbl) == 17 * sizeof(void*), "eight setters, eight getters, Reset");

// Reading helpers: false when absent (the value is left as it was).
namespace osr::ngx {

inline bool get_uint(const NVSDK_NGX_Parameter* p, const char* key, unsigned int& v) {
    if (!p || !p->vtbl) return false;
    unsigned int x = 0;
    if (p->Get(key, &x) != NVSDK_NGX_Result_Success) {
        int i = 0;   // some games set sizes as int
        if (p->Get(key, &i) != NVSDK_NGX_Result_Success) return false;
        x = unsigned(i);
    }
    v = x;
    return true;
}

inline bool get_int(const NVSDK_NGX_Parameter* p, const char* key, int& v) {
    if (!p || !p->vtbl) return false;
    int x = 0;
    if (p->Get(key, &x) != NVSDK_NGX_Result_Success) {
        unsigned int u = 0;
        if (p->Get(key, &u) != NVSDK_NGX_Result_Success) return false;
        x = int(u);
    }
    v = x;
    return true;
}

inline bool get_float(const NVSDK_NGX_Parameter* p, const char* key, float& v) {
    if (!p || !p->vtbl) return false;
    float x = 0;
    if (p->Get(key, &x) == NVSDK_NGX_Result_Success) {
        v = x;
        return true;
    }
    double d = 0.0;
    if (p->Get(key, &d) == NVSDK_NGX_Result_Success) {
        v = static_cast<float>(d);
        return true;
    }
    return false;
}

// void* or ID3D12Resource*, whichever the game set
inline ID3D12Resource* get_d3d12(const NVSDK_NGX_Parameter* p, const char* key) {
    if (!p || !p->vtbl) return nullptr;
    void* v = nullptr;
    if (p->Get(key, &v) == NVSDK_NGX_Result_Success && v) return static_cast<ID3D12Resource*>(v);
    ID3D12Resource* r = nullptr;
    if (p->Get(key, &r) == NVSDK_NGX_Result_Success) return r;
    return nullptr;
}

}  // namespace osr::ngx

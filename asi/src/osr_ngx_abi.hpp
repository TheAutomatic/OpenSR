// SPDX-License-Identifier: MIT
// Ported from OpenRR (asi/src/rr_ngx_abi.hpp), adapted from DLSSNR-AMD (MIT, Copyright (c) 2026 mochizuki0323).
// Transcribed from NVIDIA NGX SDK headers for MinGW <-> MSVC ABI interoperability without SDK header dependencies.
#pragma once

#if defined(__GNUC__) && defined(__x86_64__)
#define OSR_NGX_MSABI __attribute__((ms_abi))
#else
#define OSR_NGX_MSABI
#endif

#include <cstddef>
#include <cstdint>

struct ID3D11Resource;
struct ID3D12Device;
struct ID3D12GraphicsCommandList;
struct ID3D12Resource;
struct IDXGIAdapter;

typedef enum NVSDK_NGX_Result
{
    NVSDK_NGX_Result_Success = 0x1,
    NVSDK_NGX_Result_Fail = 0xBAD00000,
    NVSDK_NGX_Result_FAIL_FeatureNotSupported = NVSDK_NGX_Result_Fail | 1,
    NVSDK_NGX_Result_FAIL_PlatformError = NVSDK_NGX_Result_Fail | 2,
    NVSDK_NGX_Result_FAIL_FeatureAlreadyExists = NVSDK_NGX_Result_Fail | 3,
    NVSDK_NGX_Result_FAIL_FeatureNotFound = NVSDK_NGX_Result_Fail | 4,
    NVSDK_NGX_Result_FAIL_InvalidParameter = NVSDK_NGX_Result_Fail | 5,
    NVSDK_NGX_Result_FAIL_ScratchBufferTooSmall = NVSDK_NGX_Result_Fail | 6,
    NVSDK_NGX_Result_FAIL_NotInitialized = NVSDK_NGX_Result_Fail | 7,
    NVSDK_NGX_Result_FAIL_UnsupportedInputFormat = NVSDK_NGX_Result_Fail | 8,
    NVSDK_NGX_Result_FAIL_RWFlagMissing = NVSDK_NGX_Result_Fail | 9,
    NVSDK_NGX_Result_FAIL_MissingInput = NVSDK_NGX_Result_Fail | 10,
    NVSDK_NGX_Result_FAIL_UnableToInitializeFeature = NVSDK_NGX_Result_Fail | 11,
    NVSDK_NGX_Result_FAIL_OutOfDate = NVSDK_NGX_Result_Fail | 12,
    NVSDK_NGX_Result_FAIL_OutOfGPUMemory = NVSDK_NGX_Result_Fail | 13,
    NVSDK_NGX_Result_FAIL_UnsupportedFormat = NVSDK_NGX_Result_Fail | 14,
    NVSDK_NGX_Result_FAIL_UnableToWriteToAppDataPath = NVSDK_NGX_Result_Fail | 15,
    NVSDK_NGX_Result_FAIL_UnsupportedParameter = NVSDK_NGX_Result_Fail | 16,
    NVSDK_NGX_Result_FAIL_Denied = NVSDK_NGX_Result_Fail | 17,
    NVSDK_NGX_Result_FAIL_NotImplemented = NVSDK_NGX_Result_Fail | 18,
} NVSDK_NGX_Result;

#define NVSDK_NGX_SUCCEED(value) (((value) & 0xFFF00000u) != NVSDK_NGX_Result_Fail)
#define NVSDK_NGX_FAILED(value) (((value) & 0xFFF00000u) == NVSDK_NGX_Result_Fail)

typedef enum NVSDK_NGX_Feature
{
    NVSDK_NGX_Feature_Reserved0 = 0,
    NVSDK_NGX_Feature_SuperSampling = 1,
    NVSDK_NGX_Feature_FrameGeneration = 11,
    NVSDK_NGX_Feature_RayReconstruction = 13,
    NVSDK_NGX_Feature_NeuralRendering = 18,
} NVSDK_NGX_Feature;

typedef enum NVSDK_NGX_Version
{
    NVSDK_NGX_Version_API = 0x0000015,
} NVSDK_NGX_Version;

typedef enum NVSDK_NGX_EngineType
{
    NVSDK_NGX_ENGINE_TYPE_CUSTOM = 0,
    NVSDK_NGX_ENGINE_TYPE_UNREAL = 1,
    NVSDK_NGX_ENGINE_TYPE_UNITY = 2,
    NVSDK_NGX_ENGINE_TYPE_OMNIVERSE = 3,
    NVSDK_NGX_ENGINE_COUNT = 4,
} NVSDK_NGX_EngineType;

typedef enum NVSDK_NGX_PerfQuality_Value
{
    NVSDK_NGX_PerfQuality_Value_MaxPerf = 0,
    NVSDK_NGX_PerfQuality_Value_Balanced = 1,
    NVSDK_NGX_PerfQuality_Value_MaxQuality = 2,
    NVSDK_NGX_PerfQuality_Value_UltraPerformance = 3,
    NVSDK_NGX_PerfQuality_Value_UltraQuality = 4,
    NVSDK_NGX_PerfQuality_Value_DLAA = 5,
} NVSDK_NGX_PerfQuality_Value;

typedef enum NVSDK_NGX_DLSS_Hint_Render_Preset
{
    NVSDK_NGX_DLSS_Hint_Render_Preset_Default = 0,
    NVSDK_NGX_DLSS_Hint_Render_Preset_K = 11,
    NVSDK_NGX_DLSS_Hint_Render_Preset_L = 12,
    NVSDK_NGX_DLSS_Hint_Render_Preset_M = 13,
} NVSDK_NGX_DLSS_Hint_Render_Preset;

typedef enum NVSDK_NGX_DLSS_Feature_Flags
{
    NVSDK_NGX_DLSS_Feature_Flags_IsInvalid = 1 << 31,
    NVSDK_NGX_DLSS_Feature_Flags_None = 0,
    NVSDK_NGX_DLSS_Feature_Flags_IsHDR = 1 << 0,
    NVSDK_NGX_DLSS_Feature_Flags_MVLowRes = 1 << 1,
    NVSDK_NGX_DLSS_Feature_Flags_MVJittered = 1 << 2,
    NVSDK_NGX_DLSS_Feature_Flags_DepthInverted = 1 << 3,
    NVSDK_NGX_DLSS_Feature_Flags_Reserved_0 = 1 << 4,
    NVSDK_NGX_DLSS_Feature_Flags_DoSharpening = 1 << 5,
    NVSDK_NGX_DLSS_Feature_Flags_AutoExposure = 1 << 6,
    NVSDK_NGX_DLSS_Feature_Flags_AlphaUpscaling = 1 << 7,
} NVSDK_NGX_DLSS_Feature_Flags;

typedef enum NVSDK_NGX_Feature_Support_Result
{
    NVSDK_NGX_FeatureSupportResult_Supported = 0,
    NVSDK_NGX_FeatureSupportResult_CheckNotPresent = 1,
    NVSDK_NGX_FeatureSupportResult_DriverVersionUnsupported = 2,
    NVSDK_NGX_FeatureSupportResult_AdapterUnsupported = 4,
    NVSDK_NGX_FeatureSupportResult_OSVersionBelowMinimumSupported = 8,
    NVSDK_NGX_FeatureSupportResult_NotImplemented = 16,
} NVSDK_NGX_Feature_Support_Result;

typedef enum NVSDK_NGX_Application_Identifier_Type
{
    NVSDK_NGX_Application_Identifier_Type_Application_Id = 0,
    NVSDK_NGX_Application_Identifier_Type_Project_Id = 1,
} NVSDK_NGX_Application_Identifier_Type;

typedef struct NVSDK_NGX_ProjectIdDescription
{
    const char* ProjectId;
    NVSDK_NGX_EngineType EngineType;
    const char* EngineVersion;
} NVSDK_NGX_ProjectIdDescription;

typedef struct NVSDK_NGX_Application_Identifier
{
    NVSDK_NGX_Application_Identifier_Type IdentifierType;
    union
    {
        NVSDK_NGX_ProjectIdDescription ProjectDesc;
        unsigned long long ApplicationId;
    } v;
} NVSDK_NGX_Application_Identifier;

typedef struct NVSDK_NGX_PathListInfo
{
    wchar_t const* const* Path;
    unsigned int Length;
} NVSDK_NGX_PathListInfo;

typedef struct NVSDK_NGX_LoggingInfo
{
    void* LoggingCallback;
    int MinimumLoggingLevel;
    bool DisableOtherLoggingSinks;
} NVSDK_NGX_LoggingInfo;

typedef struct NVSDK_NGX_FeatureCommonInfo
{
    NVSDK_NGX_PathListInfo PathListInfo;
    void* InternalData;
    NVSDK_NGX_LoggingInfo LoggingInfo;
} NVSDK_NGX_FeatureCommonInfo;

typedef struct NVSDK_NGX_FeatureDiscoveryInfo
{
    NVSDK_NGX_Version SDKVersion;
    NVSDK_NGX_Feature FeatureID;
    NVSDK_NGX_Application_Identifier Identifier;
    const wchar_t* ApplicationDataPath;
    const NVSDK_NGX_FeatureCommonInfo* FeatureInfo;
} NVSDK_NGX_FeatureDiscoveryInfo;

typedef struct NVSDK_NGX_FeatureRequirement
{
    NVSDK_NGX_Feature_Support_Result FeatureSupported;
    unsigned int MinHWArchitecture;
    char MinOSVersion[255];
} NVSDK_NGX_FeatureRequirement;

typedef struct NVSDK_NGX_Handle
{
    unsigned int Id;
} NVSDK_NGX_Handle;

struct NVSDK_NGX_Parameter;

// Exact MSVC 17-slot vtable layout (MSVC reverses each overloaded group in the vtable).
// Never call C++ virtual overloads directly across MinGW <-> MSVC boundary; always dispatch through this vtable.
struct NVSDK_NGX_ParameterVtbl
{
    void (OSR_NGX_MSABI* SetVoidPtr)(NVSDK_NGX_Parameter*, const char*, void*);
    void (OSR_NGX_MSABI* SetD3D12Resource)(NVSDK_NGX_Parameter*, const char*, ID3D12Resource*);
    void (OSR_NGX_MSABI* SetD3D11Resource)(NVSDK_NGX_Parameter*, const char*, ID3D11Resource*);
    void (OSR_NGX_MSABI* SetInt)(NVSDK_NGX_Parameter*, const char*, int);
    void (OSR_NGX_MSABI* SetUInt)(NVSDK_NGX_Parameter*, const char*, unsigned int);
    void (OSR_NGX_MSABI* SetDouble)(NVSDK_NGX_Parameter*, const char*, double);
    void (OSR_NGX_MSABI* SetFloat)(NVSDK_NGX_Parameter*, const char*, float);
    void (OSR_NGX_MSABI* SetULL)(NVSDK_NGX_Parameter*, const char*, unsigned long long);

    NVSDK_NGX_Result (OSR_NGX_MSABI* GetVoidPtr)(const NVSDK_NGX_Parameter*, const char*, void**);
    NVSDK_NGX_Result (OSR_NGX_MSABI* GetD3D12Resource)(const NVSDK_NGX_Parameter*, const char*, ID3D12Resource**);
    NVSDK_NGX_Result (OSR_NGX_MSABI* GetD3D11Resource)(const NVSDK_NGX_Parameter*, const char*, ID3D11Resource**);
    NVSDK_NGX_Result (OSR_NGX_MSABI* GetInt)(const NVSDK_NGX_Parameter*, const char*, int*);
    NVSDK_NGX_Result (OSR_NGX_MSABI* GetUInt)(const NVSDK_NGX_Parameter*, const char*, unsigned int*);
    NVSDK_NGX_Result (OSR_NGX_MSABI* GetDouble)(const NVSDK_NGX_Parameter*, const char*, double*);
    NVSDK_NGX_Result (OSR_NGX_MSABI* GetFloat)(const NVSDK_NGX_Parameter*, const char*, float*);
    NVSDK_NGX_Result (OSR_NGX_MSABI* GetULL)(const NVSDK_NGX_Parameter*, const char*, unsigned long long*);

    void (OSR_NGX_MSABI* Reset)(NVSDK_NGX_Parameter*);
};

struct NVSDK_NGX_Parameter
{
    const NVSDK_NGX_ParameterVtbl* vtbl;

    void Set(const char* n, void* v)                { vtbl->SetVoidPtr(this, n, v); }
    void Set(const char* n, ID3D12Resource* v)      { vtbl->SetD3D12Resource(this, n, v); }
    void Set(const char* n, ID3D11Resource* v)      { vtbl->SetD3D11Resource(this, n, v); }
    void Set(const char* n, int v)                  { vtbl->SetInt(this, n, v); }
    void Set(const char* n, unsigned int v)         { vtbl->SetUInt(this, n, v); }
    void Set(const char* n, double v)               { vtbl->SetDouble(this, n, v); }
    void Set(const char* n, float v)                { vtbl->SetFloat(this, n, v); }
    void Set(const char* n, unsigned long long v)   { vtbl->SetULL(this, n, v); }

    NVSDK_NGX_Result Get(const char* n, void** v) const               { return vtbl->GetVoidPtr(this, n, v); }
    NVSDK_NGX_Result Get(const char* n, ID3D12Resource** v) const     { return vtbl->GetD3D12Resource(this, n, v); }
    NVSDK_NGX_Result Get(const char* n, ID3D11Resource** v) const     { return vtbl->GetD3D11Resource(this, n, v); }
    NVSDK_NGX_Result Get(const char* n, int* v) const                 { return vtbl->GetInt(this, n, v); }
    NVSDK_NGX_Result Get(const char* n, unsigned int* v) const        { return vtbl->GetUInt(this, n, v); }
    NVSDK_NGX_Result Get(const char* n, double* v) const              { return vtbl->GetDouble(this, n, v); }
    NVSDK_NGX_Result Get(const char* n, float* v) const               { return vtbl->GetFloat(this, n, v); }
    NVSDK_NGX_Result Get(const char* n, unsigned long long* v) const  { return vtbl->GetULL(this, n, v); }

    void Reset() { vtbl->Reset(this); }
};

static_assert(sizeof(NVSDK_NGX_Parameter) == sizeof(void*),
              "NVSDK_NGX_Parameter must be a single vtable pointer");
static_assert(sizeof(NVSDK_NGX_ParameterVtbl) == 17 * sizeof(void*),
              "NVSDK_NGX_ParameterVtbl must have exactly 17 slots");

namespace osr::ngx {

inline bool get_uint(const NVSDK_NGX_Parameter* p, const char* key, unsigned int& out) {
    if (!p || !p->vtbl) return false;
    unsigned int u = 0;
    if (p->Get(key, &u) == NVSDK_NGX_Result_Success) { out = u; return true; }
    int s = 0;
    if (p->Get(key, &s) == NVSDK_NGX_Result_Success) { out = static_cast<unsigned int>(s); return true; }
    return false;
}

inline bool get_int(const NVSDK_NGX_Parameter* p, const char* key, int& out) {
    if (!p || !p->vtbl) return false;
    int s = 0;
    if (p->Get(key, &s) == NVSDK_NGX_Result_Success) { out = s; return true; }
    unsigned int u = 0;
    if (p->Get(key, &u) == NVSDK_NGX_Result_Success) { out = static_cast<int>(u); return true; }
    return false;
}

inline bool get_float(const NVSDK_NGX_Parameter* p, const char* key, float& out) {
    if (!p || !p->vtbl) return false;
    float f = 0.0f;
    if (p->Get(key, &f) == NVSDK_NGX_Result_Success) { out = f; return true; }
    double d = 0.0;
    if (p->Get(key, &d) == NVSDK_NGX_Result_Success) { out = static_cast<float>(d); return true; }
    return false;
}

inline ID3D12Resource* get_d3d12(const NVSDK_NGX_Parameter* p, const char* key) {
    if (!p || !p->vtbl) return nullptr;
    ID3D12Resource* r = nullptr;
    if (p->Get(key, &r) == NVSDK_NGX_Result_Success && r) return r;
    void* vp = nullptr;
    if (p->Get(key, &vp) == NVSDK_NGX_Result_Success && vp) return static_cast<ID3D12Resource*>(vp);
    return nullptr;
}

}  // namespace osr::ngx

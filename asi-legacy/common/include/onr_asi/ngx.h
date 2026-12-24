// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 OpenNR
//
// The part of the NGX interface the plugins meet at OptiScaler's NVSDK_NGX_* exports, declared here from the
// interface's published shape (values, key strings, the parameter object's virtual table order), without the SDK.
#pragma once
#include <cstdint>

struct ID3D11Resource;
struct ID3D12Resource;
struct ID3D12Device;
struct ID3D12GraphicsCommandList;

namespace onr_asi::ngx {

using Result = uint32_t;
constexpr Result kSuccess = 0x1;
constexpr Result kFail = 0xBAD00000;
constexpr Result kFeatureNotSupported = kFail | 1;
constexpr Result kFeatureNotFound = kFail | 4;
constexpr Result kInvalidParameter = kFail | 5;
constexpr Result kUnableToInitializeFeature = kFail | 11;
inline bool failed(Result r) { return (r & 0xFFF00000u) == kFail; }

enum Feature : int {
    kSuperSampling = 1,
    kFrameGeneration = 11,
    kRayReconstruction = 13,
};

enum CreateFlags : int {
    kFlagIsHdr = 1 << 0,
    kFlagMvLowRes = 1 << 1,
    kFlagMvJittered = 1 << 2,
    kFlagDepthInverted = 1 << 3,
    kFlagAutoExposure = 1 << 6,
};

enum PerfQuality : int { kMaxPerf = 0, kBalanced = 1, kMaxQuality = 2, kUltraPerformance = 3, kUltraQuality = 4, kDlaa = 5 };
// DLSS render preset hints: 0 = default, A = 1 ... K = 11, L = 12, M = 13
enum Preset : int { kPresetDefault = 0, kPresetK = 11, kPresetL = 12, kPresetM = 13 };
enum EngineType : int { kEngineCustom = 0, kEngineUnreal = 1, kEngineUnity = 2, kEngineOmniverse = 3 };

struct Handle {
    unsigned int Id;
};

// Same virtual functions in the same order as the interface (MSVC lays overloads out by declaration, so the order is
// the contract).
struct Parameter {
    virtual void Set(const char* name, unsigned long long v) = 0;
    virtual void Set(const char* name, float v) = 0;
    virtual void Set(const char* name, double v) = 0;
    virtual void Set(const char* name, unsigned int v) = 0;
    virtual void Set(const char* name, int v) = 0;
    virtual void Set(const char* name, ID3D11Resource* v) = 0;
    virtual void Set(const char* name, ID3D12Resource* v) = 0;
    virtual void Set(const char* name, void* v) = 0;
    virtual Result Get(const char* name, unsigned long long* v) const = 0;
    virtual Result Get(const char* name, float* v) const = 0;
    virtual Result Get(const char* name, double* v) const = 0;
    virtual Result Get(const char* name, unsigned int* v) const = 0;
    virtual Result Get(const char* name, int* v) const = 0;
    virtual Result Get(const char* name, ID3D11Resource** v) const = 0;
    virtual Result Get(const char* name, ID3D12Resource** v) const = 0;
    virtual Result Get(const char* name, void** v) const = 0;
    virtual void Reset() = 0;
};

struct PathListInfo {
    const wchar_t* const* Path;
    unsigned int Length;
};
struct FeatureCommonInfo {
    PathListInfo PathListInfo;
    void* InternalData;
};

// Reading helpers: false when absent (the value is left as it was).
bool get_uint(const Parameter* p, const char* key, unsigned int& v);
bool get_int(const Parameter* p, const char* key, int& v);
bool get_float(const Parameter* p, const char* key, float& v);
ID3D12Resource* get_d3d12(const Parameter* p, const char* key);   // void* or ID3D12Resource*, whichever the game set

// The runtime's Init export has no feature info (only the SDK lib's Init does).
using PfnInit = Result(__cdecl*)(unsigned long long app_id, const wchar_t* data_path, ID3D12Device* device, int sdk_version);
using PfnInitExt = Result(__cdecl*)(unsigned long long app_id, const wchar_t* data_path, ID3D12Device* device,
                                    int sdk_version, const FeatureCommonInfo* info);
using PfnInitProject = Result(__cdecl*)(const char* project_id, int engine, const char* engine_version, const wchar_t* data_path,
                                        ID3D12Device* device, const FeatureCommonInfo* info, int sdk_version);
// OptiScaler's extra NVSDK_NGX_D3D12_Init_ProjectID export (not in NVIDIA's SDK) puts the SDK version before the info.
using PfnInitProjectId = Result(__cdecl*)(const char* project_id, int engine, const char* engine_version, const wchar_t* data_path,
                                          ID3D12Device* device, int sdk_version, const FeatureCommonInfo* info);
using PfnCreate = Result(__cdecl*)(ID3D12GraphicsCommandList* list, int feature, Parameter* params, Handle** handle);
using PfnEvaluate = Result(__cdecl*)(ID3D12GraphicsCommandList* list, const Handle* handle, Parameter* params, void* callback);
using PfnRelease = Result(__cdecl*)(Handle* handle);
using PfnShutdown = Result(__cdecl*)();
// The SDK lib passes a pointer that receives the remaining init count.
using PfnShutdown1 = Result(__cdecl*)(ID3D12Device* device, unsigned int* remaining);

}  // namespace onr_asi::ngx

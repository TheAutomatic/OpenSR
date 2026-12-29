// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Cold-path stack-headroom guard for small-stack fiber callers and one-shot d3d12.dll pinning.
// Zero steady-state per-frame overhead (never invoked on hot per-frame evaluation paths).
#pragma once
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <atomic>
#include <cstdint>
#include <exception>
#include <optional>
#include <type_traits>
#include <utility>

namespace osr {

inline HMODULE pin_d3d12_module() noexcept {
    static std::atomic<HMODULE> pinned{nullptr};
    if (HMODULE m = pinned.load(std::memory_order_acquire)) return m;
    HMODULE mod = nullptr;
    if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_PIN, L"d3d12.dll", &mod) && mod) {
        pinned.store(mod, std::memory_order_release);
        return mod;
    }
    return GetModuleHandleW(L"d3d12.dll");
}

inline size_t current_stack_headroom() noexcept {
    using PfnStackLimits = VOID(WINAPI*)(PULONG_PTR, PULONG_PTR);
    static const PfnStackLimits pfn = []() noexcept -> PfnStackLimits {
        HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
        return k32 ? reinterpret_cast<PfnStackLimits>(reinterpret_cast<void*>(GetProcAddress(k32, "GetCurrentThreadStackLimits"))) : nullptr;
    }();
    if (!pfn) return ~size_t(0);
    ULONG_PTR low = 0, high = 0;
    pfn(&low, &high);
    const uintptr_t sp = reinterpret_cast<uintptr_t>(&low);
    return (sp > low && sp <= high) ? size_t(sp - low) : 0;
}

namespace detail {
#ifdef OPENSR_TEST_HOOKS
inline std::atomic<bool>& force_thread_fail() noexcept {
    static std::atomic<bool> flag{false};
    return flag;
}
#endif
inline HANDLE spawn_worker(LPTHREAD_START_ROUTINE entry, LPVOID arg, size_t reserve_bytes) noexcept {
#ifdef OPENSR_TEST_HOOKS
    if (force_thread_fail().load(std::memory_order_acquire)) return nullptr;
#endif
    return CreateThread(nullptr, reserve_bytes, entry, arg, STACK_SIZE_PARAM_IS_A_RESERVATION, nullptr);
}
}  // namespace detail

template <class Fn>
auto with_stack_headroom(Fn&& fn, size_t min_bytes = 512u * 1024u, size_t reserve_bytes = 2u << 20)
    -> decltype(fn()) {
    using Ret = decltype(fn());
    if (current_stack_headroom() >= min_bytes) return fn();

    if constexpr (std::is_void_v<Ret>) {
        struct Runner {
            Fn* fn;
            std::exception_ptr ep;
            static DWORD WINAPI entry(LPVOID p) noexcept {
                auto* r = static_cast<Runner*>(p);
                try { (*r->fn)(); } catch (...) { r->ep = std::current_exception(); }
                return 0;
            }
        } r{&fn, nullptr};
        HANDLE th = detail::spawn_worker(&Runner::entry, &r, reserve_bytes);
        if (!th) return fn();
        WaitForSingleObject(th, INFINITE);
        CloseHandle(th);
        if (r.ep) std::rethrow_exception(r.ep);
    } else {
        struct Runner {
            Fn* fn;
            std::optional<Ret> out;
            std::exception_ptr ep;
            static DWORD WINAPI entry(LPVOID p) noexcept {
                auto* r = static_cast<Runner*>(p);
                try { r->out.emplace((*r->fn)()); } catch (...) { r->ep = std::current_exception(); }
                return 0;
            }
        } r{&fn, std::nullopt, nullptr};
        HANDLE th = detail::spawn_worker(&Runner::entry, &r, reserve_bytes);
        if (!th) return fn();
        WaitForSingleObject(th, INFINITE);
        CloseHandle(th);
        if (r.ep) std::rethrow_exception(r.ep);
        return std::move(*r.out);
    }
}

}  // namespace osr
#else
namespace osr {
inline void pin_d3d12_module() noexcept {}
template <class Fn> auto with_stack_headroom(Fn&& fn, size_t = 0, size_t = 0) -> decltype(fn()) { return fn(); }
}  // namespace osr
#endif

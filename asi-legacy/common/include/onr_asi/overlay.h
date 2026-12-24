// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 OpenNR
//
// The plugin's own on-screen parts: a sidebar beside OptiScaler's menu (ImGui, opened and closed with OptiScaler's
// menu key, Insert by default, and with [Overlay] PanelKey, Ctrl+F10 by default) with the plugin's on / off, its
// state and its options, and short notices (the plugin took the feature, handed it back to OptiScaler and why).
// It does not use OptiScaler's menu, so it works the same in any OptiScaler.
//
// How it draws: the Present of the real DXGI swapchain is hooked (found once through a 16x16 throwaway swapchain,
// which OptiScaler treats as an overlay and leaves alone). Right before the real Present, after OptiScaler and the
// game drew everything, the sidebar is drawn on the swapchain's own queue (src/sidebar.cpp). Nothing is drawn while
// it is hidden. D3D12 swapchains only (a D3D11 one is left alone).
//
// Several of our plugins in one game share one column beside OptiScaler's menu (OpenSR above OpenFG).
#pragma once
#include "asi.h"

#include <string>
#include <vector>

struct ID3D12Device;

// Marks a text the sidebar translates (tools/make_lang.py collects these and the shell's own tr() texts).
#define ONR_T(text) text

namespace onr_asi::ui {

// One setting of the sidebar, saved in <name>.ini as words[value]. Two words "true" / "false" (either order) show as
// a checkbox, more as a list.
struct Option {
    std::string label;                // "Preset"
    std::string section, key;         // where it lives in the plugin's ini
    std::vector<std::string> words;   // the ini words, in the list's order
    std::vector<std::string> shown;   // what the list shows for each word (empty: the words)
    int value = 0;                    // index used when the ini has none of the words
    std::string note;                 // shown under it, optional
    std::string tip;                  // tooltip, optional
    int needs = -1;                   // greyed out unless this option (a checkbox) is on
};

// Reads [Overlay] of the plugin ini (Enabled, Notifications, PanelKey, MenuKey, Position, Scale, NoticeSeconds,
// Language, Theme) and [General] Active. The shell calls it before Mod::start.
void start();
// Adds an option (from Mod::start); its value is read from the ini now. Returns its id.
int add_option(const Option& o);
int option(int id);                                // current index, any thread
std::string option_word(int id);                   // current ini word, any thread
void on_change(void (*fn)(int id, int value));     // called after an option changed and was saved (present thread)
// The sidebar's state lines, any thread: '\n' between lines; "Label\tValue" lines show as a table. A value starting
// with '!' shows as a warning, '+' as good, '~' as work in progress. Labels and whole values are translated.
void set_status(const std::string& lines);
// A notice shown for a few seconds (and logged).
void notify(const char* fmt, ...);
// Hooks Present once (needs the game's device for the throwaway swapchain; outside the loader lock). The NGX hooks
// call it at NGX Init and at the first Create of the mod's feature; a mod with other entry points calls it itself.
void attach(ID3D12Device* device);
bool attached();

}  // namespace onr_asi::ui

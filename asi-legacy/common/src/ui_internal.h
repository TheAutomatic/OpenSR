// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 OpenNR
// Between the shell's on-screen parts: overlay.cpp (options, status, notices, the Present hooks), sidebar.cpp (the
// ImGui sidebar and its composite), input_guard.cpp (the game's input while the sidebar is open), opti_menu.cpp.
#pragma once
#include "onr_asi/overlay.h"

#include <cstdint>
#include <string>
#include <vector>

struct IDXGISwapChain;
struct ID3D12CommandQueue;

namespace onr_asi::ui {

// ---- overlay.cpp ----
struct Config {
    bool notices = true;
    int menu_key = -1;              // -1: OptiScaler's [Menu] ShortcutKey; 0: none
    int panel_key = 0;              // a second key of its own (Ctrl+F10)
    bool pass_menu_key = true;      // OptiScaler's key reaches the game's input path while the sidebar holds it
    int corner = 1;                 // notices: bit 0 right, bit 1 bottom
    int seconds = 5;
    int idle_ms = 5000;             // the sidebar's GPU objects go after this long hidden
    float scale = 1.0f, text_scale = 1.0f;
    int theme = 0;
    std::string language;           // "" English, "auto", or a file name in lang\ .
    std::string lang_dir;           // <host>\<mod name lowercase>\lang, UTF-8
};
const Config& config();
void set_config_value(const char* key, const std::string& value);   // [Overlay] key = value, saved

struct OptView {
    int id = 0, value = 0;
    bool usable = true;   // false while the option it needs is off
    Option o;
};
struct Snapshot {
    std::string status, notice;
    bool notice_on = false;
    std::vector<OptView> opts;
};
Snapshot snapshot();
bool notice_on();
void choose(int id, int value);   // from the sidebar: saved, on_change called
void turn(bool on);               // the sidebar's on / off: saved as [General] Active
void inject(int code);            // a key sent through OnrAsiKey (tests)...
bool take_injected(int& code);    // ...read by the sidebar

// ---- opti_menu.cpp ----
int optiscaler_menu_key();
float optiscaler_menu_scale(float display_h);

// ---- sidebar.cpp ----
// One Present of a D3D12 swapchain on queue q (AddRef'd by the caller, released by it), before the real Present.
void sidebar_present(IDXGISwapChain* sc, ID3D12CommandQueue* q);
void sidebar_colour_space(IDXGISwapChain* sc, int space);
bool sidebar_visible();

// ---- input_guard.cpp ----
namespace input {
struct State {
    uint32_t keys[8] = {};          // virtual keys down (raw, not what the game's hooks say)
    int mouse_x = 0, mouse_y = 0;   // in the game window's client pixels
    uint32_t client_w = 0, client_h = 0, buttons = 0;
    int32_t wheel = 0;
    uint32_t chars[64] = {}, chars_written = 0;
    bool cursor_shown = false, have_window = false;
};
void hold(bool open, int pass_key);   // the sidebar opened / closed: the game's input is held while open
State state();
bool raw_down(int vk);                // the key's real state, past any hook of user32 (ours, OptiScaler's, the game's)
}  // namespace input

}  // namespace onr_asi::ui

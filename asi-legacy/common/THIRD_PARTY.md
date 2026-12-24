# Third-party code in onr_asi

- `minhook/`: MinHook 1.3.4 (https://github.com/TsudaKageyu/minhook, tag v1.3.4), unchanged sources.
  BSD 2-Clause, Copyright (C) 2009-2017 Tsuda Kageyu; Hacker Disassembler Engine (HDE32/HDE64) by Vyacheslav Patkov,
  BSD 2-Clause. Full text in `minhook/LICENSE.txt`; binary distributions must carry it.

- `imgui/`: Dear ImGui 1.92.0 WIP (19191), core and D3D12 renderer backend, unchanged upstream files as AMD FidelityFX
  SDK v2.4.0 ships them (`Kits/OpenSource/imgui`); `imconfig.h` is ours. MIT, Copyright (c) 2014-2025 Omar Cornut.
  Full text in `imgui/LICENSE.txt`; binary distributions must carry it.

- The sidebar, from OpenRR-ASI by TheAutomatic (https://github.com/TheAutomatic/OpenRR-ASI, branch `asi-plugin`,
  967649d), MIT, adapted here: `src/sidebar.cpp` (from `asi/src/rr_pe_menu.cpp`: the ImGui menu, its style and themes,
  fonts, docking beside OptiScaler's menu, the D3D12 composite in SDR / HDR10 PQ / scRGB), `src/input_guard.cpp` (from
  `asi/src/rr_pe_control.cpp`: the game's input held while it is open), `src/opti_menu.cpp` (from
  `asi/src/rr_pe_config.cpp`: OptiScaler's menu key and scale), `src/lang.hpp` (from `asi/src/rr_lang.hpp`: the language
  files) and `tools/make_lang.py` (from `asi/build/make_lang.py`). Those files of OpenRR-ASI are themselves adapted from
  DLSSNR-AMD (`windows/src/pe/`), MIT, Copyright (c) 2026 mochizuki0323:

  ```text
  MIT License

  Copyright (c) 2026 mochizuki0323

  Permission is hereby granted, free of charge, to any person obtaining a copy
  of this software and associated documentation files (the "Software"), to deal
  in the Software without restriction, including without limitation the rights
  to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
  copies of the Software, and to permit persons to whom the Software is
  furnished to do so, subject to the following conditions:

  The above copyright notice and this permission notice shall be included in all
  copies or substantial portions of the Software.

  THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
  IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
  FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
  AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
  LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
  OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
  SOFTWARE.
  ```

  OpenRR-ASI's own notice (MIT License, Copyright (c) 2026 OpenNR, the repository's `LICENSE`) has the same text.

- The sidebar's text font is the player's own Segoe UI (else Arial, Tahoma, or ImGui's built-in ProggyClean); Chinese,
  Japanese and Korean letters come from the Windows CJK fonts. No font file is shipped.

- `../../runtime/src/aco_pal.hpp` (built into the plugin): adapted from DLSSNR-AMD's `nr_pal_binary.hpp`, MIT,
  Copyright (c) 2026 mochizuki0323; full text in `runtime/THIRD_PARTY.md`.

These components keep their own licenses, which are compatible with the GPLv3. Everything else in this folder is
ours, GPL-3.0-or-later (`LICENSE`).

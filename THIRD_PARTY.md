# Third-Party Notices and Licenses

OpenSR-ASI (`opensr-amd.asi`) is derived from upstream OpenSR under the named
MIT permission grant in `MIT-PERMISSION.md`, distributed in this repository
under the **PolyForm Noncommercial License 1.0.0** (see `LICENSE` and `NOTICE`),
and incorporates or adapts the following upstream and third-party software
components:

---

## 1. Upstream OpenSR & Named MIT Permission (`MIT-PERMISSION.md`)

Upstream project: [OpenNeuralRendering/OpenSR](https://github.com/OpenNeuralRendering/OpenSR) (Matheus Ferreira / OpenNR).
Used, modified, and sublicensed by `TheAutomatic` under MIT terms pursuant to
`MIT-PERMISSION.md` (kept unmodified verbatim below and in `MIT-PERMISSION.md`).
This named grant applies solely to `mochizuki0323` and `TheAutomatic` and does
not grant MIT or commercial rights to third parties from this repository;
everyone else receives unmodified upstream OpenSR under upstream's
`GPL-3.0-or-later` license.

```text
# Permission under MIT terms

The OpenNR project, copyright holder of OpenSR, grants mochizuki0323 (DLSSNR-AMD) and TheAutomatic (OpenRR-ASI and
related projects) permission to use, copy, modify, merge, publish, distribute, sublicense and/or sell the code of OpenSR,
including the versions released under GPL-3.0-or-later, under the terms of the MIT License below. The copyright notice
and this permission notice must be kept in all copies or substantial portions. This grant is to these two only; everyone
else receives the code under the license in [`LICENSE`](LICENSE).

Date: 2026-11-30

---

MIT License

Copyright (c) 2026 OpenNR

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

---

## 2. OpenRR-ASI & DLSSNR-AMD ASI Shell / PAL Binary Parser

Components ported/adapted from [TheAutomatic/OpenRR-ASI](https://github.com/TheAutomatic/OpenRR-ASI) (`asi-plugin`) and [mochizuki0323/DLSSNR-AMD](https://gitlab.com/mochizuki0323/DLSSNR-AMD):
- `runtime/src/aco_pal.hpp`: adapted from DLSSNR-AMD's `windows/src/core/nr_pal_binary.hpp` (mochizuki0323), MIT License (also preserved in `runtime/THIRD_PARTY.md`).
- `runtime/src/path_u8.hpp`: UTF-8 wide Win32 path helpers, ported from OpenRR-ASI (originally adapted from DLSSNR-AMD), MIT License.
- `runtime/src/split.cpp`, `runtime/src/split.hpp`: OpenRR command-list split, adapted from DLSSNR-AMD (mochizuki0323), MIT License; see `runtime/THIRD_PARTY.md`.
- `asi/src/osr_ngx_abi.hpp`: MinGW/MSVC `NVSDK_NGX_Parameter` 17-slot vtable ABI (clean-room declarations for binary interoperability without NVIDIA SDK header dependencies), ported from OpenRR-ASI (originally adapted from DLSSNR-AMD), MIT License.
- `asi/src/osr_lang.hpp`, `asi/src/osr_opti_plugin.{hpp,cpp}`, `asi/src/osr_asi_main.cpp`, `asi/build/vulkan_lazy.sh`, `asi/build/make_lang.py`, `asi/build/build_asi.sh`, and `create_carrier_root_signature()` in `runtime/src/d3d12.cpp`: ported/adapted from OpenRR-ASI and DLSSNR-AMD.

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

---

## 3. OptiScaler Plugin SDK (`asi/src/optiscaler_plugin.h`)

Upstream project: [optiscaler/OptiScaler](https://github.com/optiscaler/OptiScaler) (`plugin_sdk/optiscaler_plugin.h`, Plugin API v3).

```text
MIT License

Copyright (c) 2026 OptiScaler contributors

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

---

## 4. MinHook (`asi/third_party/minhook/`)

MinHook 1.3.4 (Tsuda Kageyu) with the Hacker Disassembler Engine (Vyacheslav Patkov), BSD 2-Clause.
Full license text in `asi/third_party/minhook/LICENSE.txt`.

```text
MinHook - The Minimalistic API Hooking Library for x64/x86
Copyright (C) 2009-2017 Tsuda Kageyu.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:

 1. Redistributions of source code must retain the above copyright
    notice, this list of conditions and the following disclaimer.
 2. Redistributions in binary form must reproduce the above copyright
    notice, this list of conditions and the following disclaimer in the
    documentation and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED
TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A
PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER
OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

---

## 5. Khronos Vulkan-Headers (`asi/third_party/vulkan/include/`)

Copyright 2015-2026 The Khronos Group Inc. Dual-licensed under `Apache-2.0 OR MIT` (full Apache-2.0 text at <https://opensource.org/licenses/Apache-2.0>, MIT text below):

```text
MIT License

Copyright 2015-2026 The Khronos Group Inc.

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

---

## 6. Mesa RADV / ACO (build-time ACO records)

The ACO records shipped beside the kernels are machine code built from our SPIR-V
by Mesa's ACO compiler (RADV, MIT License); no Mesa source is in this repository.

---

## 7. Noto Sans CJK SC (`opensr-amd/lang/fonts/NotoSansCJKsc-Regular.ttf`)

Optional menu CJK glyph coverage (`zh-CN`, `ja`, `ko`) uses Google Noto Sans CJK SC,
licensed under the SIL Open Font License, Version 1.1.
Full license text in `asi/lang/fonts/Noto-CJK-LICENSE.txt`.

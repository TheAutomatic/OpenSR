<div align="center">
  <h1>OpenSR-ACO</h1>
  <p>Plugin DLSS Super Resolution para AMD Radeon (Edição RDNA 4 Pure-ACO)</p>
  <p>
    <a href="https://github.com/TheAutomatic/OpenSR-ACO/releases"><img src="https://img.shields.io/github/v/release/TheAutomatic/OpenSR-ACO?include_prereleases&label=Release&color=007ec6" alt="Release" /></a>
    <a href="https://github.com/TheAutomatic/OpenSR-ACO/releases"><img src="https://img.shields.io/github/downloads/TheAutomatic/OpenSR-ACO/total?label=Downloads&color=4c1" alt="Downloads" /></a>
    <img src="https://img.shields.io/badge/Platform-Windows%20x64-555555" alt="Platform: Windows x64" />
    <img src="https://img.shields.io/badge/GPU-AMD%20RDNA%204%20(ACO)%20%7C%20RDNA%203%2F3.5-ED1C24" alt="GPU: AMD RDNA 4 (ACO) | RDNA 3/3.5" />
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-PolyForm%20Noncommercial-007ec6" alt="License: PolyForm Noncommercial" /></a>
  </p>
  <p><a href="README.md">简体中文</a> · <a href="README.en.md">English</a> · <strong>Português (Brasil)</strong></p>
</div>

> [!IMPORTANT]
> **Código disponível · Totalmente gratuito · Proibida revenda ou remoção de créditos**
> - **Licença gratuita e não comercial**: O código, o ferramental de build/empacotamento ACO offline e os binários compilados escritos ou modificados por `TheAutomatic` neste repositório são licenciados sob a **[PolyForm Noncommercial License 1.0.0](LICENSE)** apenas para uso pessoal e não comercial — **revenda comercial, pacotes/grupos/downloads pagos e serviços pagos de instalação ou ajuste são estritamente proibidos** (se você pagou por este software, peça reembolso imediatamente!).
> - **Créditos obrigatórios em forks**: Modificações não comerciais e distribuições derivadas DEVEM cumprir o **[NOTICE](NOTICE)** — você pode creditar suas próprias alterações, mas DEVE preservar os créditos do autor original (`TheAutomatic`), de todos os autores upstream ([OpenNeuralRendering/OpenSR](https://github.com/OpenNeuralRendering/OpenSR), [TheAutomatic/OtterRR](https://github.com/TheAutomatic/OtterRR), [mochizuki0323/DLSSNR-AMD](https://gitlab.com/mochizuki0323/DLSSNR-AMD), etc.), o link do repositório oficial e todas as linhas `Required Notice:`. É proibido remover créditos ou alterar metadados/versões binárias para reivindicar autoria original. Veja [Licença](#licença).

Baseado no projeto upstream **[OpenSR](https://github.com/OpenNeuralRendering/OpenSR)** de [Matheus Ferreira (`@MatheusFerreiraS`)](https://github.com/MatheusFerreiraS) (plugin `.asi` nativo para o **[OptiScaler](https://github.com/optiscaler/OptiScaler)** oficial, pronto para uso com o **[RedOtter](https://github.com/TheAutomatic/dlss-5-amd-project)**), este repositório aplica otimizações direcionadas — **com foco na conversão dos kernels de computação RDNA 4 para Mesa ACO offline e ajuste de desempenho**.

> Para recursos de base, detalhes de arquitetura e changelogs de versão do upstream, consulte diretamente **[OpenNeuralRendering/OpenSR](https://github.com/OpenNeuralRendering/OpenSR)**.

---

## Principais otimizações sobre o upstream

- **⚡ Pipeline Pure-ACO offline completo para RDNA 4 (série RX 9000) e template-ELF splicing**<br>
  Todos os 356 kernels de computação RDNA 4 são compilados offline com Mesa ACO fixado tanto para **`gfx1201` (RX 9070 / 9070 XT, etc.)** quanto para **`gfx1200` (RX 9060 / 9060 XT, etc.)**, com seleção automática em tempo de execução (**sem trava para um único modelo**). O template-ELF splicing elimina a compilação LLPC por shader na inicialização em RDNA 4 (**cold start 6×–29× mais rápido** na RX 9070 XT).

- **🎯 Ajuste de kernels ACO bit-exato nos Presets K, L e M**<br>
  Todos os kernels críticos dos Presets K, L e M são ajustados para ACO mantendo paridade estrita **`0-ULP` bit-exata** com o LLPC upstream. Ganhos em regime permanente vs LLPC na RX 9070 XT: **Preset K (FP16 puro) +4.0%–8.0%**, **Preset L +2.0%–2.5%**, **Preset M +2.7%–3.2%**.

- **🛡️ Endurecimento RDNA 3 e limpezas de runtime**<br>
  Adiciona verificação binária de zero vazamento de `SPV_EXT_float8` no build e remove shaders FP8 vazados de `shaders-gfx11/`, além de reduzir pré-carregamentos inalcançáveis e resets redundantes de queries Vulkan.

- **🧪 Preset K em FP16 puro sem perdas por padrão e modo experimental opcional**<br>
  No RDNA 4, o Preset K usa FP16 puro sem perdas (`0-ULP`) por padrão. A opção `Experimental Fast Mode (Preset K)` (`[Plugin.opensr-amd] PresetKExperimental = true`, desligada por padrão) ativa FP8 WMMA, cabeça PDL dobrada de 16 canais (`PDL16`) e caminho rápido Catmull-Rom linear para **+10.2%–13.2%** de velocidade extra e **~24 MiB** a menos de VRAM em 4K na RX 9070 XT.

> [!NOTE]
> **Escopo de GPUs**: O pipeline Pure-ACO offline se aplica **exclusivamente às GPUs AMD RDNA 4 (série Radeon RX 9000 — abrangendo tanto RX 9070 quanto RX 9060)**. GPUs AMD RX 7000 / RDNA 3 / 3.5 usam automaticamente o caminho separado `shaders-gfx11/` (FP16 WMMA, não-ACO); RX 6000 e anteriores não são suportadas por estes pacotes.

---

## Referência de Desempenho (`v0.1.6`)

RX 9070 XT (com OptiScaler, Pure-ACO em regime permanente):

| Resolução | Preset M (Fast) | Preset L (Fast) | Preset K Padrão (FP16) | Preset K `exp` |
| --- | ---: | ---: | ---: | ---: |
| **1080p Equilibrado** (`1114×626 → 1080p`) | `1.0186 ms` | `1.4105 ms` | `0.5869 ms` | `0.5260 ms` |
| **1080p Qualidade** (`1280×720 → 1080p`) | `1.1934 ms` | `1.7161 ms` | `0.5977 ms` | `0.5338 ms` |
| **1440p Equilibrado** (`1484×836 → 1440p`) | `1.6282 ms` | `2.3164 ms` | `1.0043 ms` | `0.9043 ms` |
| **4K Desempenho** (`1920×1080 → 4K`) | `2.7586 ms` | `3.9054 ms` | `2.1141 ms` | `1.8350 ms` |
| **4K Qualidade** (`2560×1440 → 4K`) | `4.2235 ms` | `6.1193 ms` | `2.1732 ms` | `1.8952 ms` |

---

## Instalação e uso

### Opção 1: Instalador gráfico RedOtter em um clique (recomendado)

Use o **[RedOtter (`dlss-5-amd-project`)](https://github.com/TheAutomatic/dlss-5-amd-project)** para instalação, atualização e verificação de integridade do OpenSR em um clique.

### Opção 2: Instalação manual

1. Certifique-se de que o **OptiScaler Nightly (v0.10+ com Plugin API v3)** oficial esteja instalado na pasta do executável principal do jogo.
2. Extraia o arquivo zip ao lado de `OptiScaler.dll` / `dxgi.dll` (ao atualizar, remova antes as pastas antigas `opensr-amd/shaders/`, `opensr-amd/shaders-gfx11/` e `opensr-amd/aco/`):

```text
<Pasta do Jogo>/
├── dxgi.dll                        # OptiScaler Nightly oficial (v0.10+)
├── OptiScaler.ini
├── OptiScaler/
│   └── plugins/
│       └── opensr-amd.asi          # Plugin OpenSR
└── opensr-amd/                     # Shaders, pipelines ACO, idiomas e avisos (obrigatório)
    ├── aco/                        # Pure-ACO offline RDNA 4 (série RX 9000: gfx1201 / gfx1200)
    ├── shaders/                    # Shaders RDNA 4
    ├── shaders-gfx11/              # Shaders RDNA 3 / 3.5 (não-ACO)
    ├── lang/                       # English / zh-CN / ja / ko / pt-BR + fonts/
    ├── compat.json                 # Metadados de layout do RedOtter (layoutSchema 2)
    └── OpenSR_*.txt / *.md
```

3. Habilite plugins ASI e selecione o OpenSR em `OptiScaler.ini`:

```ini
[Plugins]
LoadAsiPlugins=true

[Upscalers]
Dx12Upscaler=OpenSR
```

4. **Requisito de `nvngx_dlss.dll`**: Os Presets K, L e M exigem uma cópia legítima de `nvngx_dlss.dll` fornecida pelo usuário (`310.5.3` ou mais recente; detectada automaticamente se o jogo já incluir uma, ou coloque-a em `opensr-amd/nvngx_dlss.dll` para ter prioridade sem sobrescrever os arquivos do jogo). Este repositório e seus pacotes de release contêm **zero** binários NVIDIA ou pesos de modelo.
5. Pressione `Insert` no jogo → **`PLUGINS -> OpenSR`** para configurar Preset (`Auto` / `K` / `L` / `M`), idioma da interface e fonte CJK em um clique.

---

## Compilando a partir do código-fonte

Linux / WSL (requer `x86_64-w64-mingw32-g++`, `python3`, `glslangValidator` e o build de captura Mesa 26.3.3 fixado via `asi/build/ci/prepare_ci_deps.sh`):

```bash
OPENSR_CLEAN_STAGE=1 OPENSR_BUILD_ACO=1 OPENSR_PACKAGE_ZIP=1 bash asi/build/build_asi.sh
```

---

## Projetos relacionados

- [OpenNeuralRendering/OpenSR](https://github.com/OpenNeuralRendering/OpenSR): Repositório OpenSR upstream (recursos base e changelogs).
- [TheAutomatic/OtterRR](https://github.com/TheAutomatic/OtterRR): Plugin OptiScaler de Ray Reconstruction para AMD Radeon.
- [TheAutomatic/dlss-5-amd-project](https://github.com/TheAutomatic/dlss-5-amd-project): Instalador e gerenciador gráfico RedOtter.
- [TheAutomatic/OpenFG](https://github.com/TheAutomatic/OpenFG): Plugin OptiScaler de DLSS Frame Generation para AMD Radeon.
- [mochizuki0323/DLSSNR-AMD](https://gitlab.com/mochizuki0323/DLSSNR-AMD): Referência de parser binário PAL e shell ASI.

---

## Licença

- **Modificações, ferramental de build/empacotamento ACO offline e binários compilados neste repositório** — **[PolyForm Noncommercial License 1.0.0](LICENSE)** (veja **[NOTICE](NOTICE)**): permanentemente gratuito para uso pessoal não comercial; revenda comercial e remoção de créditos são estritamente proibidas. Nenhuma licença ou direito é concedido à Anthropic, PBC, suas afiliadas, crawlers ou modelos/serviços (veja [NOTICE](NOTICE)).
- **OpenSR upstream** ([OpenNeuralRendering/OpenSR](https://github.com/OpenNeuralRendering/OpenSR), Copyright (c) 2026 OpenNR) — usado, modificado e sublicenciado por `TheAutomatic` sob os termos MIT conforme a permissão nomeada em [`MIT-PERMISSION.md`](MIT-PERMISSION.md) (aplica-se apenas aos destinatários nomeados e não concede direitos MIT ou comerciais a terceiros; o OpenSR upstream não modificado é distribuído sob `GPL-3.0-or-later`).
- **Componentes de terceiros** (`DLSSNR-AMD`, OptiScaler Plugin SDK, MinHook, Khronos Vulkan-Headers, Mesa RADV/ACO, Google Noto Sans CJK SC) mantêm suas respectivas licenças de código aberto; veja [`THIRD_PARTY.md`](THIRD_PARTY.md).

> Este repositório e seus arquivos de release não contêm binários proprietários da NVIDIA, pesos de modelo ou binários do OptiScaler. As marcas NVIDIA, DLSS e AMD Radeon pertencem aos seus respectivos proprietários; este é um plugin comunitário não oficial.

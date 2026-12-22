# OpenSR-ASI (`opensr-amd.asi`)

[English](README.md) | [简体中文](README.zh-CN.md) | Português (Brasil)

> [!IMPORTANT]
> **Código Aberto para Uso Não Comercial · Totalmente Gratuito · Proibida Revenda ou Remoção de Créditos**: Os trabalhos originais, modificações, o plugin ASI autônomo (`opensr-amd.asi`), ferramentas de empacotamento e binários compilados por `TheAutomatic` neste repositório são licenciados sob a **[PolyForm Noncommercial License 1.0.0](LICENSE)** apenas para uso pessoal e não comercial — revenda comercial, pacotes/grupos/downloads pagos e serviços pagos de instalação ou configuração são estritamente proibidos. **Forks e obras derivadas não comerciais devem cumprir [NOTICE](NOTICE)**: você pode creditar suas próprias alterações, mas DEVE preservar a atribuição ao autor original (`TheAutomatic`), a todos os autores upstream ([OpenNeuralRendering/OpenSR](https://github.com/OpenNeuralRendering/OpenSR), [TheAutomatic/OpenRR-ASI](https://github.com/TheAutomatic/OpenRR-ASI) e [mochizuki0323/DLSSNR-AMD](https://gitlab.com/mochizuki0323/DLSSNR-AMD)), o URL oficial do repositório (`https://github.com/TheAutomatic/OpenSR`) e todas as linhas `Required Notice:`. Se você pagou por este software, peça reembolso imediatamente! Veja [Licença](#licença).

Este repositório (`https://github.com/TheAutomatic/OpenSR`, branch **`asi-plugin`**) é um **fork de plugin ASI puro e autônomo** de [OpenNeuralRendering/OpenSR](https://github.com/OpenNeuralRendering/OpenSR) voltado ao **[OptiScaler](https://github.com/optiscaler/OptiScaler) v0.10 nightly oficial e sem modificações** (`opensr-amd.asi`, sem `OpenSrRuntime.dll` externo). Ele executa as redes NVIDIA DLSS Super Resolution (presets K, L e M) em GPUs AMD Radeon RX 9000 (RDNA4) e, experimentalmente, RX 7000 / RDNA3 / RDNA3.5 em jogos D3D12.

Para detalhes sobre os kernels clean-room do OpenSR upstream, arquitetura das redes e metodologia original de benchmark, consulte [OpenNeuralRendering/OpenSR](https://github.com/OpenNeuralRendering/OpenSR).

## O Que Este Fork Implementa

- **Plugin `opensr-amd.asi` único e autônomo**: Compila estaticamente o runtime do OpenSR em um único binário `.asi` via MinGW-w64, sem dependência externa de `OpenSrRuntime.dll` e com 20 pontos de entrada Vulkan resolvidos sob demanda. Registra-se nativamente pela OptiScaler Plugin API v3 (`OptiPluginInit` -> `RegisterProvider("OpenSR", OptiProvider_Dlss)` + aba `PLUGINS -> OpenSR`), salva configurações via host `[Plugin.opensr-amd]` em `OptiScaler.ini` e remove a interceptação NGX legada com MinHook e a barra lateral antiga.
- **Reforços P0/P1 de ciclo de vida e plataforma**: Caminhos Win32 UTF-8 wide (`CP_UTF8` -> `WCHAR`), `create_carrier_root_signature()`, detecção AMD real por LUID via `D3DKMTQueryAdapterInfo` (resistente a spoofing), prova real de conclusão de GPU via `ID3D12Fence` com proteções de encerramento de processo, validação de limites PE/ELF e empacotamento duplo RDNA4 (`opensr-amd/shaders/`, 223 kernels SPIR-V) + RDNA3/3.5 (`opensr-amd/shaders-gfx11/`, 172 kernels SPIR-V + `rdna3.txt`).
- **Suporte a `R9G9B9E5_SHAREDEXP` (DXGI 67) e otimizações de cache Tier 1**: Leitura direta SRV zero-copy + escrita direta por typed UAV em hardware com fallback bit-exato em software (`osr_ingest`/`pack_rgb9e5`) para Presets K, L e M (incluindo dimensões ímpares, HDR e proteção multi-mip); caminho quente `ModelRrl::evaluate()` sem alocações, isolamento de `SharedWeights` por `(SHA-256 do conteúdo + preset + instância do dispositivo)`, invalidação de `tlay_probe()` por LUID/dispositivo/compilador e uploads de pesos agrupados em lote único.
- **Otimizações de desempenho RDNA4 para Presets M / L**: Shaders `post`/`down` em Wave64, compartilhamento de pesos `stage_xf2` (`MFUSE=2`), deduplicação sem perdas de `HEADM`, agrupamento de barreiras `AccessTracker` por recurso, histórico em `Texture2D` swizzled via PAL ELF + amostragem linear em hardware 5-tap `textureLod`, e empacotamento LDS de 6B/texel em `rrl_down`. Medido na RX 9070 XT (`nvngx_dlss.dll 310.9.1.0`): **4K Perf M `-12,2%`**, **4K UPerf M `-16,8%`**, **4K Perf L `-9,0%`**, preservando `HistoryFilter=1` bit-exato (`999,00 dB`) em **`-6,7%`** (veja [docs/opensr-m-perf-optimization-plan.md](docs/opensr-m-perf-optimization-plan.md)).
- **Interface multilíngue zero-hook alinhada ao OpenRR**: Inclui `English`, `简体中文` (`zh-CN`), `日本語` (`ja`), `한국어` (`ko`) e `Português (Brasil)` (`pt-BR`) com detecção automática do idioma do Windows, fallback seguro para inglês quando o OptiScaler não possui fonte CJK e botão de um clique **`Configure CJK Font in OptiScaler.ini`** em `PLUGINS -> OpenSR`.

## Requisitos

- **OptiScaler**: **OptiScaler v0.10 nightly** oficial com suporte à Plugin API v3 (`RegisterProvider` / `RegisterTab`, validado em `v10.0.0-pre1_20261129_5685a918`).
- **GPU**: AMD Radeon série RX 9000 (RDNA4). GPUs RX 7000 / RDNA3 / RDNA3.5 têm suporte experimental via `opensr-amd/shaders-gfx11/`. RX 6000 e anteriores não são suportadas.
- **Driver**: Driver AMD Adrenalin recente no Windows 64 bits.
- **Jogo**: Jogo D3D12 com suporte a DLSS Super Resolution.
- **`nvngx_dlss.dll` fornecido pelo usuário**: Versão `310.5.3` ou mais nova para Presets K, L e M (`310.2.1` / `310.3.0` suportam apenas K; `310.1` e `2.x` são recusados). Este repositório e seus pacotes **não** incluem nenhum binário ou peso da NVIDIA.

## Instalação e Uso

1. Instale o **OptiScaler v0.10 nightly** oficial na pasta do executável principal do jogo (onde fica `OptiScaler.dll` ou o proxy renomeado, como `dxgi.dll`).
2. Extraia o pacote de lançamento ao lado de `OptiScaler.dll` / `dxgi.dll`:
   ```text
   <Pasta do Jogo>/
   ├── dxgi.dll                  (OptiScaler v0.10 nightly)
   ├── OptiScaler.ini
   ├── OptiScaler/
   │   └── plugins/
   │       └── opensr-amd.asi    (Plugin autônomo OpenSR)
   └── opensr-amd/               (shaders, idiomas e avisos legais obrigatórios)
       ├── shaders/              (SPIR-V RDNA4 + aco.txt)
       ├── shaders-gfx11/        (SPIR-V RDNA3 / RDNA3.5 + rdna3.txt)
       ├── lang/                 (English, zh-CN, ja, ko, pt-BR + fonts/)
       └── OpenSR_*.txt / *.md
   ```
3. Em `OptiScaler.ini`, habilite plugins ASI e selecione o OpenSR como upscaler DX12:
   ```ini
   [Plugins]
   LoadAsiPlugins=true

   [Upscalers]
   Dx12Upscaler=OpenSR
   ```
4. **Localização do `nvngx_dlss.dll`**: Se o jogo já incluir `nvngx_dlss.dll` 310.5.3+ (ao lado do `.exe`, de `OptiScaler.dll` ou em subpastas de plugins da engine), o OpenSR o encontra automaticamente. Caso o jogo tenha uma versão mais antiga (ou nenhuma), coloque sua cópia legítima em `opensr-amd/nvngx_dlss.dll` para ter prioridade sem sobrescrever arquivos originais do jogo.
5. Pressione **Insert** no jogo -> **PLUGINS -> OpenSR** para ajustar Preset (`Auto` / `K` / `L` / `M`), `Fast Profile`, `RTX History Filter`, `Auto Exposure`, `Language` e configuração de fonte CJK em um clique.

### Opções (`[Plugin.opensr-amd]` em `OptiScaler.ini`)

| Opção | Valores | Descrição |
|---|---|---|
| `Enabled` | `true` (padrão), `false` | Registra o OpenSR como provedor DX12 DLSS do OptiScaler (requer reiniciar ao alterar) |
| `Preset` | `auto` (padrão), `K`, `L`, `M` | `K` é o mais leve; `L` e `M` são presets RRLite (mais nítidos, mais tempo de GPU); `auto` segue o jogo/OptiScaler |
| `Fast` | `true` (padrão), `false` | Usa o perfil de kernels RRLite mais rápido para L / M (`false` = perfil exato) |
| `HistoryFilter` | `false` (padrão), `true` | `false` usa o filtro de histórico rápido/por hardware; `true` executa o filtro em software medido da RTX |
| `AutoExposure` | `auto` (padrão), `true`, `false` | Controla a exposição automática do DLSS (`auto` segue os `InitFlags` do jogo) |
| `Language` | `auto` (padrão), `en`, `zh-CN`, `ja`, `ko`, `pt-BR` | Idioma da interface (`auto` segue o idioma do Windows) |

## Compilação (`asi-plugin`)

Requer `x86_64-w64-mingw32-g++`, `python3` e `glslangValidator` (ex.: Ubuntu / WSL):

```bash
OPENSR_CLEAN_STAGE=1 bash asi/build/build_asi.sh
```

A saída autônoma é gerada em `build/asi/stage/` (`OptiScaler/plugins/opensr-amd.asi`, `opensr-amd/shaders/`, `opensr-amd/shaders-gfx11/`, `opensr-amd/lang/` e todos os avisos legais), com símbolos de depuração em `build/asi/opensr-amd.debug` e suítes de teste em `build/asi/`.

## Limites Conhecidos

- Apenas Win64 D3D12 (Vulkan e D3D11 não são suportados).
- O OpenSR não é usado quando a resolução de renderização é maior que a resolução de saída.
- O suporte a RDNA3 / RDNA3.5 (`shaders-gfx11/`) é experimental e limitado pela ausência de instruções matriciais FP8 em hardware.

## Projetos Relacionados

- [OpenNeuralRendering/OpenSR](https://github.com/OpenNeuralRendering/OpenSR): Repositório OpenSR upstream (Matheus Ferreira / OpenNR).
- [TheAutomatic/OpenRR-ASI](https://github.com/TheAutomatic/OpenRR-ASI): Fork de plugin ASI autônomo para DLSS Ray Reconstruction em AMD.
- [TheAutomatic/OpenFG](https://github.com/TheAutomatic/OpenFG): Fork de plugin ASI autônomo para DLSS Frame Generation em AMD.
- [mochizuki0323/DLSSNR-AMD](https://gitlab.com/mochizuki0323/DLSSNR-AMD): Referência do parser binário PAL e shell ASI.

## Licença

### Distribuição Gratuita, Proibição de Revenda e Requisitos de Atribuição
Este fork é **permanentemente gratuito** para uso pessoal, educacional, de pesquisa e demais finalidades não comerciais. **Revenda comercial, redistribuição paga, pacotes/grupos/downloads pagos e serviços pagos de instalação ou otimização são estritamente proibidos. Se você pagou por este software, solicite reembolso imediatamente!**

Forks, reempacotamentos e obras derivadas não comerciais **devem cumprir [NOTICE](NOTICE)**: você pode creditar suas próprias alterações, mas DEVE preservar integralmente a atribuição ao autor original (`TheAutomatic`), todos os avisos de direitos autorais upstream, o URL oficial do repositório e todas as linhas `Required Notice:`. Remover créditos ou alterar metadados/versões binárias para reivindicar autoria original é estritamente proibido.

Este projeto **não dá as boas-vindas nem concede licença** à Anthropic, PBC, suas afiliadas, funcionários, rastreadores (incluindo ClaudeBot) ou modelos/serviços para acessar, coletar ou treinar com este repositório; consulte [NOTICE](NOTICE) para os termos completos.

### Escopo de Licença e Atribuições Upstream
- **[Este repositório (TheAutomatic/OpenSR, `asi-plugin`)](https://github.com/TheAutomatic/OpenSR)** — **[PolyForm Noncommercial License 1.0.0](LICENSE)** (veja [NOTICE](NOTICE)): modificações do OpenSR-ASI, plugin ASI autônomo (`opensr-amd.asi`), ferramentas de build/empacotamento e binários compilados.
- **[OpenSR Upstream (OpenNeuralRendering/OpenSR)](https://github.com/OpenNeuralRendering/OpenSR)** — Copyright (c) 2026 OpenNR: usado, modificado e sublicenciado por `TheAutomatic` sob termos MIT conforme a permissão nominal em [`MIT-PERMISSION.md`](MIT-PERMISSION.md) (mantida sem modificações). Essa concessão nominal aplica-se exclusivamente a `TheAutomatic` e `mochizuki0323` e não concede direitos MIT ou comerciais a terceiros a partir deste repositório; o OpenSR upstream não modificado é distribuído pelo projeto upstream sob `GPL-3.0-or-later`.
- **Componentes de Terceiros** (`mochizuki0323/DLSSNR-AMD`, OptiScaler Plugin SDK, MinHook 1.3.4 + HDE, Khronos Vulkan-Headers, Mesa RADV/ACO, Google Noto Sans CJK SC) mantêm suas respectivas licenças de código aberto; veja [NOTICE](NOTICE) e [`THIRD_PARTY.md`](THIRD_PARTY.md).

> Este repositório e seus pacotes de lançamento contêm **zero** binários proprietários da NVIDIA (como `nvngx_dlss.dll`), pesos extraídos ou binários do OptiScaler. NVIDIA, DLSS e AMD Radeon são marcas registradas de seus respectivos proprietários; este projeto é independente e não possui afiliação com NVIDIA, AMD ou OptiScaler.

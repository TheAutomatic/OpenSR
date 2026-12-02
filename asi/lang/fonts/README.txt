The CJK glyphs of the OpenSR plugin tab (zh-CN / ja / ko) require a font with CJK coverage.
Place NotoSansCJKsc-Regular.ttf into this folder (SIL Open Font License 1.1 - see
Noto-CJK-LICENSE.txt). Without it, OpenSR falls back to Windows system CJK fonts
(msyh.ttc / simhei.ttf / YuGothM.ttc / malgun.ttf), and if OptiScaler.ini has no CJK
[Menu] TTFFontPath configured, the tab stays in English until configured and restarted.

# Third-party code

| Source | License | Where it's used |
|---|---|---|
| [Frametop](https://github.com/DeeJanuz/frametop) `hands/tools/calib.py` (factory calibration, KB4 projection), `hands/camd/fhring.md`, `hands/track/record.h` and `hands/include/fh_hands.md` (ring, recording and hands file layouts) | MIT, Copyright (c) 2026 DeeJanuz | `fip/camera.py`, `fip/factory_calib.py`, `fip/sources/ftcamd.py`, `fip/sources/recording.py`, `fip/hands.py` (adapted / reimplemented from the specs) |
| [MrDarkMoon/phone-screen](https://github.com/MrDarkMoon/phone-screen) | MIT, Copyright (c) 2026 MrDarkMoon | `fip/sharedtex.py` (copied), `fip/pose.py` `fit` (adapted from `solve.fit`); ideas in docs/phone-screen-reuse.md |
| [OpenVR](https://github.com/ValveSoftware/openvr) `headers/openvr.h` v2.15.6 | BSD-3-Clause, Copyright (c) 2015 Valve Corporation | fetched at build time by `frame/poselog/Makefile`, not stored in this repository |

MIT notice (applies to both MIT sources above, with their own copyright lines):

> Permission is hereby granted, free of charge, to any person obtaining a copy of this
> software and associated documentation files (the "Software"), to deal in the Software
> without restriction, including without limitation the rights to use, copy, modify,
> merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
> permit persons to whom the Software is furnished to do so, subject to the following
> conditions:
>
> The above copyright notice and this permission notice shall be included in all copies
> or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
> INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
> PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
> HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
> CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR
> THE USE OR OTHER DEALINGS IN THE SOFTWARE.

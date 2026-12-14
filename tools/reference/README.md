# Optional GPL reference probe

The adapter in this directory is GPL-3.0-or-later, without warranty ([license](https://www.gnu.org/licenses/gpl-3.0.html)). It compiles together with Disc Image Studio, copyright (c) 2026 Disc Image Studio contributors, GPL-3.0-or-later. It is **not** a clean-room encoder. The upstream license and notice accompany the disposable source snapshot; do not redistribute the combined binary without satisfying the license. No third-party sources, binaries or encoding tables are vendored. Python needs no .NET SDK for its ordinary tests.

From repo root, with a local checkout containing revision `8c29ae93d5a6785f5a754b7e3d4491d6cc2e4e1b` and .NET SDK 8:

```sh
# First run the quartet example, including `python -m quartet.evaluate proof`.
O="$PWD/proof/recording"
D=$HOME/.dotnet/dotnet
bash tools/reference/build.sh "$HOME/git/DiscImageStudio" "$O" "$D"
python -m hologram.recording proof/check-deepseek/experiment.npz "$D" "$O/probe/Probe.dll"
```

Each build makes a fresh disposable `build.*` under O; the project takes an absolute `EncodingDir` property. Delete the disposable tree when no longer needed. `Probe.dll PSN [frame ...]` reads exactly one 65536-byte payload from stdin. Decimal first PSN only returns the LDC bytes on stdout; adding frame numbers returns JSON with intermediate data, selected frame diagnostics and the full-unit levels hash. Use via the Python caller, which pipes these in memory and prints metrics only. No device or image output.

## What the check means

* §18 constant-pitch single-layer model, nearest turn at center hogel azimuth, band 0 local track 72 (zero radial offset). Assign each source center in frame bodies to its 5T sample per `Spiral.envelope`. Request repeated 1 for true and 0 for false, truncated at sample boundaries. This is a source-pattern experiment, **not** a calibrated optical HIGH/LOW pair. Count matches over all covered source positions including immutable ones. The SHAKE256 control uses `neko-recording-control` at the identical addresses. Only selected user bits change; no attempt to force BIS, EDC or parity. The earlier row-major `compensate` fixture is not used.
* Layout hypothesis from black-box signatures: compare tuples of bytes at each position across SHAKE256 payloads (single-byte seeds 0…5, PSN 0x100000) against independently sectorized, mask-XORed bytes and RS predictions. Normalize linear byte k to row k mod 216, column floor(k/216). LDC slot j (excluding BIS), frame i: row r=floor(i/2), column (2j+6r+i mod 2) mod 304. Validate on fresh control, design and zero-at-origin vectors: entire systematic area, EDC, parity and Horner syndromes (first exponent 0), separate BIS API vs inserted columns, MSB-first selected rows with DC. Flip payload bit 0 of byte 0 and re-encode: still valid for the altered input, rejected against intended input.
* Reference defaults for address flags, control data, initial DSV and level; no optional Guard3. Compare all frames to separate frame calls (31-frame index cycle, carry termination and level), selected sync and 17PP calls to transitions, and independently integrate selected transitions. Levels hash = SHA-256 of one byte per level including run-in and run-out. Edge density = changes entering each 1T cell divided by covered cells, separately for mask false/true, excluding SYNC, including DC effects. Not decoded pixels or diffraction contrast.
* These are consistency checks against one implementation, not independent validation of its PSN rules, masks, BIS contents, greedy balancing, synchronization, termination, guards or 17PP mapping. No inverse decoder, RMTR certification, cross-unit checks, real drive mapping or standards claim. The finite-codebook `select_dc` test checks selector behavior only, not the reference's balancing policy.

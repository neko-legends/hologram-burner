#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
upstream=${1:?DiscImageStudio checkout required}
out=${2:?disposable output directory required}
dotnet=${3:?absolute dotnet executable path required}
revision=8c29ae93d5a6785f5a754b7e3d4491d6cc2e4e1b
mkdir -p "$out"
out=$(realpath "$out")
work=$(mktemp -d "$out/build.XXXXXXXX")
git -C "$upstream" archive "$revision" src/DiscImageStudio.BluRay/Encoding LICENSE LICENSE-NOTICE.md | tar -x -C "$work"
cp "$(dirname "$0")"/{Program.cs,Probe.csproj} "$work/"
cd "$work"
export DOTNET_CLI_HOME="$work" TMPDIR="$work" DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_GENERATE_ASPNET_CERTIFICATE=false
"$dotnet" build Probe.csproj -c Release -p:EncodingDir="$work/src/DiscImageStudio.BluRay/Encoding" -o "$out/probe"

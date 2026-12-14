// SPDX-License-Identifier: GPL-3.0-or-later
// Neko diagnostic adapter for DiscImageStudio.BluRay (see README.md).
using DiscImageStudio.BluRay.Encoding;
using System.Security.Cryptography;
using System.Text.Json;

uint psn = uint.Parse(args[0]);
var user = new byte[BluRayEccEncoder.PayloadBytes];
var input = Console.OpenStandardInput();
input.ReadExactly(user);
if (input.ReadByte() != -1) throw new InvalidDataException("Extra payload");
var ldc = BluRayEccEncoder.EncodeLdcCluster(user, psn);
if (args.Length == 1) {
    Console.OpenStandardOutput().Write(ldc);
    return;
}
var frames = new byte[32 * 2052];
var mask = new byte[frames.Length];
for (int i = 0; i < 32; i++) {
    BluRayEdc.WriteDataFrame(user.AsSpan(i*2048, 2048), frames.AsSpan(i*2052, 2052));
    BluRayScrambler.FillMask(psn + (uint)i, mask.AsSpan(i*2052, 2052));
}
var bis = BluRayEccEncoder.EncodeBisCluster(psn);
var ecc = BluRayEccEncoder.Encode(user, psn);
var unit = BluRayRecordingUnitEncoder.Encode(user, psn, appendGuard3: false);
if (unit.IncludesGuard3 || unit.ModulationBits.Length != unit.ChannelLevels.Length ||
    !BluRay17PpEncoder.ToChannelLevels(unit.ModulationBits).SequenceEqual(unit.ChannelLevels))
    throw new InvalidDataException("Unit levels");
var strips = new List<object>();
bool terminated = false;
var selected = args.Skip(1).Select(int.Parse).ToHashSet();
for (int i = 0; i < 496; i++) {
    int offset = BluRayRecordingUnitEncoder.RunInChannelBits + i*1932;
    var row = ecc.AsSpan(i*155, 155);
    var dc = unit.DcControlBits.AsSpan(i*28, 28);
    byte initial = unit.ChannelLevels[offset-1];
    var frame = BluRayRecordingFrameEncoder.Encode(row, i%31, dc, terminated, initial);
    if (!unit.ModulationBits.AsSpan(offset, 1932).SequenceEqual(frame.ModulationBits) ||
        !unit.ChannelLevels.AsSpan(offset, 1932).SequenceEqual(frame.ChannelLevels))
        throw new InvalidDataException($"Frame reconstruction {i}");
    if (selected.Contains(i)) {
        var data = BluRayRecordingFrameEncoder.CreateDataBits(row, dc);
        var sync = BluRayRecordingFrameEncoder.CreateFrameSync(i%31, terminated);
        var pp = BluRay17PpEncoder.Encode(data, sync[^1]);
        strips.Add(new { i, offset, initial, dc = dc.ToArray(), data, sync,
            pp = pp.ModulationBits, transitions = frame.ModulationBits, levels = frame.ChannelLevels });
    }
    terminated = frame.UsedTermination;
}
Console.Write(JsonSerializer.Serialize(new { frames, mask, ldc, bis, ecc, strips,
    psn = unit.FirstPhysicalSectorNumber, size = unit.ChannelLevels.Length,
    hash = Convert.ToHexString(SHA256.HashData(unit.ChannelLevels)) }));

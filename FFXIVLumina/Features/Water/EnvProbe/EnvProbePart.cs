using FFXIVLumina.Core;
using FFXIVLumina.Features.EnvProbe;

namespace FFXIVLumina.Features.Water;

/// <summary>
/// The Water feature's hold on the shared env cube (<see cref="EnvProbeService"/>): held while the part is on, and its
/// radiance cube bound to the water PS (t<see cref="TextureSlots.ProbeColor"/>, b<see cref="TextureSlots.ProbeFrame"/>)
/// from <see cref="BindKey"/> to the end of stage 9.
/// </summary>
internal sealed class EnvProbePart : WaterPart
{
    private const uint BindKey = 0xC90403EE;     // after the water reflection blur, before the surface (0x4070A…)
    private const uint UnbindKey = 0xC9FFFFFF;   // end of stage 9

    public EnvProbePart(FeatureManager manager) => Probe = EnvProbeService.Register(manager);

    /// <summary>The shared cube (the bridge's /cubefaces and /cubefilter use it).</summary>
    public EnvProbeService Probe { get; }

    public override string Name => "envprobe";

    public override string Status => Probe.Status;

    public override object DebugState => Probe.DebugState;

    protected override string? OnEnable()
    {
        if (Probe.Acquire(this) is not { } error)
            return null;
        Probe.Release(this);   // off with the reason; the Water feature retries the part
        return error;
    }

    protected override void OnDisable() => Probe.Release(this);

    public override void Update() => Probe.Update();

    public override void Record(nint context)
    {
        Probe.Record(context);
        Probe.RecordBind(context, BindKey, UnbindKey);
    }

    public override void ShadersChanged() => Probe.ShadersChanged();

    public override void Dispose() => EnvProbeService.Unregister();
}

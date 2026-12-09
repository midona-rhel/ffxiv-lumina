# fsr-check

Runs Lumina's FSR pass (`Native/FsrPass.cs`) without the game. It upscales a flat grey image 2x for 30 frames, checks
the output stays grey, and checks AMD's FidelityFX dll is unloaded afterwards. It prints the FSR version it got.

```
dotnet run -c Release            # FSR 4 from the AMD driver if it has it, else FSR 3.1
dotnet run -c Release -- fsr3    # the FSR 3.1 fallback that GPUs without FSR 4 get
```

Set `D3D_DEBUG=1` to turn on the D3D11 debug layer. FSR 4 needs a Radeon RX 9000 or later; FSR 3.1 runs on any D3D12 GPU.

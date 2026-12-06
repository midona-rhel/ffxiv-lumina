#include <d3d11.h>
#include <d3dcompiler.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
constexpr UINT TileSize = 32;
constexpr UINT Width = 513, Height = 289;
constexpr UINT TileX = (Width + TileSize - 1) / TileSize, TileY = (Height + TileSize - 1) / TileSize;
constexpr UINT PixelCount = Width * Height, DepthSlices = 24;
constexpr float Near = 0.1f, Far = 128.0f;
constexpr float ScaleX = 1.0f, ScaleY = -0.56f, OffsetX = 0.067f, OffsetY = -0.023f;

struct Light {
    float position[3], range;
    float axis[3], cosOuter;
    float colour[3] = {1, 1, 1};
    float intensity = 1;
};

struct Frame {
    UINT width = Width, height = Height, tilesX = TileX, tilesY = TileY;
    UINT slices, lightCount;
    float nearDepth = Near, farDepth = Far;
    float rayScale[2] = {ScaleX, ScaleY}, rayOffset[2] = {OffsetX, OffsetY};
};

struct Result { float energy[3], evaluations; };
struct Timings { double build, shade, total; };
static_assert(sizeof(Frame) == 48 && sizeof(Light) == 48 && sizeof(Result) == 16);

template<class T> struct Release {
    void operator()(T* ptr) const { ptr->Release(); }
};
template<class T> using Com = std::unique_ptr<T, Release<T>>;

void check(HRESULT hr, const char* action)
{
    if (FAILED(hr))
        throw std::runtime_error(std::string(action) + " failed with HRESULT " + std::to_string(hr));
}

template<class T, class Create> Com<T> make(Create create, const char* action)
{
    T* ptr = nullptr;
    check(create(&ptr), action);
    return Com<T>(ptr);
}

struct Buffers {
    Com<ID3D11Buffer> buffer;
    Com<ID3D11ShaderResourceView> srv;
    Com<ID3D11UnorderedAccessView> uav;
};

struct Benchmark {
    Com<ID3D11Device> device;
    Com<ID3D11DeviceContext> context;
    Com<ID3D11ComputeShader> build, brute, clustered;
    Com<ID3D11Buffer> constants;

    explicit Benchmark(const wchar_t* shaderPath, bool warp)
    {
        ID3D11Device* rawDevice = nullptr;
        ID3D11DeviceContext* rawContext = nullptr;
        const D3D_FEATURE_LEVEL level = D3D_FEATURE_LEVEL_11_0;
        check(D3D11CreateDevice(nullptr, warp ? D3D_DRIVER_TYPE_WARP : D3D_DRIVER_TYPE_HARDWARE,
              nullptr, 0, &level, 1, D3D11_SDK_VERSION, &rawDevice, nullptr, &rawContext), "Create D3D11 device");
        device.reset(rawDevice);
        context.reset(rawContext);
        build = compile(shaderPath, "Build");
        brute = compile(shaderPath, "BruteForce");
        clustered = compile(shaderPath, "Clustered");

        D3D11_BUFFER_DESC desc{};
        desc.ByteWidth = sizeof(Frame);
        desc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
        constants = make<ID3D11Buffer>([&](auto out) { return device->CreateBuffer(&desc, nullptr, out); },
                                     "Create constants");
    }

    Com<ID3D11ComputeShader> compile(const wchar_t* path, const char* entry)
    {
        ID3DBlob* rawCode = nullptr;
        ID3DBlob* rawErrors = nullptr;
        const HRESULT hr = D3DCompileFromFile(path, nullptr, D3D_COMPILE_STANDARD_FILE_INCLUDE, entry, "cs_5_0",
                        D3DCOMPILE_OPTIMIZATION_LEVEL3 | D3DCOMPILE_WARNINGS_ARE_ERRORS, 0, &rawCode, &rawErrors);
        Com<ID3DBlob> code(rawCode), errors(rawErrors);
        if (errors)
            std::cerr << static_cast<const char*>(errors->GetBufferPointer());
        check(hr, entry);
        return make<ID3D11ComputeShader>([&](auto out) {
            return device->CreateComputeShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, out);
        }, "Create compute shader");
    }

    Buffers structured(UINT elements, UINT stride, bool write, const void* input = nullptr)
    {
        D3D11_BUFFER_DESC desc{};
        desc.ByteWidth = elements * stride;
        desc.StructureByteStride = stride;
        desc.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
        desc.BindFlags = D3D11_BIND_SHADER_RESOURCE | (write ? D3D11_BIND_UNORDERED_ACCESS : 0);
        D3D11_SUBRESOURCE_DATA init{input, 0, 0};
        Buffers views;
        views.buffer = make<ID3D11Buffer>([&](auto out) { return device->CreateBuffer(&desc, input ? &init : nullptr, out); },
                                        "Create structured buffer");
        views.srv = make<ID3D11ShaderResourceView>([&](auto out) {
            return device->CreateShaderResourceView(views.buffer.get(), nullptr, out);
        }, "Create SRV");
        if (write)
            views.uav = make<ID3D11UnorderedAccessView>([&](auto out) {
                return device->CreateUnorderedAccessView(views.buffer.get(), nullptr, out);
            }, "Create UAV");
        return views;
    }

    template<class T> std::vector<T> read(const Buffers& source, UINT count)
    {
        D3D11_BUFFER_DESC desc{};
        desc.ByteWidth = sizeof(T) * count;
        desc.Usage = D3D11_USAGE_STAGING;
        desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        auto staging = make<ID3D11Buffer>([&](auto out) { return device->CreateBuffer(&desc, nullptr, out); },
                                          "Create readback buffer");
        context->CopyResource(staging.get(), source.buffer.get());
        D3D11_MAPPED_SUBRESOURCE mapped{};
        check(context->Map(staging.get(), 0, D3D11_MAP_READ, 0, &mapped), "Read back buffer");
        const auto* data = static_cast<const T*>(mapped.pData);
        std::vector<T> copy(data, data + count);
        context->Unmap(staging.get(), 0);
        return copy;
    }

    Com<ID3D11Query> query(D3D11_QUERY type)
    {
        D3D11_QUERY_DESC desc{type, 0};
        return make<ID3D11Query>([&](auto out) { return device->CreateQuery(&desc, out); }, "Create timestamp query");
    }

    template<class T> T wait(ID3D11Query* query)
    {
        const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        T value{};
        for (;;)
        {
            const HRESULT hr = context->GetData(query, &value, sizeof(value), 0);
            if (hr == S_OK)
                return value;
            check(hr, "Read timestamp query");
            if (std::chrono::steady_clock::now() >= limit)
                throw std::runtime_error("Timed out waiting for D3D11 timestamp query");
            std::this_thread::yield();
        }
    }

    std::vector<Result> run(const std::vector<Light>& input, UINT slices, Timings& timings)
    {
        const UINT cells = TileX * TileY * std::max(slices, 1u);
        const Frame frame{Width, Height, TileX, TileY, slices, static_cast<UINT>(input.size())};
        const UINT words = (frame.lightCount + 31) / 32;
        const bool buildMasks = slices && words;
        context->UpdateSubresource(constants.get(), 0, nullptr, &frame, 0, 0);
        auto* cb = constants.get();
        context->CSSetConstantBuffers(0, 1, &cb);
        const Light empty{};
        auto lights = structured(std::max(frame.lightCount, 1u), sizeof(Light), false, input.empty() ? &empty : input.data());
        auto masks = structured(buildMasks ? cells * words : 1, sizeof(UINT), true);
        auto output = structured(PixelCount, sizeof(Result), true);
        ID3D11ShaderResourceView* srvs[]{lights.srv.get(), masks.srv.get()};
        ID3D11ShaderResourceView* noSrvs[2]{};
        auto* maskUav = masks.uav.get();
        ID3D11UnorderedAccessView* noUav = nullptr;
        auto* resultUav = output.uav.get();

        auto disjoint = query(D3D11_QUERY_TIMESTAMP_DISJOINT);
        auto start = query(D3D11_QUERY_TIMESTAMP);
        auto listsReady = query(D3D11_QUERY_TIMESTAMP);
        auto finish = query(D3D11_QUERY_TIMESTAMP);
        std::vector<double> buildTimes, shadeTimes, totalTimes;
        for (int repeat = 0; repeat < 8; repeat++)
        {
            context->Begin(disjoint.get());
            context->End(start.get());
            if (buildMasks)
            {
                context->CSSetShader(build.get(), nullptr, 0);
                context->CSSetShaderResources(0, 1, srvs);
                context->CSSetUnorderedAccessViews(0, 1, &maskUav, nullptr);
                context->Dispatch(TileX, TileY, slices);
                context->CSSetUnorderedAccessViews(0, 1, &noUav, nullptr);
            }
            context->End(listsReady.get());
            context->CSSetShader(slices ? clustered.get() : brute.get(), nullptr, 0);
            context->CSSetShaderResources(0, slices ? 2 : 1, srvs);
            context->CSSetUnorderedAccessViews(1, 1, &resultUav, nullptr);
            context->Dispatch((Width + 7) / 8, (Height + 7) / 8, 1);
            context->End(finish.get());
            context->End(disjoint.get());
            context->CSSetUnorderedAccessViews(1, 1, &noUav, nullptr);
            context->CSSetShaderResources(0, 2, noSrvs);

            const auto clock = wait<D3D11_QUERY_DATA_TIMESTAMP_DISJOINT>(disjoint.get());
            const auto begin = wait<UINT64>(start.get());
            const auto ready = wait<UINT64>(listsReady.get());
            const auto end = wait<UINT64>(finish.get());
            if (repeat && !clock.Disjoint && clock.Frequency && begin <= ready && ready <= end)
            {
                buildTimes.push_back(buildMasks ? (ready - begin) * 1000.0 / clock.Frequency : 0.0);
                shadeTimes.push_back((end - ready) * 1000.0 / clock.Frequency);
                totalTimes.push_back((end - (buildMasks ? begin : ready)) * 1000.0 / clock.Frequency);
            }
        }
        if (shadeTimes.empty())
            throw std::runtime_error("No valid GPU timestamp samples");
        auto median = [](std::vector<double>& values) {
            std::sort(values.begin(), values.end());
            return values[values.size() / 2];
        };
        timings = {median(buildTimes), median(shadeTimes), median(totalTimes)};
        return read<Result>(output, PixelCount);
    }
};

std::vector<Light> distributedLights(UINT count)
{
    std::mt19937 rng(597);
    auto next = [&] { return static_cast<float>(rng() >> 8) / 16777216.0f; };
    std::vector<Light> lights;
    for (UINT i = 0; i < count; i++)
    {
        const float z = 0.25f * std::exp2(next() * 8.5f);
        // Include lights just off screen whose range reaches visible samples.
        const float x = z * ((next() * 2.4f - 1.2f) * ScaleX + OffsetX);
        const float y = z * ((next() * 2.4f - 1.2f) * ScaleY + OffsetY);
        const float range = std::max(0.06f, z * (0.03f + next() * 0.20f));
        lights.push_back({{x, y, z}, range, {0, 0, -1}, i % 3 == 0 ? 0.65f : -2.0f,
                          {0.15f + next(), 0.15f + next(), 0.15f + next()}, 0.5f + next() * 2.0f});
    }
    return lights;
}

void report(Benchmark& bench, const char* scene, const std::vector<Light>& lights, bool dense = false)
{
    std::vector<Result> reference;
    for (UINT slices : {0u, 1u, DepthSlices})
    {
        Timings timings;
        auto pixels = bench.run(lights, slices, timings);
        float maxError = 0;
        float peakEvaluations = 0;
        if (!slices)
        {
            if (!lights.empty() && std::none_of(pixels.begin(), pixels.end(), [](Result p) { return p.energy[0] > 0; }))
                throw std::runtime_error("Reference produced no light");
            reference = pixels;
        }
        for (UINT i = 0; i < PixelCount; i++)
        {
            const auto& pixel = pixels[i];
            if (!std::isfinite(pixel.evaluations) || pixel.evaluations < 0 || pixel.evaluations > lights.size() ||
                (dense && pixel.evaluations != lights.size()))
                throw std::runtime_error(std::string(scene) + " invalid light count at pixel " + std::to_string(i));
            peakEvaluations = std::max(peakEvaluations, pixel.evaluations);
            for (int channel = 0; channel < 3; channel++)
            {
                const float energy = pixel.energy[channel];
                const float expected = reference[i].energy[channel];
                const float error = std::abs(energy - expected);
                if (!std::isfinite(energy) || (lights.empty() && energy != 0) || error > 2e-5f * std::max(1.0f, expected))
                    throw std::runtime_error(std::string(scene) + " RGB mismatch at pixel " + std::to_string(i));
                maxError = std::max(maxError, error);
            }
        }

        const double evaluations = std::accumulate(pixels.begin(), pixels.end(), 0.0,
            [](double sum, Result p) { return sum + p.evaluations; }) / PixelCount;
        std::cout << scene << ',' << lights.size() << ',' << slices << ',' << static_cast<UINT>(peakEvaluations) << ','
                  << std::setprecision(7) << maxError << ',' << std::fixed << std::setprecision(3) << evaluations << ','
                  << timings.build << ',' << timings.shade << ',' << timings.total << '\n';
    }
}
}

int wmain(int argc, wchar_t** argv)
{
    if (!(argc == 2 || (argc == 3 && std::wstring(argv[2]) == L"--warp")))
    {
        std::cerr << "usage: clustered-lighting.exe path/to/lighting.hlsl [--warp]\n";
        return 2;
    }
    try
    {
        const bool warp = argc == 3;
        Benchmark bench(argv[1], warp);
        std::cout << "D3D11 " << (warp ? "WARP" : "hardware") << ", " << Width << 'x' << Height << '\n'
                  << "scene,lights,slices,peak_evals,max_rgb_error,evals_per_pixel,build_ms,shade_ms,total_ms\n";
        report(bench, "empty", {});
        report(bench, "behind_camera", {{{0, 0, -0.02f}, 0.3f, {0, 0, 1}, -2}});
        report(bench, "offscreen_spot", {{{5.55f, 0, 5}, 1.2f, {-1, 0, 0}, 0.65f}});
        report(bench, "current_consumer_cap", distributedLights(8));
        report(bench, "current_scan_cap", distributedLights(64));
        report(bench, "many", distributedLights(256));
        auto dense = distributedLights(1025);
        for (auto& light : dense)
        {
            std::fill_n(light.position, 3, 0.0f);
            light.range = 300;
            light.cosOuter = -2;
        }
        report(bench, "all_overlap", dense, true);
    }
    catch (const std::exception& e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}

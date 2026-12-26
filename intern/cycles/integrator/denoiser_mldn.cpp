/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#ifdef WITH_MLDN

#  include "util/windows.h"

#  include <d3d12.h>
#  include <d3dcompiler.h>
#  include <dxgi1_4.h>
#  include <wrl/client.h>

#  include <nr_mldn_loader.h>

#  include <nr_mldn_d3d12.h>

#  include "integrator/denoiser_mldn.h"

#  include "device/hip/device_impl.h"
#  include "device/hip/queue.h"

#  include "kernel/types.h"

#  include "util/log.h"
#  include "util/map.h"
#  include "util/projection.h"
#  include "util/string.h"
#  include "util/thread.h"
#  include "util/time.h"
#  include "util/transform.h"

using Microsoft::WRL::ComPtr;

CCL_NAMESPACE_BEGIN

/* Smallest image size the denoiser is used for, in pixels along each axis. */
static const int MLDN_MIN_SIZE = 64;

/* Longest time to wait for a frame on the GPU. */
static const DWORD MLDN_TIMEOUT_MS = 10000;

static PassType get_actual_display_pass_type(const BufferParams &buffer_params)
{
  return buffer_params.get_actual_display_pass(PASS_COMBINED, PassMode::DENOISED)->type;
}

/* --------------------------------------------------------------------
 * Libraries, loaded on first use so that nothing is required when the denoiser is not used.
 */

/* HIP external semaphore API, which is not part of HIPEW. */
struct HIPExternalSemaphoreHandleDesc {
  int type;
  union {
    int fd;
    struct {
      void *handle;
      const void *name;
    } win32;
    const void *nv_sci_sync;
  } handle;
  unsigned int flags;
  unsigned int reserved[16];
};

struct HIPExternalSemaphoreSignalParams {
  struct {
    unsigned long long fence_value;
    unsigned long long nv_sci_sync;
    unsigned long long keyed_mutex;
    unsigned int reserved[12];
  } params;
  unsigned int flags;
  unsigned int reserved[16];
};

static const int HIP_EXTERNAL_SEMAPHORE_D3D12_FENCE = 4;
static const int HIP_EXTERNAL_MEMORY_DEDICATED = 1;

struct MLDNLibrary {
  MlDnLoader mldn = {};

  hipError_t(HIPAPI *hip_import_semaphore)(void **semaphore,
                                           const HIPExternalSemaphoreHandleDesc *desc) = nullptr;
  hipError_t(HIPAPI *hip_signal_semaphores)(void *const *semaphores,
                                            const HIPExternalSemaphoreSignalParams *params,
                                            unsigned int num_semaphores,
                                            hipStream_t stream) = nullptr;
  hipError_t(HIPAPI *hip_destroy_semaphore)(void *semaphore) = nullptr;

  decltype(&::CreateDXGIFactory1) create_dxgi_factory = nullptr;
  PFN_D3D12_CREATE_DEVICE create_device = nullptr;
  PFN_D3D12_SERIALIZE_ROOT_SIGNATURE serialize_root_signature = nullptr;
  pD3DCompile compile_shader = nullptr;

  bool valid = false;

  static const MLDNLibrary &get()
  {
    static const MLDNLibrary library;
    return library;
  }

 private:
  template<typename T> static bool find(HMODULE module, const char *name, T &function)
  {
    function = module ? reinterpret_cast<T>(
                            reinterpret_cast<void *>(GetProcAddress(module, name))) :
                        nullptr;
    return function != nullptr;
  }

  MLDNLibrary()
  {
    const MlDnResult result = mldnLoaderOpen(&mldn, nullptr);
    if (result != MLDN_SUCCESS) {
      LOG_INFO << "MLDN: " << MLDN_DLL_NAME
               << (result == MLDN_ERROR_NOT_FOUND ? " not found" : " has an incompatible version");
      return;
    }

    HMODULE hip = GetModuleHandleA("amdhip64_7.dll");
    if (hip == nullptr) {
      hip = GetModuleHandleA("amdhip64_6.dll");
    }
    const DWORD flags = LOAD_LIBRARY_SEARCH_SYSTEM32;
    HMODULE dxgi = LoadLibraryExA("dxgi.dll", nullptr, flags);
    HMODULE d3d12 = LoadLibraryExA("d3d12.dll", nullptr, flags);
    HMODULE compiler = LoadLibraryExA("d3dcompiler_47.dll", nullptr, flags);

    valid = find(hip, "hipImportExternalSemaphore", hip_import_semaphore) &&
            find(hip, "hipSignalExternalSemaphoresAsync", hip_signal_semaphores) &&
            find(hip, "hipDestroyExternalSemaphore", hip_destroy_semaphore) &&
            find(dxgi, "CreateDXGIFactory1", create_dxgi_factory) &&
            find(d3d12, "D3D12CreateDevice", create_device) &&
            find(d3d12, "D3D12SerializeRootSignature", serialize_root_signature) &&
            find(compiler, "D3DCompile", compile_shader);

    if (!valid) {
      LOG_INFO << "MLDN: the HIP or Direct3D 12 runtime misses required functions";
    }
  }
};

/* Find the Direct3D adapter of a HIP device. */
static ComPtr<IDXGIAdapter1> find_adapter(const MLDNLibrary &library, const int hip_device_num)
{
  hipDeviceProp_t props = {};
  if (hipGetDeviceProperties(&props, hip_device_num) != hipSuccess) {
    return nullptr;
  }

  ComPtr<IDXGIFactory1> factory;
  if (FAILED(library.create_dxgi_factory(IID_PPV_ARGS(&factory)))) {
    return nullptr;
  }

  ComPtr<IDXGIAdapter1> adapter;
  for (UINT i = 0; factory->EnumAdapters1(i, adapter.ReleaseAndGetAddressOf()) == S_OK; i++) {
    DXGI_ADAPTER_DESC1 desc;
    if (SUCCEEDED(adapter->GetDesc1(&desc)) &&
        memcmp(&desc.AdapterLuid, props.luid, sizeof(LUID)) == 0)
    {
      return adapter;
    }
  }

  return nullptr;
}

static void MLDN_CALL mldn_log(void * /*user_data*/, const uint32_t level, const char *message)
{
  if (level == MLDN_LOG_ERROR) {
    LOG_ERROR << "MLDN: " << message;
  }
  else if (level == MLDN_LOG_WARNING) {
    LOG_WARNING << "MLDN: " << message;
  }
  else {
    LOG_DEBUG << "MLDN: " << message;
  }
}

/* --------------------------------------------------------------------
 * Conversion between the render buffer and textures.
 */

/* Cycles stores an interleaved buffer with the bottom row first, MLDN reads textures with the top
 * row first. Layout matches #MLDNShaderParams. */
static const char *MLDN_SHADER = R"(
cbuffer Params : register(b0)
{
  uint4 render_layout;  /* First pixel, row stride, pass stride. */
  uint4 output_layout;  /* First pixel, row stride, pass stride, number of components. */
  uint4 size;           /* Render size, output size. */
  uint4 passes_a;       /* Color, depth, diffuse albedo, specular albedo. */
  uint4 passes_b;       /* Normal, roughness, motion, specular motion. */
  float4 depth_params;  /* Near clip, background depth, offset. */
  float4 misc;          /* Jitter, pass scale, whether the output needs to be resized. */
  float4 camera_x;      /* Camera to world rotation. */
  float4 camera_y;
  float4 camera_z;
};

RWByteAddressBuffer render_buffer : register(u0);

RWTexture2D<float4> rw_color : register(u1);
RWTexture2D<float> rw_depth : register(u2);
RWTexture2D<float4> rw_diffuse_albedo : register(u3);
RWTexture2D<float4> rw_specular_albedo : register(u4);
RWTexture2D<float4> rw_normal_roughness : register(u5);
RWTexture2D<float2> rw_motion : register(u6);
RWTexture2D<float2> rw_specular_motion : register(u7);

Texture2D<float4> tex_output : register(t0);
Texture2D<float4> tex_color : register(t1);
SamplerState linear_clamp : register(s0);

float finite(uint value)
{
  return (value & 0x7f800000) == 0x7f800000 ? 0.0 : asfloat(value);
}

float read1(uint pixel, uint channel)
{
  return finite(render_buffer.Load((pixel + channel) * 4)) * misc.z;
}

float2 read2(uint pixel, uint channel)
{
  const uint2 value = render_buffer.Load2((pixel + channel) * 4);
  return float2(finite(value.x), finite(value.y)) * misc.z;
}

float3 read3(uint pixel, uint channel)
{
  const uint3 value = render_buffer.Load3((pixel + channel) * 4);
  return float3(finite(value.x), finite(value.y), finite(value.z)) * misc.z;
}

[numthreads(8, 8, 1)] void prepare(uint2 id : SV_DispatchThreadID)
{
  if (any(id >= size.xy)) {
    return;
  }

  const uint y = size.y - 1 - id.y;
  const uint pixel = (render_layout.x + id.x + y * render_layout.y) * render_layout.z;

  /* The color is already divided by the number of samples. */
  const uint4 color = render_buffer.Load4((pixel + passes_a.x) * 4);
  rw_color[id] = float4(clamp(finite(color.x), 0.0, 65504.0),
                        clamp(finite(color.y), 0.0, 65504.0),
                        clamp(finite(color.z), 0.0, 65504.0),
                        output_layout.w > 3 ? saturate(finite(color.w)) : 1.0);

  /* Reversed depth, with the background exactly at zero. */
  const float z = read1(pixel, passes_a.y);
  rw_depth[id] = z >= depth_params.y ?
                     0.0 :
                     saturate(depth_params.x / max(z + depth_params.z, depth_params.x));

  const float3 diffuse_albedo = read3(pixel, passes_a.z);
  const float3 specular_albedo = read3(pixel, passes_a.w);
  rw_diffuse_albedo[id] = float4(saturate(diffuse_albedo), 1.0);
  rw_specular_albedo[id] = float4(saturate(specular_albedo), 1.0);

  /* The roughness pass is the average of all closures weighted by their albedo, where diffuse ones
   * have a roughness of one. Only the roughness of the specular closures is needed. */
  const float diffuse_weight = dot(diffuse_albedo, 1.0 / 3.0);
  const float specular_weight = dot(specular_albedo, 1.0 / 3.0);
  float roughness = read1(pixel, passes_b.y);
  if (specular_weight > 1e-4) {
    roughness = (roughness * (diffuse_weight + specular_weight) - diffuse_weight) /
                specular_weight;
  }

  /* From camera to world space. Surfaces without a normal face the camera. */
  float3 normal = read3(pixel, passes_b.x);
  const float normal_length = length(normal);
  normal = normal_length > 1e-4 ? normal / normal_length : float3(0.0, 0.0, -1.0);
  rw_normal_roughness[id] = float4(dot(camera_x.xyz, normal),
                                   dot(camera_y.xyz, normal),
                                   dot(camera_z.xyz, normal),
                                   saturate(roughness));

  /* Specular motion is zero where the path was not reflected. */
  const float2 motion = read2(pixel, passes_b.z);
  float2 specular_motion = read2(pixel, passes_b.w);
  if (all(specular_motion == 0.0)) {
    specular_motion = motion;
  }
  rw_motion[id] = float2(motion.x, -motion.y);
  rw_specular_motion[id] = float2(specular_motion.x, -specular_motion.y);
}

[numthreads(8, 8, 1)] void resolve(uint2 id : SV_DispatchThreadID)
{
  if (any(id >= size.zw)) {
    return;
  }

  const uint y = size.w - 1 - id.y;
  const uint pixel = (output_layout.x + id.x + y * output_layout.y) * output_layout.z + passes_a.x;

  const float2 uv = (float2(id) + 0.5) / float2(size.zw);
  const float3 color = misc.w != 0.0 ? tex_output.SampleLevel(linear_clamp, uv, 0).rgb :
                                       tex_output.Load(int3(id, 0)).rgb;

  if (output_layout.w > 3) {
    /* The denoiser has no alpha output, resize the input. */
    const float2 jitter = float2(misc.x, -misc.y) / float2(size.xy);
    const float alpha = tex_color.SampleLevel(linear_clamp, uv + jitter, 0).a;
    render_buffer.Store4(pixel * 4, asuint(float4(color, alpha)));
  }
  else {
    render_buffer.Store3(pixel * 4, asuint(color));
  }
}
)";

struct MLDNShaderParams {
  uint render_layout[4];
  uint output_layout[4];
  uint size[4];
  uint passes_a[4];
  uint passes_b[4];
  float depth_params[4];
  float misc[4];
  float camera_x[4];
  float camera_y[4];
  float camera_z[4];
};

/* --------------------------------------------------------------------
 * State.
 */

struct MLDNDenoiser::State {
  /* Inputs, in the order of the writable textures in the shader. */
  enum Texture {
    TEX_COLOR,
    TEX_DEPTH,
    TEX_DIFFUSE_ALBEDO,
    TEX_SPECULAR_ALBEDO,
    TEX_NORMAL_ROUGHNESS,
    TEX_MOTION,
    TEX_SPECULAR_MOTION,
    TEX_NUM,
  };

  struct TextureInfo {
    uint32_t input;
    DXGI_FORMAT format;
  };

  static const TextureInfo &texture_info(const int index)
  {
    static const TextureInfo info[TEX_NUM] = {
        {MLDN_INPUT_COLOR, DXGI_FORMAT_R16G16B16A16_FLOAT},
        {MLDN_INPUT_DEPTH, DXGI_FORMAT_R32_FLOAT},
        {MLDN_INPUT_DIFFUSE_ALBEDO, DXGI_FORMAT_R16G16B16A16_FLOAT},
        {MLDN_INPUT_SPECULAR_ALBEDO, DXGI_FORMAT_R16G16B16A16_FLOAT},
        {MLDN_INPUT_NORMALS, DXGI_FORMAT_R16G16B16A16_FLOAT},
        {MLDN_INPUT_MOTION, DXGI_FORMAT_R32G32_FLOAT},
        {MLDN_INPUT_SPECULAR_MOTION, DXGI_FORMAT_R32G32_FLOAT},
    };
    return info[index];
  }

  const MLDNLibrary &library = MLDNLibrary::get();

  ComPtr<ID3D12Device> device;
  ComPtr<ID3D12CommandQueue> queue;
  ComPtr<ID3D12CommandAllocator> allocator;
  ComPtr<ID3D12GraphicsCommandList> list;
  ComPtr<ID3D12RootSignature> root_signature;
  ComPtr<ID3D12PipelineState> pipeline_prepare;
  ComPtr<ID3D12PipelineState> pipeline_resolve;
  ComPtr<ID3D12DescriptorHeap> descriptors;

  /* Orders work between HIP and Direct3D. */
  ComPtr<ID3D12Fence> fence;
  HANDLE fence_event = nullptr;
  uint64_t fence_value = 0;
  void *hip_semaphore = nullptr;

  /* Memory which is visible to both HIP and Direct3D. */
  ComPtr<ID3D12Resource> shared_buffer;
  size_t shared_size = 0;
  hipExternalMemory_t hip_memory = nullptr;
  hipDeviceptr_t hip_pointer = 0;

  ComPtr<ID3D12Resource> textures[TEX_NUM];
  ComPtr<ID3D12Resource> output;

  MlDnInstance instance = nullptr;
  MlDnContext context = nullptr;

  /* Parameters the context is created for. */
  int render_width = 0;
  int render_height = 0;
  int output_width = 0;
  int output_height = 0;
  DenoiserQuality quality = DENOISER_QUALITY_HIGH;
  bool normal_detail = true;
  bool resize_output = false;

  uint32_t frame_index = 0;
  double last_frame_time = 0.0;

  /* Camera. */
  bool has_camera = false;
  bool has_projection = false;
  float world_to_view[16] = {};
  Transform camera_to_world = {};
  ProjectionTransform raster_to_camera = {};
  bool is_orthographic = false;
  float near_clip = 0.0f;
  /* Value of the depth pass at the camera, and from which on it is the background. */
  float camera_depth = 0.0f;
  float background_depth = 0.0f;

  ~State()
  {
    wait_for_gpu();
    free_context();
    free_shared_buffer();
    if (instance) {
      library.mldn.DestroyInstance(instance);
    }
    if (hip_semaphore) {
      library.hip_destroy_semaphore(hip_semaphore);
    }
    if (fence_event) {
      CloseHandle(fence_event);
    }
  }

  /* Wait until all submitted work is done. */
  bool wait_for_gpu()
  {
    if (!fence || fence->GetCompletedValue() >= fence_value) {
      return !device || device->GetDeviceRemovedReason() == S_OK;
    }
    if (FAILED(fence->SetEventOnCompletion(fence_value, fence_event))) {
      return false;
    }
    if (WaitForSingleObject(fence_event, MLDN_TIMEOUT_MS) != WAIT_OBJECT_0) {
      return false;
    }
    return device->GetDeviceRemovedReason() == S_OK;
  }

  void free_context()
  {
    if (context) {
      library.mldn.DestroyContext(context);
      context = nullptr;
    }
    for (ComPtr<ID3D12Resource> &texture : textures) {
      texture.Reset();
    }
    output.Reset();
    render_width = render_height = output_width = output_height = 0;
  }

  void free_shared_buffer()
  {
    if (hip_memory) {
      hipDestroyExternalMemory(hip_memory);
      hip_memory = nullptr;
    }
    hip_pointer = 0;
    shared_buffer.Reset();
    shared_size = 0;
  }

  /* Create everything which does not depend on the image size. Returns an error message, empty on
   * success. */
  string init(const int hip_device_num)
  {
    if (!library.valid) {
      return "MLDN library is not available";
    }

    const ComPtr<IDXGIAdapter1> adapter = find_adapter(library, hip_device_num);
    if (!adapter ||
        FAILED(library.create_device(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device))))
    {
      return "Failed to create a Direct3D 12 device for MLDN";
    }

    D3D12_COMMAND_QUEUE_DESC queue_desc = {};
    queue_desc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    if (FAILED(device->CreateCommandQueue(&queue_desc, IID_PPV_ARGS(&queue))) ||
        FAILED(device->CreateCommandAllocator(queue_desc.Type, IID_PPV_ARGS(&allocator))) ||
        FAILED(device->CreateCommandList(
            0, queue_desc.Type, allocator.Get(), nullptr, IID_PPV_ARGS(&list))) ||
        FAILED(list->Close()))
    {
      return "Failed to create a Direct3D 12 command queue for MLDN";
    }

    /* Fence. */
    fence_event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    HANDLE handle = nullptr;
    if (fence_event == nullptr ||
        FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&fence))) ||
        FAILED(device->CreateSharedHandle(fence.Get(), nullptr, GENERIC_ALL, nullptr, &handle)))
    {
      return "Failed to create a shared fence for MLDN";
    }
    HIPExternalSemaphoreHandleDesc semaphore_desc = {};
    semaphore_desc.type = HIP_EXTERNAL_SEMAPHORE_D3D12_FENCE;
    semaphore_desc.handle.win32.handle = handle;
    const hipError_t result = library.hip_import_semaphore(&hip_semaphore, &semaphore_desc);
    CloseHandle(handle);
    if (result != hipSuccess) {
      hip_semaphore = nullptr;
      return string_printf("Failed to share a fence between HIP and Direct3D 12 (%s)",
                           hipewErrorString(result));
    }

    if (!init_pipelines()) {
      return "Failed to create Direct3D 12 pipelines for MLDN";
    }

    MLDN_INIT(MlDnInstanceCreateInfo, MLDN_STYPE_INSTANCE_CREATE_INFO, info);
    info.contractVersion = MLDN_CONTRACT_VERSION;
    info.appName = "Cycles";
    info.engineName = "Cycles";
    info.logCallback = mldn_log;
    if (library.mldn.CreateInstance(&info, &instance) < MLDN_SUCCESS) {
      return string("Failed to initialize MLDN: ") + library.mldn.GetLastError();
    }

    return "";
  }

  bool init_pipelines()
  {
    D3D12_DESCRIPTOR_RANGE ranges[2] = {};
    ranges[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
    ranges[0].NumDescriptors = TEX_NUM;
    ranges[0].BaseShaderRegister = 1;
    ranges[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    ranges[1].NumDescriptors = 2;

    D3D12_ROOT_PARAMETER root_params[4] = {};
    root_params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    root_params[0].Constants.Num32BitValues = sizeof(MLDNShaderParams) / 4;
    root_params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    for (int i = 0; i < 2; i++) {
      root_params[2 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
      root_params[2 + i].DescriptorTable.NumDescriptorRanges = 1;
      root_params[2 + i].DescriptorTable.pDescriptorRanges = &ranges[i];
    }

    D3D12_STATIC_SAMPLER_DESC sampler = {};
    sampler.Filter = D3D12_FILTER_MIN_MAG_LINEAR_MIP_POINT;
    sampler.AddressU = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    sampler.AddressV = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    sampler.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    sampler.MaxLOD = D3D12_FLOAT32_MAX;

    D3D12_ROOT_SIGNATURE_DESC root_desc = {};
    root_desc.NumParameters = 4;
    root_desc.pParameters = root_params;
    root_desc.NumStaticSamplers = 1;
    root_desc.pStaticSamplers = &sampler;

    ComPtr<ID3DBlob> blob;
    ComPtr<ID3DBlob> errors;
    if (FAILED(library.serialize_root_signature(
            &root_desc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &errors)) ||
        FAILED(device->CreateRootSignature(
            0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&root_signature))))
    {
      return false;
    }

    if (!init_pipeline("prepare", pipeline_prepare) || !init_pipeline("resolve", pipeline_resolve))
    {
      return false;
    }

    D3D12_DESCRIPTOR_HEAP_DESC heap_desc = {};
    heap_desc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    heap_desc.NumDescriptors = TEX_NUM + 2;
    heap_desc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    return SUCCEEDED(device->CreateDescriptorHeap(&heap_desc, IID_PPV_ARGS(&descriptors)));
  }

  bool init_pipeline(const char *entry_point, ComPtr<ID3D12PipelineState> &pipeline)
  {
    ComPtr<ID3DBlob> blob;
    ComPtr<ID3DBlob> errors;
    if (FAILED(library.compile_shader(MLDN_SHADER,
                                      strlen(MLDN_SHADER),
                                      "mldn_convert",
                                      nullptr,
                                      nullptr,
                                      entry_point,
                                      "cs_5_0",
                                      D3DCOMPILE_OPTIMIZATION_LEVEL3,
                                      0,
                                      &blob,
                                      &errors)))
    {
      if (errors) {
        LOG_ERROR << "MLDN: " << static_cast<const char *>(errors->GetBufferPointer());
      }
      return false;
    }

    D3D12_COMPUTE_PIPELINE_STATE_DESC desc = {};
    desc.pRootSignature = root_signature.Get();
    desc.CS = {blob->GetBufferPointer(), blob->GetBufferSize()};
    return SUCCEEDED(device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&pipeline)));
  }

  ComPtr<ID3D12Resource> create_texture(const int width, const int height, const DXGI_FORMAT format)
  {
    D3D12_HEAP_PROPERTIES heap = {};
    heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC desc = {};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    desc.Width = width;
    desc.Height = height;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.Format = format;
    desc.SampleDesc.Count = 1;
    desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

    ComPtr<ID3D12Resource> texture;
    if (FAILED(device->CreateCommittedResource(&heap,
                                               D3D12_HEAP_FLAG_NONE,
                                               &desc,
                                               D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                               nullptr,
                                               IID_PPV_ARGS(&texture))))
    {
      return nullptr;
    }
    return texture;
  }

  /* Make sure the shared buffer has at least the given size in bytes. */
  string ensure_shared_buffer(const size_t size)
  {
    if (size <= shared_size) {
      return "";
    }
    free_shared_buffer();

    D3D12_HEAP_PROPERTIES heap = {};
    heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC desc = {};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = size;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    HANDLE handle = nullptr;
    if (FAILED(device->CreateCommittedResource(&heap,
                                               D3D12_HEAP_FLAG_SHARED,
                                               &desc,
                                               D3D12_RESOURCE_STATE_COMMON,
                                               nullptr,
                                               IID_PPV_ARGS(&shared_buffer))) ||
        FAILED(device->CreateSharedHandle(
            shared_buffer.Get(), nullptr, GENERIC_ALL, nullptr, &handle)))
    {
      free_shared_buffer();
      return "Out of memory for the MLDN denoiser";
    }

    hipExternalMemoryHandleDesc memory_desc = {};
    memory_desc.type = hipExternalMemoryHandleTypeD3D12Resource;
    memory_desc.handle.win32.handle = handle;
    memory_desc.size = device->GetResourceAllocationInfo(0, 1, &desc).SizeInBytes;
    memory_desc.flags = HIP_EXTERNAL_MEMORY_DEDICATED;
    hipError_t result = hipImportExternalMemory(&hip_memory, &memory_desc);
    CloseHandle(handle);

    void *pointer = nullptr;
    if (result == hipSuccess) {
      hipExternalMemoryBufferDesc buffer_desc = {};
      buffer_desc.size = size;
      result = hipExternalMemoryGetMappedBuffer(&pointer, hip_memory, &buffer_desc);
    }
    else {
      hip_memory = nullptr;
    }
    if (result != hipSuccess) {
      free_shared_buffer();
      return string_printf("Failed to share memory between HIP and Direct3D 12 (%s)",
                           hipewErrorString(result));
    }

    hip_pointer = reinterpret_cast<hipDeviceptr_t>(pointer);
    shared_size = size;
    return "";
  }

  /* Create textures and the MLDN context for the current image size. */
  string create_context()
  {
    for (int i = 0; i < TEX_NUM; i++) {
      textures[i] = create_texture(render_width, render_height, texture_info(i).format);
      if (!textures[i]) {
        return "Out of memory for the MLDN denoiser";
      }
    }

    MlDnInputDesc inputs[TEX_NUM] = {};
    for (int i = 0; i < TEX_NUM; i++) {
      inputs[i].sType = MLDN_STYPE_INPUT_DESC;
      inputs[i].size = sizeof(MlDnInputDesc);
      inputs[i].input = texture_info(i).input;
    }

    MLDN_INIT(MlDnConventions, MLDN_STYPE_CONVENTIONS, conventions);
    conventions.motionUnits = MLDN_MOTION_UNITS_PIXELS;
    conventions.motionDirection = MLDN_MOTION_CURRENT_TO_PREVIOUS;
    conventions.depthType = MLDN_DEPTH_HARDWARE;
    conventions.depthDirection = MLDN_DEPTH_DIRECTION_REVERSED;
    conventions.normalsSpace = MLDN_NORMALS_SPACE_WORLD;
    conventions.normalsEncoding = MLDN_NORMALS_ENCODING_AUTO;
    conventions.roughnessSource = MLDN_ROUGHNESS_SOURCE_NORMALS_W;
    conventions.roughnessConvention = MLDN_ROUGHNESS_PERCEPTUAL;
    conventions.albedoEncoding = MLDN_ALBEDO_LINEAR;
    conventions.matrixLayout = MLDN_MATRIX_ROW_MAJOR;

    MLDN_INIT(MlDnD3D12Device, MLDN_STYPE_D3D12_DEVICE, mldn_device);
    mldn_device.device = device.Get();

    MLDN_INIT(MlDnContextCreateInfo, MLDN_STYPE_CONTEXT_CREATE_INFO, info);
    info.pNext = &conventions;
    info.device = &mldn_device;
    info.model.version = (quality == DENOISER_QUALITY_FAST) ? MLDN_MODEL_AUTO_PREFER_PERFORMANCE :
                                                              MLDN_MODEL_AUTO_PREFER_QUALITY;
    info.maxRenderSize = {uint32_t(render_width), uint32_t(render_height)};
    info.maxDisplaySize = {uint32_t(output_width), uint32_t(output_height)};
    info.upscalerHint = MLDN_UPSCALER_AUTO;
    info.inputCount = TEX_NUM;
    info.inputs = inputs;

    MLDN_INIT(MlDnNegotiation, MLDN_STYPE_NEGOTIATION, negotiation);
    if (library.mldn.CreateContext(instance, &info, &context, &negotiation) < MLDN_SUCCESS) {
      context = nullptr;
      return string("Failed to create the MLDN denoiser: ") + library.mldn.GetLastError();
    }

    LOG_INFO << "MLDN: model " << MLDN_VERSION_MAJOR(negotiation.model.version) << "."
             << MLDN_VERSION_MINOR(negotiation.model.version) << "."
             << MLDN_VERSION_PATCH(negotiation.model.version) << ", upscaler "
             << (negotiation.upscalerName ? negotiation.upscalerName : "none") << ", "
             << render_width << "x" << render_height << " to " << output_width << "x"
             << output_height;

    const string setting = string_printf("v%u.shading.normal_detail",
                                         uint(MLDN_VERSION_MAJOR(negotiation.model.version)));
    if (library.mldn.SetSetting(context, setting.c_str(), normal_detail ? 1.0 : 0.0) <
        MLDN_SUCCESS)
    {
      LOG_WARNING << "MLDN: failed to set " << setting;
    }

    /* Without an upscaler the result has the size of the input. */
    const bool has_upscaler = negotiation.upscaler != MLDN_UPSCALER_NONE;
    resize_output = !has_upscaler && (render_width != output_width || render_height != output_height);
    output = create_texture(has_upscaler ? output_width : render_width,
                            has_upscaler ? output_height : render_height,
                            DXGI_FORMAT_R16G16B16A16_FLOAT);
    if (!output) {
      return "Out of memory for the MLDN denoiser";
    }

    /* Descriptors. */
    const UINT step = device->GetDescriptorHandleIncrementSize(
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    D3D12_CPU_DESCRIPTOR_HANDLE descriptor = descriptors->GetCPUDescriptorHandleForHeapStart();
    for (int i = 0; i < TEX_NUM; i++) {
      device->CreateUnorderedAccessView(textures[i].Get(), nullptr, nullptr, descriptor);
      descriptor.ptr += step;
    }
    device->CreateShaderResourceView(output.Get(), nullptr, descriptor);
    descriptor.ptr += step;
    device->CreateShaderResourceView(textures[TEX_COLOR].Get(), nullptr, descriptor);

    frame_index = 0;

    return "";
  }

  void transition_inputs(const D3D12_RESOURCE_STATES before, const D3D12_RESOURCE_STATES after)
  {
    D3D12_RESOURCE_BARRIER barriers[TEX_NUM] = {};
    for (int i = 0; i < TEX_NUM; i++) {
      barriers[i] = transition(textures[i].Get(), before, after);
    }
    list->ResourceBarrier(TEX_NUM, barriers);
  }

  static D3D12_RESOURCE_BARRIER transition(ID3D12Resource *resource,
                                           const D3D12_RESOURCE_STATES before,
                                           const D3D12_RESOURCE_STATES after)
  {
    D3D12_RESOURCE_BARRIER barrier = {};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition.pResource = resource;
    barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    barrier.Transition.StateBefore = before;
    barrier.Transition.StateAfter = after;
    return barrier;
  }

  void dispatch(ID3D12PipelineState *pipeline,
                const MLDNShaderParams &params,
                const int width,
                const int height)
  {
    D3D12_GPU_DESCRIPTOR_HANDLE table = descriptors->GetGPUDescriptorHandleForHeapStart();
    ID3D12DescriptorHeap *heaps[] = {descriptors.Get()};
    list->SetDescriptorHeaps(1, heaps);
    list->SetComputeRootSignature(root_signature.Get());
    list->SetPipelineState(pipeline);
    list->SetComputeRoot32BitConstants(0, sizeof(params) / 4, &params, 0);
    list->SetComputeRootUnorderedAccessView(1, shared_buffer->GetGPUVirtualAddress());
    list->SetComputeRootDescriptorTable(2, table);
    table.ptr += TEX_NUM * uint64_t(device->GetDescriptorHandleIncrementSize(
                               D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV));
    list->SetComputeRootDescriptorTable(3, table);
    list->Dispatch((width + 7) / 8, (height + 7) / 8, 1);
  }

  /* Projection for the given region of the image, in raster space. An orthographic camera is
   * described as a perspective one which is far behind the actual camera, `offset` is how far.
   * `near_depth` is the distance of the near plane. */
  void get_projection(const int x,
                      const int y,
                      const int width,
                      const int height,
                      float view_to_clip[16],
                      float &offset,
                      float &near_depth) const
  {
    const float3 bottom_left = transform_perspective(
        &raster_to_camera, make_float3(float(x), float(y), 0.0f));
    const float3 top_right = transform_perspective(
        &raster_to_camera, make_float3(float(x + width), float(y + height), 0.0f));

    float left, right, bottom, top;
    if (is_orthographic) {
      offset = 20.0f * max(fabsf(top_right.x - bottom_left.x), fabsf(top_right.y - bottom_left.y));
      near_depth = 0.01f * offset;
      left = bottom_left.x / offset;
      right = top_right.x / offset;
      bottom = bottom_left.y / offset;
      top = top_right.y / offset;
    }
    else {
      offset = 0.0f;
      near_depth = near_clip;
      left = bottom_left.x / bottom_left.z;
      right = top_right.x / top_right.z;
      bottom = bottom_left.y / bottom_left.z;
      top = top_right.y / top_right.z;
    }

    memset(view_to_clip, 0, sizeof(float) * 16);
    view_to_clip[0] = 2.0f / (right - left);
    view_to_clip[5] = 2.0f / (top - bottom);
    view_to_clip[8] = -(right + left) / (right - left);
    view_to_clip[9] = -(top + bottom) / (top - bottom);
    view_to_clip[11] = 1.0f;
    view_to_clip[14] = near_depth;
  }
};

/* --------------------------------------------------------------------
 * Denoiser.
 */

MLDNDenoiser::MLDNDenoiser(Device *denoiser_device, const DenoiseParams &params)
    : DenoiserGPU(denoiser_device, params)
{
  HIPDevice *const hip_device = static_cast<HIPDevice *>(denoiser_device_);
  const HIPContextScope scope(hip_device);

  state_ = make_unique<State>();
  const string error = state_->init(hip_device->hipDevId);
  if (!error.empty()) {
    state_.reset();
    set_error(error);
  }
}

MLDNDenoiser::~MLDNDenoiser()
{
  HIPDevice *const hip_device = static_cast<HIPDevice *>(denoiser_device_);
  const HIPContextScope scope(hip_device);

  denoiser_queue_->synchronize();
  state_.reset();
}

bool MLDNDenoiser::is_device_supported(const DeviceInfo &device)
{
  if (device.type != DEVICE_HIP) {
    return false;
  }

  /* This is called often, and loading libraries and enumerating adapters is slow. */
  static thread_mutex mutex;
  static map<int, bool> supported_cache;

  const thread_scoped_lock lock(mutex);
  if (const auto it = supported_cache.find(device.num); it != supported_cache.end()) {
    return it->second;
  }

  const MLDNLibrary &library = MLDNLibrary::get();
  const bool supported = library.valid && find_adapter(library, device.num) != nullptr;
  supported_cache.emplace(device.num, supported);
  return supported;
}

void MLDNDenoiser::set_camera(const KernelCamera &kernel_camera)
{
  if (!state_) {
    return;
  }

  state_->has_camera = true;
  state_->has_projection = kernel_camera.type == CAMERA_PERSPECTIVE ||
                           kernel_camera.type == CAMERA_ORTHOGRAPHIC;
  state_->is_orthographic = kernel_camera.type == CAMERA_ORTHOGRAPHIC;
  state_->camera_to_world = kernel_camera.cameratoworld;
  state_->raster_to_camera = kernel_camera.rastertocamera;
  state_->near_clip = max(kernel_camera.nearclip, 1e-5f);

  /* The depth pass starts at the near clip plane when that is behind the camera, which is the case
   * for orthographic views. The background is at the far clip plane. When that is infinite it is
   * the largest value, divided by the number of samples. */
  const float near_depth = max(kernel_camera.nearclip, 0.0f);
  state_->camera_depth = near_depth - kernel_camera.nearclip;
  state_->background_depth = (kernel_camera.cliplength == FLT_MAX) ?
                                 1e30f :
                                 (near_depth + kernel_camera.cliplength) * 0.9999f;

  /* Rows of the transform are columns of the matrix, for row vectors. */
  const Transform &world_to_camera = kernel_camera.worldtocamera;
  for (int i = 0; i < 4; i++) {
    state_->world_to_view[i * 4 + 0] = world_to_camera.x[i];
    state_->world_to_view[i * 4 + 1] = world_to_camera.y[i];
    state_->world_to_view[i * 4 + 2] = world_to_camera.z[i];
    state_->world_to_view[i * 4 + 3] = (i == 3) ? 1.0f : 0.0f;
  }
}

bool MLDNDenoiser::denoise_create_if_needed(DenoiseContext &context)
{
  if (!state_) {
    return false;
  }

  const int render_width = context.buffer_params.width;
  const int render_height = context.buffer_params.height;
  const int output_width = context.denoised_buffer_params.width;
  const int output_height = context.denoised_buffer_params.height;

  if (state_->context && state_->render_width == render_width &&
      state_->render_height == render_height && state_->output_width == output_width &&
      state_->output_height == output_height &&
      state_->quality == context.denoise_params.quality &&
      state_->normal_detail == context.denoise_params.normal_detail)
  {
    return true;
  }

  HIPDevice *const hip_device = static_cast<HIPDevice *>(denoiser_device_);
  const HIPContextScope scope(hip_device);

  denoiser_queue_->synchronize();
  if (!state_->wait_for_gpu()) {
    set_error("The MLDN denoiser stopped responding");
    return false;
  }
  state_->free_context();

  /* Avoid an error that stops rendering, only disable denoising for very small viewports. */
  if (min(render_width, render_height) < MLDN_MIN_SIZE) {
    return false;
  }

  state_->render_width = render_width;
  state_->render_height = render_height;
  state_->output_width = output_width;
  state_->output_height = output_height;
  state_->quality = context.denoise_params.quality;
  state_->normal_detail = context.denoise_params.normal_detail;

  const string error = state_->create_context();
  if (!error.empty()) {
    state_->free_context();
    set_error(error);
    return false;
  }

  return true;
}

bool MLDNDenoiser::denoise_configure_if_needed(DenoiseContext & /*context*/)
{
  return true;
}

bool MLDNDenoiser::denoise_filter_guiding_preprocess(DenoiseContext & /*context*/)
{
  /* Guiding passes are read from the render buffer when running the denoiser. */
  return true;
}

bool MLDNDenoiser::denoise_run(const DenoiseContext &context, const DenoisePass &pass)
{
  if (pass.type != get_actual_display_pass_type(context.buffer_params)) {
    return true;
  }

  State &state = *state_;
  const MLDNLibrary &library = state.library;
  const BufferParams &render_params = context.buffer_params;
  const BufferParams &output_params = context.denoised_buffer_params;

  const int pass_depth = render_params.get_pass_offset(PASS_DENOISING_DEPTH);
  const int pass_specular_albedo = render_params.get_pass_offset(PASS_DENOISING_SPECULAR_ALBEDO);
  const int pass_roughness = render_params.get_pass_offset(PASS_DENOISING_ROUGHNESS);
  const int pass_motion = render_params.get_pass_offset(PASS_DENOISING_BACKWARD_MOTION);
  const int pass_specular_motion = render_params.get_pass_offset(PASS_DENOISING_SPECULAR_MOTION);
  if (!state.has_camera || context.num_samples < 1 || pass_depth == PASS_UNUSED ||
      context.pass_denoising_albedo == PASS_UNUSED || pass_specular_albedo == PASS_UNUSED ||
      context.pass_denoising_normal == PASS_UNUSED || pass_roughness == PASS_UNUSED ||
      pass_motion == PASS_UNUSED || pass_specular_motion == PASS_UNUSED)
  {
    LOG_ERROR << "MLDN: missing camera or denoising passes";
    return false;
  }

  HIPDevice *const hip_device = static_cast<HIPDevice *>(denoiser_device_);
  const HIPContextScope scope(hip_device);

  /* Parts of the render buffer which are read and written. The output can be larger than the
   * input, and uses its own row stride. */
  const auto first_pixel = [](const BufferParams &params) {
    return params.offset + params.full_x + params.full_y * params.stride;
  };
  const auto byte_size = [&](const BufferParams &params) {
    return (size_t(first_pixel(params)) + size_t(params.height - 1) * params.stride +
            params.width) *
           params.pass_stride * sizeof(float);
  };
  const size_t render_size = byte_size(render_params);
  const size_t output_size = max(render_size, byte_size(output_params));
  device_vector<float> &render_buffer = context.render_buffers->buffer;
  if (output_size > render_buffer.memory_size() || output_size >= (size_t(1) << 32)) {
    set_error("The image is too large for the MLDN denoiser");
    return false;
  }

  const string error = state.ensure_shared_buffer(output_size);
  if (!error.empty()) {
    set_error(error);
    return false;
  }

  /* Shader parameters. */
  float view_to_clip[16] = {};
  float depth_offset = 0.0f;
  float near_depth = state.near_clip;
  if (state.has_projection) {
    state.get_projection(render_params.full_x,
                         render_params.full_y,
                         render_params.width,
                         render_params.height,
                         view_to_clip,
                         depth_offset,
                         near_depth);
  }
  float world_to_view[16];
  memcpy(world_to_view, state.world_to_view, sizeof(world_to_view));
  world_to_view[14] += depth_offset;

  const bool has_jitter = context.pixel_jitter.x != FLT_MAX;
  const float jitter_x = has_jitter ? context.pixel_jitter.x : 0.0f;
  const float jitter_y = has_jitter ? context.pixel_jitter.y : 0.0f;

  MLDNShaderParams params = {};
  params.render_layout[0] = first_pixel(render_params);
  params.render_layout[1] = render_params.stride;
  params.render_layout[2] = render_params.pass_stride;
  params.output_layout[0] = first_pixel(output_params);
  params.output_layout[1] = output_params.stride;
  params.output_layout[2] = output_params.pass_stride;
  params.output_layout[3] = pass.num_components;
  params.size[0] = render_params.width;
  params.size[1] = render_params.height;
  params.size[2] = output_params.width;
  params.size[3] = output_params.height;
  params.passes_a[0] = pass.denoised_offset;
  params.passes_a[1] = pass_depth;
  params.passes_a[2] = context.pass_denoising_albedo;
  params.passes_a[3] = pass_specular_albedo;
  params.passes_b[0] = context.pass_denoising_normal;
  params.passes_b[1] = pass_roughness;
  params.passes_b[2] = pass_motion;
  params.passes_b[3] = pass_specular_motion;
  params.depth_params[0] = near_depth;
  params.depth_params[1] = state.background_depth;
  params.depth_params[2] = depth_offset - state.camera_depth;
  params.misc[0] = jitter_x;
  params.misc[1] = jitter_y;
  params.misc[2] = 1.0f / context.num_samples;
  params.misc[3] = state.resize_output ? 1.0f : 0.0f;
  for (int i = 0; i < 3; i++) {
    params.camera_x[i] = state.camera_to_world.x[i];
    params.camera_y[i] = state.camera_to_world.y[i];
    params.camera_z[i] = state.camera_to_world.z[i];
  }

  /* Record commands. All previous work has finished at this point. */
  if (!state.wait_for_gpu() || FAILED(state.allocator->Reset()) ||
      FAILED(state.list->Reset(state.allocator.Get(), nullptr)))
  {
    set_error("The MLDN denoiser stopped responding");
    return false;
  }

  state.dispatch(state.pipeline_prepare.Get(), params, render_params.width, render_params.height);
  state.transition_inputs(D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                          D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

  MlDnD3D12Resource resources[State::TEX_NUM] = {};
  MlDnFrameInput inputs[State::TEX_NUM] = {};
  for (int i = 0; i < State::TEX_NUM; i++) {
    resources[i].sType = MLDN_STYPE_D3D12_RESOURCE;
    resources[i].size = sizeof(MlDnD3D12Resource);
    resources[i].resource = state.textures[i].Get();
    resources[i].state = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    inputs[i].sType = MLDN_STYPE_FRAME_INPUT;
    inputs[i].size = sizeof(MlDnFrameInput);
    inputs[i].input = State::texture_info(i).input;
    inputs[i].resource = &resources[i];
  }

  MLDN_INIT(MlDnD3D12CommandList, MLDN_STYPE_D3D12_COMMAND_LIST, command_list);
  command_list.commandList = state.list.Get();
  MLDN_INIT(MlDnD3D12Resource, MLDN_STYPE_D3D12_RESOURCE, output);
  output.resource = state.output.Get();
  output.state = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

  const double time = time_dt();

  MLDN_INIT(MlDnFrameDesc, MLDN_STYPE_FRAME_DESC, frame);
  frame.commandList = &command_list;
  frame.renderSize = {uint32_t(render_params.width), uint32_t(render_params.height)};
  frame.displaySize = {uint32_t(output_params.width), uint32_t(output_params.height)};
  if (state.has_projection) {
    frame.flags |= MLDN_FRAME_FLAG_HAS_WORLD_TO_VIEW | MLDN_FRAME_FLAG_HAS_VIEW_TO_CLIP;
  }
  if (state.frame_index == 0) {
    frame.flags |= MLDN_FRAME_FLAG_RESET;
  }
  else {
    frame.frameTimeDeltaMs = clamp(float((time - state.last_frame_time) * 1000.0), 1.0f, 1000.0f);
  }
  frame.frameIndex = state.frame_index;
  frame.jitterX = jitter_x;
  frame.jitterY = -jitter_y;
  frame.motionVectorScaleX = 1.0f;
  frame.motionVectorScaleY = 1.0f;
  frame.preExposure = 1.0f;
  memcpy(frame.worldToView, world_to_view, sizeof(world_to_view));
  memcpy(frame.viewToClip, view_to_clip, sizeof(view_to_clip));
  frame.inputCount = State::TEX_NUM;
  frame.inputs = inputs;
  frame.output = &output;

  MLDN_INIT(MlDnDispatchResult, MLDN_STYPE_DISPATCH_RESULT, result);
  const bool dispatched = library.mldn.Dispatch(state.context, &frame, &result) >= MLDN_SUCCESS;
  if (!dispatched) {
    state.list->Close();
    set_error(string("Failed to run the MLDN denoiser: ") + library.mldn.GetLastError());
    return false;
  }

  /* The denoiser changes the pipeline, root signature and descriptor heaps, so all are set again
   * by the dispatch. */
  D3D12_RESOURCE_BARRIER barrier = {};
  barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  barrier.UAV.pResource = state.shared_buffer.Get();
  state.list->ResourceBarrier(1, &barrier);
  barrier = State::transition(state.output.Get(),
                              D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                              D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  state.list->ResourceBarrier(1, &barrier);
  state.dispatch(state.pipeline_resolve.Get(), params, output_params.width, output_params.height);

  /* Back to the initial states, for the next frame. */
  barrier = State::transition(state.output.Get(),
                              D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                              D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  state.list->ResourceBarrier(1, &barrier);
  state.transition_inputs(D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                          D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

  if (FAILED(state.list->Close())) {
    set_error("Failed to record commands for the MLDN denoiser");
    return false;
  }

  /* Copy to shared memory once rendering on the HIP queue has finished, and have Direct3D wait for
   * that on the GPU. */
  const hipStream_t stream = static_cast<HIPDeviceQueue *>(denoiser_queue_.get())->stream();
  const hipDeviceptr_t render_pointer = static_cast<hipDeviceptr_t>(render_buffer.device_pointer);

  hipError_t hip_result = hipMemcpyDtoDAsync(state.hip_pointer, render_pointer, render_size, stream);
  if (hip_result == hipSuccess) {
    HIPExternalSemaphoreSignalParams signal = {};
    signal.params.fence_value = state.fence_value + 1;
    hip_result = library.hip_signal_semaphores(&state.hip_semaphore, &signal, 1, stream);
  }
  if (hip_result != hipSuccess) {
    set_error(string_printf("Failed to copy to the MLDN denoiser (%s)",
                            hipewErrorString(hip_result)));
    return false;
  }

  ID3D12CommandList *lists[] = {state.list.Get()};
  state.queue->Wait(state.fence.Get(), state.fence_value + 1);
  state.queue->ExecuteCommandLists(1, lists);
  state.fence_value += 2;
  state.queue->Signal(state.fence.Get(), state.fence_value);

  /* Wait on the CPU instead of on the HIP queue, so that an error in the denoiser can not block
   * the HIP queue forever. */
  if (!state.wait_for_gpu()) {
    set_error("The MLDN denoiser stopped responding");
    return false;
  }

  hip_result = hipMemcpyDtoDAsync(render_pointer, state.hip_pointer, output_size, stream);
  if (hip_result != hipSuccess) {
    set_error(string_printf("Failed to copy from the MLDN denoiser (%s)",
                            hipewErrorString(hip_result)));
    return false;
  }

  LOG_DEBUG << "MLDN: frame " << state.frame_index << " denoised in "
            << (time_dt() - time) * 1000.0 << " ms";

  state.frame_index++;
  state.last_frame_time = time;

  return true;
}

CCL_NAMESPACE_END

#endif

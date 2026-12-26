/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#ifdef WITH_MLDN

#  include "integrator/denoiser_gpu.h"

CCL_NAMESPACE_BEGIN

/* Implementation of denoising API which uses MLDN, a machine learning denoiser and upscaler for
 * real-time ray tracing.
 *
 * MLDN runs on Direct3D 12, while rendering happens on HIP. Both run on the same GPU, and frames
 * are exchanged through a buffer and a fence which are shared between the two, without going
 * through system memory. */
class MLDNDenoiser : public DenoiserGPU {
 public:
  MLDNDenoiser(Device *denoiser_device, const DenoiseParams &params);
  ~MLDNDenoiser() override;

  static bool is_device_supported(const DeviceInfo &device);

  void set_camera(const KernelCamera &kernel_camera) override;

 private:
  bool denoise_create_if_needed(DenoiseContext &context) override;

  bool denoise_configure_if_needed(DenoiseContext &context) override;

  bool denoise_filter_guiding_preprocess(DenoiseContext &context) override;

  bool denoise_run(const DenoiseContext &context, const DenoisePass &pass) override;

  /* Direct3D 12 and MLDN objects, kept out of the header to not expose the Windows headers. */
  struct State;
  unique_ptr<State> state_;
};

CCL_NAMESPACE_END

#endif

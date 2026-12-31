/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "device/memory.h"

#include "util/unique_ptr.h"

CCL_NAMESPACE_BEGIN

class BufferParams;
class Device;
class DeviceQueue;
class Film;
class RenderBuffers;

/* Gradually replaces the result of an interactive denoiser with the denoised result of samples
 * which are accumulated for the same view.
 *
 * The accumulated render is noisy at first, but it converges to the correct image, while an
 * interactive denoiser can miss or blur details. For every pixel the two are blended based on
 * whether the error that is removed from the interactive result is bigger than the noise which is
 * added by the accumulated one. */
class RefineBlend {
 public:
  explicit RefineBlend(Device *device);
  ~RefineBlend();

  /* Check whether the device can be used for blending. */
  static bool is_device_supported(const Device *device);

  Device *get_device() const
  {
    return device_;
  }

  /* Start blending from the denoised display pass in the given render buffers.
   * Returns false if blending is not possible. */
  bool begin(const RenderBuffers *render_buffers,
             const BufferParams &buffer_params,
             const Film *film,
             const int num_samples,
             const bool use_sample_count);

  /* Stop blending, and free the memory which is used for it. */
  void end();

  /* Blending did begin, and did not end yet. */
  bool is_active() const
  {
    return num_updates_ != 0;
  }

  /* There is a result to blend to. */
  bool has_result() const
  {
    return num_updates_ > 1;
  }

  /* Update the result to blend to from the denoised display pass in the given render buffers. */
  bool update(const RenderBuffers *render_buffers,
              const BufferParams &buffer_params,
              const Film *film,
              const int num_samples);

  /* Write the blended result to the denoised display pass in the given render buffers.
   *
   * The weight of the accumulated render never goes down. It is not smaller than the given
   * minimum, and is only increased beyond that by the given step. */
  bool apply(RenderBuffers *render_buffers,
             const BufferParams &buffer_params,
             const Film *film,
             const int num_samples,
             const float min_weight,
             const float max_weight_step);

 private:
  struct DisplayPass;
  static bool get_display_pass(const BufferParams &buffer_params,
                               const Film *film,
                               DisplayPass &display_pass);

  bool run_update(const RenderBuffers *render_buffers,
                  const BufferParams &buffer_params,
                  const Film *film,
                  const int num_samples,
                  const bool use_sample_count);

  Device *device_;
  unique_ptr<DeviceQueue> queue_;

  device_only_memory<float> buffer_;

  int width_ = 0;
  int height_ = 0;
  int num_updates_ = 0;
  int prev_num_samples_ = 0;
};

CCL_NAMESPACE_END

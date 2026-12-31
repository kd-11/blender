/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "integrator/refine_blend.h"

#include "device/device.h"
#include "device/queue.h"

#include "kernel/types.h"

#include "scene/film.h"
#include "scene/pass.h"

#include "session/buffers.h"

#include "util/log.h"

CCL_NAMESPACE_BEGIN

/* How much worse noise is than an error of the same size. Noise and the flickering which comes
 * with it are more visible than a loss of detail. */
static constexpr float NOISE_FACTOR = 4.0f;

struct RefineBlend::DisplayPass {
  int denoised_offset = PASS_UNUSED;
  int sample_count_offset = PASS_UNUSED;
  int num_components = 0;
};

RefineBlend::RefineBlend(Device *device)
    : device_(device), queue_(device->gpu_queue_create()), buffer_(device, "refine_blend_buffer")
{
}

RefineBlend::~RefineBlend() = default;

bool RefineBlend::is_device_supported(const Device *device)
{
  return device->info.type != DEVICE_CPU && device->info.type != DEVICE_MULTI;
}

bool RefineBlend::get_display_pass(const BufferParams &buffer_params,
                                   const Film *film,
                                   DisplayPass &display_pass)
{
  const BufferPass *pass = buffer_params.get_actual_display_pass(film->get_display_pass());
  if (pass == nullptr) {
    return false;
  }
  if (pass->type == PASS_SHADOW_CATCHER || pass->type == PASS_SHADOW_CATCHER_MATTE) {
    /* What is displayed is a combination of multiple passes. */
    return false;
  }

  display_pass.denoised_offset = buffer_params.get_pass_offset(pass->type, PassMode::DENOISED);
  display_pass.sample_count_offset = buffer_params.get_pass_offset(PASS_SAMPLE_COUNT);
  display_pass.num_components = pass->get_info().num_components;

  return display_pass.denoised_offset != PASS_UNUSED && display_pass.num_components >= 3;
}

bool RefineBlend::begin(const RenderBuffers *render_buffers,
                        const BufferParams &buffer_params,
                        const Film *film,
                        const int num_samples,
                        const bool use_sample_count)
{
  end();

  width_ = buffer_params.width;
  height_ = buffer_params.height;

  buffer_.alloc_to_device(size_t(width_) * height_ * REFINE_BLEND_STRIDE);
  if (device_->have_error() || !buffer_.device_pointer) {
    return false;
  }

  return run_update(render_buffers, buffer_params, film, num_samples, use_sample_count);
}

void RefineBlend::end()
{
  buffer_.free();
  num_updates_ = 0;
  prev_num_samples_ = 0;
}

bool RefineBlend::update(const RenderBuffers *render_buffers,
                         const BufferParams &buffer_params,
                         const Film *film,
                         const int num_samples)
{
  if (num_samples <= prev_num_samples_) {
    /* No new samples. */
    return true;
  }

  if (!run_update(render_buffers, buffer_params, film, num_samples, true)) {
    return false;
  }

  prev_num_samples_ = num_samples;
  return true;
}

bool RefineBlend::run_update(const RenderBuffers *render_buffers,
                             const BufferParams &buffer_params,
                             const Film *film,
                             const int num_samples,
                             const bool use_sample_count)
{
  DisplayPass display_pass;
  if (buffer_params.width != width_ || buffer_params.height != height_ ||
      !get_display_pass(buffer_params, film, display_pass))
  {
    end();
    return false;
  }
  if (!use_sample_count) {
    display_pass.sample_count_offset = PASS_UNUSED;
  }

  const int work_size = width_ * height_;

  const DeviceKernelArguments args(&render_buffers->buffer.device_pointer,
                                   &buffer_params.full_x,
                                   &buffer_params.full_y,
                                   &buffer_params.width,
                                   &buffer_params.height,
                                   &buffer_params.offset,
                                   &buffer_params.stride,
                                   &buffer_params.pass_stride,
                                   &num_samples,
                                   &display_pass.denoised_offset,
                                   &display_pass.sample_count_offset,
                                   &display_pass.num_components,
                                   &buffer_.device_pointer,
                                   &prev_num_samples_,
                                   &num_updates_);

  if (!queue_->enqueue(DEVICE_KERNEL_FILTER_REFINE_BLEND_UPDATE, work_size, args) ||
      !queue_->synchronize())
  {
    LOG_ERROR << "Error updating the result to refine the view with.";
    end();
    return false;
  }

  num_updates_++;
  return true;
}

bool RefineBlend::apply(RenderBuffers *render_buffers,
                        const BufferParams &buffer_params,
                        const Film *film,
                        const int num_samples,
                        const float min_weight,
                        const float max_weight_step)
{
  DisplayPass display_pass;
  if (buffer_params.width != width_ || buffer_params.height != height_ ||
      !get_display_pass(buffer_params, film, display_pass))
  {
    end();
    return false;
  }

  const int work_size = width_ * height_;

  /* The noise of a single sample is only known once there are multiple results. */
  const float weight_step = (num_updates_ > 3) ? max_weight_step : 0.0f;

  const DeviceKernelArguments args(&render_buffers->buffer.device_pointer,
                                   &buffer_params.full_x,
                                   &buffer_params.full_y,
                                   &buffer_params.width,
                                   &buffer_params.height,
                                   &buffer_params.offset,
                                   &buffer_params.stride,
                                   &buffer_params.pass_stride,
                                   &num_samples,
                                   &display_pass.denoised_offset,
                                   &display_pass.sample_count_offset,
                                   &display_pass.num_components,
                                   &buffer_.device_pointer,
                                   &NOISE_FACTOR,
                                   &min_weight,
                                   &weight_step);

  if (!queue_->enqueue(DEVICE_KERNEL_FILTER_REFINE_BLEND_APPLY, work_size, args) ||
      !queue_->synchronize())
  {
    LOG_ERROR << "Error blending the result to refine the view with.";
    end();
    return false;
  }

  return true;
}

CCL_NAMESPACE_END

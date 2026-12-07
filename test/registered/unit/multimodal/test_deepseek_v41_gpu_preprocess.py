import unittest
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from sglang.srt.multimodal.deepseek_v41_image_processing import (
    materialize_image_gpu,
    prepare_image_gpu,
    select_cpu_patchify,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")

# DeepSeek-V4.1-Flash's vision configuration.
CONFIG = SimpleNamespace(
    vision_patch_size=14,
    vision_downsample_ratio=3,
    vision_max_n_token=1024,
    vision_min_pixels=295936,
    vision_max_wh_ratio=None,
)


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestDeepseekV41GpuPreprocess(CustomTestCase):
    def test_gpu_patches_equal_the_cpu_path(self):
        """GPU preprocessing feeds the ViT the patches the CPU path (Rust, as
        served) feeds it, so colocated serving and EPD agree in either mode:
        downscaled, upscaled, padded wide and tall, and one-pixel images."""
        name, cpu_patchify = select_cpu_patchify("auto")
        self.assertEqual(name, "rust")
        rng = np.random.default_rng(2026)
        for width, height in (
            (1920, 1080),
            (1080, 1920),
            (276, 269),
            (37, 53),
            (4000, 300),
            (1, 3000),
            (3000, 1),
        ):
            with self.subTest(size=(width, height)):
                pixels = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
                image = Image.fromarray(pixels)
                expected, *_ = cpu_patchify(image, CONFIG)
                chw, plan, _, _ = prepare_image_gpu(image, CONFIG)
                patches = materialize_image_gpu(chw.cuda(), plan)
                self.assertTrue(torch.equal(patches.cpu(), expected))


if __name__ == "__main__":
    unittest.main()

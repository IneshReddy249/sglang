"""DeepSeek-V4.1 image placeholders in a tokenized prompt."""

import asyncio
import base64
import io
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from sglang.srt.environ import envs
from sglang.srt.models import deepseek_v4
from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM
from sglang.srt.multimodal import deepseek_v41_image_processing
from sglang.srt.multimodal.deepseek_v41_image_processing import (
    GPU_PLAN_KEY,
    gpu_image_decode_mode,
    gpu_preprocessing_mode,
    image_token_types,
    materialize_image_gpu,
    num_image_tokens,
    patchify_image,
    plan_image_grid,
    prepare_image_gpu,
)
from sglang.srt.multimodal.media_io import ImageData
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.deepseek_v41 import DeepseekV41ImageProcessor
from sglang.srt.parser.deepseek_recipe_renderer import IMAGE_TOKEN, DeepSeekRecipe
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, is_in_ci

register_cpu_ci(est_time=11, suite="base-a-test-cpu")

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
REVISION = "1bae0e1088993b9b82de08f59de5be5a34e42170"
SIZES = {"wide": (640, 320), "tall": (320, 640), "square": (560, 560)}


def _tokenizer_file():
    """The V4.1 tokenizer; only outside CI does an unreachable Hub skip the test."""
    from huggingface_hub import hf_hub_download

    try:
        return hf_hub_download(MODEL, "tokenizer.json", revision=REVISION)
    except Exception as error:  # noqa: BLE001
        if is_in_ci():
            raise
        raise unittest.SkipTest(f"the tokenizer is not available: {error}")


def _png(name):
    buffer = io.BytesIO()
    Image.new("RGB", SIZES[name], (10, 120, 200)).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def _image(name):
    return {"type": "image_url", "image_url": {"url": _png(name)}}


def _text(value):
    return {"type": "text", "text": value}


class TestDeepseekV41ImageResize(CustomTestCase):
    # The public Flash-1017 vision configuration permits these aspect ratios.
    config = SimpleNamespace(
        vision_patch_size=14,
        vision_downsample_ratio=3,
        vision_max_n_token=1024,
        vision_min_pixels=295936,
        vision_max_wh_ratio=None,
    )

    def test_narrow_image_retains_one_pixel_of_content(self):
        for size in ((1, 50_000), (100_000, 1)):
            with self.subTest(size=size):
                image = Image.new("RGB", size, "white")
                pixels, plan, lh, lw = prepare_image_gpu(image, self.config)
                self.assertEqual(
                    min(plan["resize_h"], plan["resize_w"]),
                    1,
                    "The resize would discard the source image",
                )
                pil_patches, _, _, pil_lh, pil_lw = patchify_image(image, self.config)
                self.assertEqual((lh, lw), (pil_lh, pil_lw))
                self.assertEqual(
                    (pil_patches[:, 0] == 1).sum().item(),
                    max(plan["resize_h"], plan["resize_w"]),
                )
                # CPU and CUDA normalization can differ by one BF16 step
                # at the gray padding value.
                torch.testing.assert_close(
                    materialize_image_gpu(pixels, plan),
                    pil_patches,
                    rtol=0,
                    atol=2**-15,
                )

    def test_one_pixel_wide_image_resize_preserves_pixel_values(self):
        """Resize a varying column to detect errors hidden by constant colors."""
        rng = torch.Generator().manual_seed(2026)
        for height in (20_000, 50_000):
            with self.subTest(height=height):
                rgb = torch.randint(
                    256, (height, 1, 3), generator=rng, dtype=torch.uint8
                )
                image = Image.fromarray(rgb.numpy())
                pixels, plan, _, _ = prepare_image_gpu(image, self.config)
                expected, *_ = patchify_image(image, self.config)
                # Allow one uint8 level after interpolation and BF16 rounding.
                torch.testing.assert_close(
                    materialize_image_gpu(pixels, plan), expected, rtol=0, atol=3 / 256
                )


class TestDeepseekV41ImageProcessor(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from transformers import PreTrainedTokenizerFast

        cls.tokenizer = PreTrainedTokenizerFast(tokenizer_file=_tokenizer_file())
        cls.image_token_id = cls.tokenizer.convert_tokens_to_ids(IMAGE_TOKEN)
        cls.recipe = DeepSeekRecipe.from_hf_tokenizer("dsv41", cls.tokenizer)

    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        args = ServerArgs(
            model_path="dummy", image_processor_backend="pil", mm_process_config={}
        )
        publish(args, role="tokenizer")
        # Vision values from the V4.1 checkpoint config.
        self.config = SimpleNamespace(
            image_token_id=self.image_token_id,
            vision_patch_size=14,
            vision_downsample_ratio=3,
            vision_max_n_token=1024,
            vision_min_pixels=295936,
            vision_max_wh_ratio=None,
        )
        self.processor = DeepseekV41ImageProcessor(
            self.config, args, self.tokenizer, "default"
        )

    def _prompt(self, content, tools=None):
        message = {"role": "system", "content": content}
        if tools:
            message["tools"] = tools
        urls = []
        ids = self.recipe.encode(
            {
                "messages": [message, {"role": "user", "content": "hi"}],
                "thinking": False,
                "tool_choice": "auto",
            },
            image_urls=urls,
        )
        return ids, [ImageData(url=url) for url in urls]

    def _process(self, prompt, images):
        return asyncio.run(
            self.processor.process_mm_data_async(images, prompt, request_obj=None)
        )

    def _expanded(self, name):
        width, height = SIZES[name]
        llm_h, llm_w, best_height, best_width = plan_image_grid(
            width, height, self.config
        )
        return len(image_token_types(llm_h, llm_w)), best_height // 14, best_width // 14

    def test_tokenized_prompt_counts_placeholders_by_id(self):
        """Text that spells the image token is not an image placeholder: the prompt
        keeps it, and each image expands at its own placeholder in order."""
        literal = f"literal {IMAGE_TOKEN}"
        tool = {"function": {"name": "create_ticket", "parameters": {"type": "object"}}}
        for names, content, tools in (
            (["wide"], [_text("see"), _image("wide"), _text(literal)], [tool]),
            (["wide"], [_text("see"), _image("wide"), _text(literal)], None),
            (
                ["tall", "wide", "square"],
                [
                    _image("tall"),
                    _text("one"),
                    _image("wide"),
                    _text("two"),
                    _image("square"),
                    _text(f"{literal} {literal}"),
                ],
                [tool],
            ),
        ):
            with self.subTest(names=names, tools=bool(tools)):
                ids, images = self._prompt(content, tools)
                self.assertEqual(ids.count(self.image_token_id), len(names))
                output = self._process(ids, images)
                expected_ids, expected_offsets, expected_grids = [], [], []
                expanded = iter(self._expanded(name) for name in names)
                for token_id in ids:
                    if token_id != self.image_token_id:
                        expected_ids.append(token_id)
                        continue
                    count, vit_h, vit_w = next(expanded)
                    start = len(expected_ids)
                    expected_ids += [self.image_token_id] * count
                    expected_offsets.append([(start, start + count - 1)])
                    expected_grids.append({"n_vit_h": vit_h, "n_vit_w": vit_w})
                self.assertEqual(output.input_ids, expected_ids)
                self.assertEqual(
                    [item.offsets for item in output.mm_items], expected_offsets
                )
                self.assertEqual(
                    [item.model_specific_data for item in output.mm_items],
                    expected_grids,
                )
        ids, images = self._prompt([_image("wide"), _text(literal)])
        with self.assertRaisesRegex(
            ValueError, "1 image placeholders but 2 image inputs"
        ):
            self._process(ids, images * 2)

    def test_text_prompt_counts_placeholders_by_spelling(self):
        """A text prompt has only spellings, so each one needs an image."""
        output = self._process(f"see {IMAGE_TOKEN}", [ImageData(url=_png("wide"))])
        self.assertEqual(len(output.mm_items), 1)
        with self.assertRaisesRegex(ValueError, "2 image placeholders but 1 image"):
            self._process(
                f"see {IMAGE_TOKEN} literal {IMAGE_TOKEN}",
                [ImageData(url=_png("wide"))],
            )

    def test_text_prompt_rejects_images_without_placeholders(self):
        for placeholders in (0, 1):
            with self.subTest(placeholders=placeholders):
                prompt = "see " + IMAGE_TOKEN * placeholders
                images = [ImageData(url=_png(name)) for name in ("wide", "tall")]
                with self.assertRaisesRegex(
                    ValueError, f"{placeholders} image placeholders but 2 image inputs"
                ):
                    self._process(prompt, images)

    def test_empty_tokenized_prompt_rejects_images_before_loading(self):
        images = [ImageData(url=_png("wide"))]
        with self.assertRaisesRegex(
            ValueError, "0 image placeholders but 1 image input"
        ):
            self._process([], images)

    def test_epd_prefill_rebuilds_the_colocated_layout(self):
        """From the encoder's grids, an EPD prefill builds the prompt and image
        offsets the colocated processor builds, and takes the encoder rows in
        image order."""
        names = ["tall", "wide", "square"]
        ids, images = self._prompt(
            [_image("tall"), _text("one"), _image("wide"), _image("square")]
        )
        local = self._process(ids, images)
        grids = [[1, *plan_image_grid(*SIZES[name], self.config)[:2]] for name in names]
        rows = sum(num_image_tokens(lh, lw) for _, lh, lw in grids)
        remote = self.processor.get_validated_mm_data(
            ids,
            {Modality.IMAGE: torch.arange(rows).unsqueeze(1)},
            img_grid_thw=torch.tensor(grids),
        )
        self.assertEqual(remote.input_ids, local.input_ids)
        self.assertEqual(
            [item.offsets for item in remote.mm_items],
            [item.offsets for item in local.mm_items],
        )
        embedded = torch.cat([item.precomputed_embeddings for item in remote.mm_items])
        self.assertEqual(embedded.flatten().tolist(), list(range(rows)))

    def test_encoder_patchifies_like_the_colocated_processor(self):
        """An EPD encoder feeds the ViT the patches and patch grids colocated
        serving feeds it, so both produce the same embeddings."""
        names = ["tall", "wide"]
        ids, images = self._prompt([_image(name) for name in names])
        local = self._process(ids, images)
        model = SimpleNamespace(
            config=self.config, _encoder_patchify=self.processor.cpu_patchify
        )
        encoded = DeepseekV4ForCausalLM.preprocess_mm_for_encoder(
            model,
            [Image.new("RGB", SIZES[name], (10, 120, 200)) for name in names],
            Modality.IMAGE,
            None,
        )
        # The encoder server reads the aggregate feature before the items.
        self.assertEqual(len(encoded["pixel_values"]), len(names))
        for remote, colocated in zip(encoded.mm_items, local.mm_items):
            self.assertTrue(torch.equal(remote.feature, colocated.feature))
            self.assertEqual(remote.model_specific_data, colocated.model_specific_data)
        for (_, lh, lw), colocated in zip(
            encoded["image_grid_thw"].tolist(), local.mm_items
        ):
            start, end = colocated.offsets[0]
            self.assertEqual(num_image_tokens(lh, lw), end - start + 1)

    def test_a_gpu_decoded_image_plans_like_its_pil_image(self):
        """A JPEG decoded on the GPU arrives as a CHW tensor; it gets the pixels
        and resize plan its PIL decode would get."""
        for width, height in SIZES.values():
            pixels = np.random.default_rng(0).integers(
                0, 256, (height, width, 3), dtype=np.uint8
            )
            from_pil = prepare_image_gpu(Image.fromarray(pixels), self.config)
            tensor = torch.from_numpy(pixels).permute(2, 0, 1)
            from_tensor = prepare_image_gpu(tensor, self.config)
            self.assertIs(from_tensor[0], tensor)
            self.assertTrue(torch.equal(from_pil[0], from_tensor[0]))
            self.assertEqual(from_pil[1:], from_tensor[1:])

    def test_encoder_preprocesses_every_image_on_the_gpu_in_gpu_mode(self):
        """In ``gpu`` mode a PIL image and a GPU-decoded JPEG (a CHW tensor) both
        keep their pixels and a resize plan, and turn into the patches the
        colocated CPU path makes."""
        size = SIZES["wide"]
        pil = Image.new("RGB", size, (10, 120, 200))
        decoded = torch.from_numpy(np.array(pil)).permute(2, 0, 1)
        model = SimpleNamespace(
            config=self.config, _encoder_patchify=self.processor.cpu_patchify
        )
        with patch.object(deepseek_v4, "gpu_preprocessing_mode", return_value="gpu"):
            encoded = DeepseekV4ForCausalLM.preprocess_mm_for_encoder(
                model, [pil, decoded], Modality.IMAGE, None, use_gpu_preprocessing=True
            )
        from_pil, from_decoder = encoded.mm_items
        self.assertIs(from_decoder.feature, decoded)
        _, plan, _, _ = prepare_image_gpu(pil, self.config)
        patches, *_ = self.processor.cpu_patchify(pil, self.config)
        for item in (from_pil, from_decoder):
            self.assertEqual(item.model_specific_data[GPU_PLAN_KEY], plan)
            materialized = materialize_image_gpu(item.feature, plan)
            self.assertTrue(torch.equal(materialized, patches))
        self.assertEqual(
            encoded["image_grid_thw"][0].tolist(), encoded["image_grid_thw"][1].tolist()
        )


class TestDeepseekV41PreprocessingDevice(CustomTestCase):
    """Colocated serving and an EPD encoder ask the same question, so both make
    the same embeddings."""

    def _mode(self, cuda=True, decoder=True, **server_args):
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy", **server_args), role="tokenizer")
        with (
            patch.object(deepseek_v41_image_processing, "is_cuda", return_value=cuda),
            patch.object(
                deepseek_v41_image_processing,
                "_gpu_jpeg_decoder_available",
                return_value=decoder,
            ),
        ):
            return gpu_preprocessing_mode()

    def test_cuda_preprocesses_every_image_on_the_gpu(self):
        self.assertEqual(self._mode(), "gpu")
        self.assertEqual(self._mode(decoder=False), "gpu")
        self.assertEqual(self._mode(cuda=False), "cpu")

    def test_jpegs_decode_with_nvjpeg_only_when_nvimagecodec_is_installed(self):
        for available, decode in ((True, "nvjpeg_fancy"), (False, False)):
            with patch.object(
                deepseek_v41_image_processing,
                "_gpu_jpeg_decoder_available",
                return_value=available,
            ):
                self.assertEqual(gpu_image_decode_mode("gpu"), decode)
                self.assertFalse(gpu_image_decode_mode("cpu"))

    def test_pil_backend_and_deterministic_inference_keep_the_cpu(self):
        self.assertEqual(self._mode(image_processor_backend="pil"), "cpu")
        self.assertEqual(self._mode(enable_deterministic_inference=True), "cpu")

    def test_the_environment_variable_overrides(self):
        with envs.SGLANG_ENCODER_IMAGE_PROCESSOR_USE_GPU.override(False):
            self.assertEqual(self._mode(), "cpu")
        with envs.SGLANG_ENCODER_IMAGE_PROCESSOR_USE_GPU.override(True):
            self.assertEqual(self._mode(enable_deterministic_inference=True), "gpu")
            self.assertEqual(self._mode(image_processor_backend="pil"), "cpu")


if __name__ == "__main__":
    unittest.main()

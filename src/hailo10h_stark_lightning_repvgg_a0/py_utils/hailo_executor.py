import threading

import numpy as np

from hailo_platform import HEF, VDevice, FormatType


INFERENCE_TIMEOUT_MS = 10_000


class HailoInfer:
    """HailoRT 5.1.1 session for STARK-Lightning on Hailo-10H.

    The HEF has two image inputs:
      * input_layer1: 128x128x3 template (exemplar) crop
      * input_layer2: 320x320x3 search crop

    Both are fed as float32 RGB in 0-255. HailoRT applies the vstream
    quantization and the HEF's in-net normalization (mean [123.675, 116.28,
    103.53], std [58.395, 57.12, 57.375]).
    """

    def __init__(self, hef_path, shared_device=None):
        self.target = shared_device if shared_device is not None else VDevice()
        self._owns_device = shared_device is None
        self._run_lock = threading.Lock()
        self._released = False

        self.hef = HEF(hef_path)
        self.model = self.target.create_infer_model(hef_path)

        # Request float32 host buffers for both inputs and the output. The
        # HEF owns quantization and the in-net normalization.
        self.input_infos = list(self.model.inputs())
        for info in self.input_infos:
            info.set_format_type(FormatType.FLOAT32)

        self.template_input = None
        self.search_input = None
        for info in self.input_infos:
            name = info.name.lower()
            if "input_layer1" in name:
                self.template_input = info
            elif "input_layer2" in name:
                self.search_input = info

        # Fallback for renamed streams: input_layer1 is the 128 template,
        # input_layer2 is the 320 search.
        if self.template_input is None or self.search_input is None:
            for info in self.input_infos:
                shape = tuple(int(v) for v in info.shape)
                if 320 in shape and self.search_input is None:
                    self.search_input = info
                elif 128 in shape and self.template_input is None:
                    self.template_input = info

        if self.template_input is None or self.search_input is None:
            raise ValueError(
                "STARK HEF must expose a 128x128 template input and a 320x320 "
                "search input: "
                + ", ".join(f"{i.name}{tuple(i.shape)}" for i in self.input_infos)
            )

        self._template_shape = tuple(int(v) for v in self.template_input.shape)
        self._search_shape = tuple(int(v) for v in self.search_input.shape)

        self.output_infos = list(self.model.outputs())
        self.output_names = []
        for info in self.output_infos:
            info.set_format_type(FormatType.FLOAT32)
            self.output_names.append(info.name)

        print(f"STARK model loaded: {hef_path}")
        for info in self.input_infos:
            print(f"  Input:  {info.name} shape={tuple(info.shape)}")
        for info in self.output_infos:
            print(f"  Output: {info.name} shape={tuple(info.shape)}")

        self._configured_context = self.model.configure()
        self._configured_model = self._configured_context.__enter__()
        self._output_buffers = {
            name: np.empty(
                tuple(int(v) for v in self.model.output(name).shape),
                dtype=np.float32,
            )
            for name in self.output_names
        }
        self._bindings = self._configured_model.create_bindings(
            output_buffers=self._output_buffers
        )

    @staticmethod
    def _frame_shape(expected_shape):
        expected = tuple(int(v) for v in expected_shape)
        if len(expected) > 1 and expected[0] == 1:
            return expected[1:]
        return expected

    @classmethod
    def _as_single_frame(cls, array, expected_shape):
        """Return a contiguous (1, ...) buffer for one image."""
        frame_shape = cls._frame_shape(expected_shape)
        expected_items = int(np.prod(frame_shape))
        if array.size != expected_items:
            raise ValueError(
                f"Buffer size {array.size} != HEF frame size {expected_items} "
                f"(shape {frame_shape})"
            )
        return np.ascontiguousarray(array.reshape((1,) + frame_shape))

    def run(self, template, search):
        """Run one tracking step. Both arrays are RGB 0-255."""
        template = self._as_single_frame(
            np.asarray(template, dtype=np.float32), self._template_shape
        )
        search = self._as_single_frame(
            np.asarray(search, dtype=np.float32), self._search_shape
        )
        try:
            with self._run_lock:
                if self._released:
                    raise RuntimeError("HailoInfer has already been released")
                self._bindings.input(self.template_input.name).set_buffer(template)
                self._bindings.input(self.search_input.name).set_buffer(search)
                self._configured_model.run(
                    [self._bindings], timeout=INFERENCE_TIMEOUT_MS
                )
                return {
                    name: self._bindings.output(name).get_buffer().copy()
                    for name in self.output_names
                }
        except Exception as e:
            print(f"Hailo inference error: {e}")
            return None

    def release(self):
        with self._run_lock:
            if self._released:
                return
            try:
                self._configured_context.__exit__(None, None, None)
            finally:
                if self._owns_device:
                    self.target.release()
                self._released = True
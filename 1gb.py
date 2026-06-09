import argparse
import os
import sys

import numpy as np
import rasterio
from rasterio.windows import Window

try:
    from tkinter import Tk, filedialog
except Exception:
    Tk = None
    filedialog = None


DEFAULT_NODATA = -9999.0
PSEUDOCOLOR_RED = np.array((215, 48, 39), dtype="float32")
PSEUDOCOLOR_YELLOW = np.array((255, 255, 0), dtype="float32")
PSEUDOCOLOR_GREEN = np.array((26, 152, 80), dtype="float32")

CLASS_DEFS = [
    {
        "name": "ready_harvest",
        "label": "Ready to harvest (16+ weeks)",
        "min": 0.0,
        "max": 0.1,
        "color": (215, 48, 39),
    },
    {
        "name": "grain_filling",
        "label": "Grain filling (13-15 weeks)",
        "min": 0.1,
        "max": 0.3,
        "color": (253, 174, 97),
    },
    {
        "name": "flowering",
        "label": "Flowering (10-12 weeks)",
        "min": 0.3,
        "max": 0.5,
        "color": (254, 224, 139),
    },
    {
        "name": "panicle_initiation",
        "label": "Panicle initiation (7-9 weeks)",
        "min": 0.5,
        "max": 0.7,
        "color": (166, 217, 106),
    },
    {
        "name": "tillering",
        "label": "Tillering (3-6 weeks)",
        "min": 0.7,
        "max": 0.9,
        "color": (102, 189, 99),
    },
    {
        "name": "early_rice",
        "label": "Early rice (0-3 weeks)",
        "min": 0.9,
        "max": 1.0,
        "color": (26, 152, 80),
    },
]


def compute_vndvi(red, green):
    red = red.astype("float32")
    green = green.astype("float32")
    numerator = green - red
    denominator = green + red
    with np.errstate(divide="ignore", invalid="ignore"):
        vndvi = np.divide(numerator, denominator)
        vndvi[denominator == 0] = np.nan
    return vndvi


class VndviHistogram:
    def __init__(self, bins=2048, vmin=-1.0, vmax=1.0):
        self.bins = bins
        self.vmin = vmin
        self.vmax = vmax
        self.counts = np.zeros(bins, dtype=np.int64)
        self.total = 0

    def update(self, arr):
        valid = arr[np.isfinite(arr)]
        if valid.size == 0:
            return
        clipped = np.clip(valid, self.vmin, self.vmax)
        hist, _ = np.histogram(clipped, bins=self.bins, range=(self.vmin, self.vmax))
        self.counts += hist
        self.total += valid.size

    def percentile(self, pct):
        if self.total == 0:
            return 0.0
        target = (pct / 100.0) * self.total
        cumulative = np.cumsum(self.counts)
        idx = int(np.searchsorted(cumulative, target, side="left"))
        idx = max(0, min(idx, self.bins - 1))
        return self.vmin + (self.vmax - self.vmin) * (idx / (self.bins - 1))


def colorize_vndvi(norm):
    h, w = norm.shape
    rgb = np.zeros((h, w, 3), dtype="uint8")
    valid = np.isfinite(norm)
    display = np.clip(norm, 0.0, 1.0)

    lower = valid & (display <= 0.5)
    if np.any(lower):
        t = (display[lower] / 0.5)[:, None]
        rgb[lower] = (PSEUDOCOLOR_RED * (1 - t) + PSEUDOCOLOR_YELLOW * t).astype("uint8")

    upper = valid & (display > 0.5)
    if np.any(upper):
        t = ((display[upper] - 0.5) / 0.5)[:, None]
        rgb[upper] = (PSEUDOCOLOR_YELLOW * (1 - t) + PSEUDOCOLOR_GREEN * t).astype("uint8")

    return rgb




def choose_input_file():
    if Tk is None or filedialog is None:
        return ""
    root = Tk()
    root.withdraw()
    path = filedialog.askopenfilename(
        title="Select GeoTIFF file",
        filetypes=[("GeoTIFF files", "*.tif *.tiff")],
    )
    root.destroy()
    return path or ""


def choose_output_file(default_dir, default_name):
    if Tk is None or filedialog is None:
        return ""
    root = Tk()
    root.withdraw()
    path = filedialog.asksaveasfilename(
        title="Save output GeoTIFF",
        defaultextension=".tif",
        initialdir=default_dir,
        initialfile=default_name,
        filetypes=[("GeoTIFF files", "*.tif *.tiff")],
    )
    root.destroy()
    return path or ""


def iter_windows(width, height, block_w, block_h):
    for y in range(0, height, block_h):
        for x in range(0, width, block_w):
            yield Window(
                x, y, min(block_w, width - x), min(block_h, height - y)
            )


def select_block_size(src, user_block_size):
    if src.is_tiled and src.block_shapes:
        block_w, block_h = src.block_shapes[0]
        block_w = max(block_w, user_block_size)
        block_h = max(block_h, user_block_size)
        block_w, block_h = min(block_w, 2048), min(block_h, 2048)
    else:
        block_w, block_h = user_block_size, user_block_size

    block_w = min(block_w, src.width)
    block_h = min(block_h, src.height)
    return block_w, block_h


def process_vndvi(
    input_path,
    output_path,
    red_band,
    green_band,
    block_size,
    nodata_value,
    input_is_vndvi,
):
    with rasterio.open(input_path) as src:
        use_existing_vndvi = input_is_vndvi or src.count == 1
        if not use_existing_vndvi and src.count < max(red_band, green_band):
            raise ValueError(
                "Input does not contain the requested band indices. "
                "Check --red-band/--green-band or use --input-is-vndvi."
            )

        block_w, block_h = select_block_size(src, block_size)
        profile = src.profile.copy()

        vndvi_profile = profile.copy()
        vndvi_profile.update(
            dtype="float32",
            count=1,
            compress="lzw",
            tiled=True,
            blockxsize=block_w,
            blockysize=block_h,
            nodata=nodata_value,
            transform=src.transform,
            crs=src.crs,
        )

        histogram = VndviHistogram()
        vndvi_min = np.inf
        vndvi_max = -np.inf

        with rasterio.open(output_path, "w", **vndvi_profile) as dst:
            for window in iter_windows(src.width, src.height, block_w, block_h):
                if use_existing_vndvi:
                    vndvi = src.read(1, window=window, out_dtype="float32")
                    if src.nodata is not None:
                        vndvi[vndvi == src.nodata] = np.nan
                else:
                    red = src.read(red_band, window=window, out_dtype="float32")
                    green = src.read(green_band, window=window, out_dtype="float32")
                    vndvi = compute_vndvi(red, green)

                    if src.nodata is not None:
                        nodata_mask = (red == src.nodata) | (green == src.nodata)
                        vndvi[nodata_mask] = np.nan

                valid = vndvi[np.isfinite(vndvi)]
                if valid.size:
                    vndvi_min = min(vndvi_min, float(np.min(valid)))
                    vndvi_max = max(vndvi_max, float(np.max(valid)))
                    histogram.update(valid)

                vndvi_out = np.where(np.isfinite(vndvi), vndvi, nodata_value).astype("float32")
                dst.write(vndvi_out, 1, window=window)

        if vndvi_min == np.inf:
            vndvi_min, vndvi_max = -1.0, 1.0

        return histogram, vndvi_min, vndvi_max, block_w, block_h


def build_class_output_paths(base_path):
    base, ext = os.path.splitext(base_path)
    return {cls_def["name"]: f"{base}_{cls_def['name']}{ext}" for cls_def in CLASS_DEFS}


def render_vndvi_outputs(
    vndvi_path,
    rgb_path,
    histogram,
    block_w,
    block_h,
    low_pct,
    high_pct,
    render_classes,
    class_base_path,
):
    with rasterio.open(vndvi_path) as src:
        profile = src.profile.copy()
        profile.update(
            dtype="uint8",
            count=3,
            compress="lzw",
            tiled=True,
            blockxsize=block_w,
            blockysize=block_h,
            nodata=0,
            photometric="RGB",
            transform=src.transform,
            crs=src.crs,
        )

        class_paths = {}
        class_datasets = {}
        if render_classes:
            class_paths = build_class_output_paths(class_base_path)
            for cls_def in CLASS_DEFS:
                class_datasets[cls_def["name"]] = rasterio.open(
                    class_paths[cls_def["name"]], "w", **profile
                )

        rgb_dataset = None
        if rgb_path:
            rgb_dataset = rasterio.open(rgb_path, "w", **profile)

        try:
            for window in iter_windows(src.width, src.height, block_w, block_h):
                vndvi = src.read(1, window=window).astype("float32")
                vndvi[vndvi == src.nodata] = np.nan
                norm = np.clip(vndvi, 0.0, 1.0)

                if rgb_dataset:
                    rgb = colorize_vndvi(norm)
                    rgb_dataset.write(rgb[:, :, 0], 1, window=window)
                    rgb_dataset.write(rgb[:, :, 1], 2, window=window)
                    rgb_dataset.write(rgb[:, :, 2], 3, window=window)

                if class_datasets:
                    valid = np.isfinite(norm)
                    for cls_def in CLASS_DEFS:
                        cls_name = cls_def["name"]
                        start = cls_def["min"]
                        end = cls_def["max"]
                        if cls_def is CLASS_DEFS[-1]:
                            mask = valid & (norm >= start) & (norm <= end)
                        else:
                            mask = valid & (norm >= start) & (norm < end)

                        h, w = norm.shape
                        class_rgb = np.zeros((h, w, 3), dtype="uint8")
                        if np.any(mask):
                            class_rgb[mask] = cls_def["color"]

                        class_datasets[cls_name].write(class_rgb[:, :, 0], 1, window=window)
                        class_datasets[cls_name].write(class_rgb[:, :, 1], 2, window=window)
                        class_datasets[cls_name].write(class_rgb[:, :, 2], 3, window=window)
        finally:
            if rgb_dataset:
                rgb_dataset.close()
            for dataset in class_datasets.values():
                dataset.close()


def build_default_paths(input_path):
    base = os.path.splitext(os.path.basename(input_path))[0]
    return f"{base}_vndvi.tif", f"{base}_vndvi_rgb.tif"


def print_dataset_info(label, path):
    try:
        with rasterio.open(path) as src:
            crs_text = str(src.crs) if src.crs else "None"
            print(f"{label} CRS: {crs_text}")
            print(
                f"{label} Size: {src.width} x {src.height} | Bounds: {src.bounds}"
            )
    except Exception as exc:
        print(f"{label} info unavailable: {exc}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Process large GeoTIFF files to vNDVI and optional RGB render."
    )
    parser.add_argument("-i", "--input", help="Input GeoTIFF path")
    parser.add_argument("-o", "--output", help="Output vNDVI GeoTIFF path")
    parser.add_argument(
        "-r",
        "--render",
        nargs="?",
        const="auto",
        help="Optional output RGB GeoTIFF path (colorized)",
    )
    parser.add_argument("--red-band", type=int, default=1, help="Red band index")
    parser.add_argument("--green-band", type=int, default=2, help="Green band index")
    parser.add_argument(
        "--block-size",
        type=int,
        default=1024,
        help="Block size for streaming (pixels)",
    )
    parser.add_argument(
        "--stretch-low",
        type=float,
        default=2.0,
        help="Low percentile for render stretch",
    )
    parser.add_argument(
        "--stretch-high",
        type=float,
        default=98.0,
        help="High percentile for render stretch",
    )
    parser.add_argument(
        "--nodata",
        type=float,
        default=DEFAULT_NODATA,
        help="NoData value for vNDVI output",
    )
    parser.add_argument(
        "--input-is-vndvi",
        action="store_true",
        help="Treat input as a single-band vNDVI GeoTIFF",
    )
    parser.add_argument(
        "--render-classes",
        action="store_true",
        help="Write per-stage RGB GeoTIFFs based on the life-cycle legend",
    )
    parser.add_argument(
        "--dialog",
        action="store_true",
        help="Always use file dialogs for input/output selection",
    )
    parser.add_argument(
        "--no-dialog",
        action="store_true",
        help="Do not open file dialogs when input/output are missing",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    dialog_enabled = not args.no_dialog

    input_path = args.input
    if dialog_enabled and (args.dialog or not input_path):
        input_path = choose_input_file()
    if not input_path:
        print("No input file selected.", file=sys.stderr)
        sys.exit(1)

    default_vndvi, default_rgb = build_default_paths(input_path)

    output_path = args.output
    if dialog_enabled and (args.dialog or not output_path):
        output_path = choose_output_file(os.path.dirname(input_path), default_vndvi)
    if not output_path:
        output_path = os.path.join(os.path.dirname(input_path), default_vndvi)

    rgb_path = None
    if args.render:
        if args.render == "auto":
            rgb_path = os.path.join(os.path.dirname(output_path), default_rgb)
        else:
            rgb_path = args.render

    print(f"Input:  {input_path}")
    print(f"Output: {output_path}")
    if rgb_path:
        print(f"Render: {rgb_path}")

    print_dataset_info("Input", input_path)

    histogram, vmin, vmax, block_w, block_h = process_vndvi(
        input_path,
        output_path,
        red_band=args.red_band,
        green_band=args.green_band,
        block_size=args.block_size,
        nodata_value=args.nodata,
        input_is_vndvi=args.input_is_vndvi,
    )

    print(f"vNDVI range: {vmin:.3f} to {vmax:.3f}")
    print_dataset_info("vNDVI output", output_path)

    if rgb_path or args.render_classes:
        class_base_path = rgb_path if rgb_path else output_path
        render_vndvi_outputs(
            output_path,
            rgb_path,
            histogram,
            block_w,
            block_h,
            low_pct=args.stretch_low,
            high_pct=args.stretch_high,
            render_classes=args.render_classes,
            class_base_path=class_base_path,
        )
        if rgb_path:
            print("RGB render complete.")
            print_dataset_info("RGB output", rgb_path)
        if args.render_classes:
            print("Per-class renders complete.")

    print("Done.")


if __name__ == "__main__":
    main()

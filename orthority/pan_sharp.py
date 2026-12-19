# Copyright The Orthority Contributors.
#
# This file is part of Orthority.
#
# Orthority is free software: you can redistribute it and/or modify it under the terms of the GNU
# Affero General Public License as published by the Free Software Foundation, either version 3 of
# the License, or (at your option) any later version.
#
# Orthority is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without
# even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
# Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License along with Orthority.
# If not, see <https://www.gnu.org/licenses/>.
"""Pan-sharpening."""

from __future__ import annotations

import logging
import os
import warnings
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from os import PathLike
from threading import Lock
from typing import Any, ClassVar

import numpy as np
import rasterio as rio
from fsspec.core import OpenFile
from rasterio.enums import ColorInterp, Resampling
from rasterio.io import DatasetReader, DatasetWriter
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window, intersect
from rasterio.windows import transform as window_transform
from tqdm.auto import tqdm

from orthority import common
from orthority.enums import Compress, Driver, Interp
from orthority.errors import OrthorityError, OrthorityWarning

logger = logging.getLogger(__name__)


class PanSharpen:
    """
    Pan-sharpener.

    Increases the resolution of a multispectral image to that of a panchromatic image, using a
    Gram-Schmidt approach.

    Gram-Schmidt coefficients are derived from the covariance of the downsampled pan, and
    multispectral bands.  Gram-Schmidt transformed multispectral bands are then upsampled to the pan
    resolution, the full resolution pan inserted, and the transform reversed to produce the
    pan-sharpened multispectral bands.

    Pan and multispectral image bounds should overlap if they are georeferenced. If one or both of
    the images are not georeferenced, they are assumed to having matching bounds.

    :param pan_file:
        Panchromatic image. Can be a path or URI string, an :class:`~fsspec.core.OpenFile` object in
        binary mode (``'rb'``), or a dataset reader.
    :param ms_file:
        Multispectral image. Can be a path or URI string, an :class:`~fsspec.core.OpenFile` object
        in binary mode (``'rb'``), or a dataset reader.
    """

    # dtype & nodata for warping and transformations
    _working_dtype = 'float64'
    _working_nodata = common._nodata_vals[_working_dtype]

    # default algorithm configuration values for process()
    _default_alg_config: ClassVar[dict[str, Any]] = dict(
        ms_indexes=None, pan_index=1, weights=None, interp=Interp.cubic
    )

    # block shapes for the _get_stats() and process() thread pools
    _stats_block_shape = (512, 1024)
    _process_block_shape = (512, 1024)

    def __init__(
        self,
        pan_file: str | PathLike | OpenFile | DatasetReader,
        ms_file: str | PathLike | OpenFile | DatasetReader,
    ):
        self._pan_file = pan_file
        self._ms_file = ms_file
        self._profiles = self._get_vrt_profiles(pan_file, ms_file)
        self._pan_lock = Lock()
        self._ms_lock = Lock()
        self._out_lock = Lock()

    @staticmethod
    def _get_vrt_profiles(pan_file, ms_file) -> dict[str, dict]:
        """Return a dictionary of WarpedVRT profiles for warping pan/MS to pan and MS grids.  The
        pan and MS grids are cropped versions of the source grids that define shared bounds.
        """
        with ExitStack() as exit_stack:
            exit_stack.enter_context(common.suppress_no_georef())

            # open files
            pan_ds = exit_stack.enter_context(common.OpenRaster(pan_file))
            ms_ds = exit_stack.enter_context(common.OpenRaster(ms_file))
            # initialise default source transforms (un-georeferenced images get custom transforms)
            pan_src_transform = pan_ds.transform
            ms_src_transform = ms_ds.transform

            # find shared pan & MS bounds as pan & MS windows in their own grids
            if ms_ds.crs is None:
                # MS is not georeferenced and pan may or may not be georeferenced. Assume pan &
                # MS bounds match.
                warnings.warn(
                    'Multispectral image is not georeferenced with a CRS - assuming its CRS and '
                    'bounds match the pan image.',
                    category=OrthorityWarning,
                    stacklevel=2,
                )
                # create a custom MS transform that matches MS to pan bounds
                ms_scale = np.array(pan_ds.shape[::-1]) / ms_ds.shape[::-1]
                ms_src_transform = pan_ds.transform * rio.Affine.scale(*ms_scale)
                # full / matching pan & MS windows
                pan_win = Window(0, 0, pan_ds.width, pan_ds.height)
                ms_win = Window(0, 0, ms_ds.width, ms_ds.height)

            elif pan_ds.crs is None:
                # Pan is not georeferenced and MS is georeferenced. Assume pan & MS bounds match.
                warnings.warn(
                    'Pan image is not georeferenced with a CRS - assuming its CRS and bounds match '
                    'the multispectral image.',
                    category=OrthorityWarning,
                    stacklevel=2,
                )
                # create a custom pan transform that matches pan to MS bounds
                pan_scale = np.array(ms_ds.shape[::-1]) / pan_ds.shape[::-1]
                pan_src_transform = ms_ds.transform * rio.Affine.scale(*pan_scale)
                # full / matching pan & MS windows
                pan_win = Window(0, 0, pan_ds.width, pan_ds.height)
                ms_win = Window(0, 0, ms_ds.width, ms_ds.height)

            elif pan_ds.crs == ms_ds.crs:
                # pan and MS are georeferenced with the same CRS
                # find shared bounds pan window
                pan_win = pan_ds.window(*ms_ds.bounds)
                if not intersect((pan_win, pan_ds.window(*pan_ds.bounds))):
                    raise OrthorityError('Pan and multispectral bounds do not overlap.')
                pan_win = common.expand_window_to_grid(pan_win)
                pan_win = pan_win.crop(*pan_ds.shape)

                # find shared bounds MS window
                ms_win = ms_ds.window(*pan_ds.bounds)
                ms_win = common.expand_window_to_grid(ms_win)
                ms_win = ms_win.crop(*ms_ds.shape)
            else:
                # pan and MS have different CRSs (it is possible to work around this, but it
                # complicates the code and is an unlikely use case)
                raise OrthorityError('Pan and multispectral images should have the same CRS.')

            # test resolutions
            pan_res = np.abs((pan_src_transform[0], pan_src_transform[4]))
            ms_res = np.abs((ms_src_transform[0], ms_src_transform[4]))
            if np.any(pan_res > ms_res):
                raise OrthorityError(
                    f'Pan resolution: {tuple(pan_res.tolist())} exceeds multispectral resolution: '
                    f'{tuple(ms_res.tolist())}.'
                )

            # create the WarpedVRT profiles ('src_transform' items are required for
            # un-georeferenced images)
            profiles = {}
            pan_transform = window_transform(pan_win, pan_src_transform)
            ms_transform = window_transform(ms_win, ms_src_transform)
            profiles['pan_to_pan'] = dict(
                crs=pan_ds.crs,
                src_transform=pan_src_transform,
                transform=pan_transform,
                width=pan_win.width,
                height=pan_win.height,
            )
            profiles['ms_to_pan'] = profiles['pan_to_pan'].copy()
            profiles['ms_to_pan'].update(src_transform=ms_src_transform)

            profiles['ms_to_ms'] = dict(
                crs=ms_ds.crs,
                src_transform=ms_src_transform,
                transform=ms_transform,
                width=ms_win.width,
                height=ms_win.height,
            )
            profiles['pan_to_ms'] = profiles['ms_to_ms'].copy()
            profiles['pan_to_ms'].update(src_transform=pan_src_transform)

            # add common config items
            for profile in profiles.values():
                profile.update(
                    dtype=PanSharpen._working_dtype,
                    nodata=PanSharpen._working_nodata,
                    num_threads=os.cpu_count(),
                )
        return profiles

    def _validate_indexes(
        self,
        pan_im: DatasetReader,
        ms_im: DatasetReader,
        pan_index: int,
        ms_indexes: Sequence[int],
    ) -> Sequence[int]:
        """Validate pan & MS indexes."""
        if pan_index <= 0 or pan_index > pan_im.count:
            pan_name = common.get_filename(pan_im)
            raise OrthorityError(
                f"Pan index {pan_index} is invalid for '{pan_name}' with {pan_im.count} band(s)."
            )

        if ms_indexes is None or len(ms_indexes) == 0:
            # default to non-alpha band indexes
            ms_indexes = [
                bi + 1 for bi in range(ms_im.count) if ms_im.colorinterp[bi] != ColorInterp.alpha
            ]

        # test ms_indexes are in range (allows user ms_indexes that are alpha bands)
        ms_indexes_ = np.array(ms_indexes)
        if np.any(ms_indexes_ <= 0) or np.any(ms_indexes_ > ms_im.count):
            ms_name = common.get_filename(ms_im)
            raise OrthorityError(
                f"Multispectral indexes {tuple(ms_indexes)} contain out of range values for "
                f"'{ms_name}' with {ms_im.count} band(s)."
            )

        if len(set(ms_indexes)) < len(ms_indexes):
            ms_name = common.get_filename(ms_im)
            raise OrthorityError(
                f"Multispectral indexes {tuple(ms_indexes)} contain duplicate values for "
                f"'{ms_name}' with {ms_im.count} band(s)"
            )
        return ms_indexes

    def _get_stats(
        self,
        pan_im: rio.DatasetReader,
        ms_im: rio.DatasetReader,
        pan_index: int,
        ms_indexes: Sequence[int] | np.ndarray,
        progress: dict,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return pan / MS means and covariances for the given downsampled pan, and multispectral
        datasets. Uses the "Numerically Stable Parallel Computation of (Co-)Variance" method
        described in https://doi.org/10.1145/3221269.3223036 to aggregate stats over image tiles.
        """

        def get_tile_stats(
            pan_im: rio.DatasetReader,
            ms_im: rio.DatasetReader,
            indexes: Sequence[int],
            tile_win: Window,
        ) -> tuple[int, np.ndarray, np.ndarray]:
            """Thread safe function to return the pan / MS pixel count, means and sum of deviation
            products for the given ``tile_win``.  Returned values are zero if the tile is fully
            masked.
            """
            # read pan and MS tiles (without masked arrays which don't release GIL)
            with self._pan_lock:
                pan_array = pan_im.read(indexes=pan_index, window=tile_win)
            with self._ms_lock:
                ms_array = ms_im.read(indexes=ms_indexes, window=tile_win)

            # mask and combine pan & MS
            pan_mask = np.logical_not(common.nan_equals(pan_array, pan_im.nodata))
            ms_mask = np.logical_not(common.nan_equals(ms_array, ms_im.nodata)).all(axis=0)
            mask = pan_mask & ms_mask
            pan_ms_array = np.concatenate(
                (pan_array[mask].reshape(1, -1), ms_array[:, mask].reshape(len(indexes), -1)),
                axis=0,
            )

            # find tile mean & sum of deviation products as in eq 12-13 in the paper
            tile_n = mask.sum()
            tile_mean = pan_ms_array.mean(axis=1) if tile_n > 0 else np.zeros(pan_ms_array.shape[0])
            pan_ms_array -= tile_mean.reshape(-1, 1)
            tile_prod = pan_ms_array.dot(pan_ms_array.T)
            return tile_n, tile_mean, tile_prod

        # accumulate pan / MS values over tiles
        with ExitStack() as ex_stack:
            # find tile stats in a thread pool and aggregate (with each pool thread's BLAS /
            # OpenMP pools limited to 1 thread)
            n = 0
            means = np.zeros(len(ms_indexes) + 1, dtype=self._working_dtype)
            prod = np.zeros((len(ms_indexes) + 1,) * 2, dtype=self._working_dtype)
            limiter = ex_stack.enter_context(common.limit_blas_omp_threads(limits=1))
            executor = ex_stack.enter_context(
                ThreadPoolExecutor(max_workers=os.cpu_count(), initializer=limiter.initialiser)
            )
            futures = [
                executor.submit(get_tile_stats, pan_im, ms_im, ms_indexes, tile_win)
                for tile_win in common.block_windows(ms_im, block_shape=self._stats_block_shape)
            ]

            for future in tqdm(as_completed(futures), **progress, total=len(futures)):
                try:
                    tile_n, tile_mean, tile_prod = future.result()
                except Exception as ex:
                    executor.shutdown(wait=False, cancel_futures=True)
                    raise RuntimeError('Could not get tile statistics.') from ex

                if tile_n > 0:
                    # eq 21 from the paper
                    mean_diffs = tile_mean - means
                    mean_diffs_ = mean_diffs.reshape(-1, 1).dot(mean_diffs.reshape(1, -1))
                    prod += tile_prod + mean_diffs_ * (n * tile_n) / (n + tile_n)
                    # eq 17 from the paper
                    n += tile_n
                    means += mean_diffs * tile_n / n

        # convert prod to unbiased covariance (as with numpy.cov() default)
        cov = prod / (n - 1)
        if logger.getEffectiveLevel() <= logging.DEBUG:
            logger.debug(f"Pan / multispectral means: {means.round(4)}.")
            logger.debug(f"Pan / multispectral covariance: \n{cov.round(4)}.")

        return means, cov

    def _get_coeffs(self, cov: np.ndarray) -> np.ndarray:
        """Return the Gram-Schmidt coefficients for the given pan / MS covariances."""
        # Recursive method to find the GS coefficients:
        #  Bkj = cov(Xk, Zj)/var(Zj, Zj)
        # where Xk are the original bands and Zj the GS transformed bands, using the GS transform:
        #  Zk = Xk - sum(Bkj.Zj, for j=0..k-1)

        # vector to contain var(Zk)
        var_z = np.zeros(cov.shape[0])
        # initialise for Z0=X0
        var_z[0] = cov[0, 0]
        # matrix to contain cov(Xk, Zj) (only the lower triangular portion is used)
        cov_xz = np.zeros(cov.shape, dtype=self._working_dtype)
        # initialise for Z0=X0
        cov_xz[:, 0] = cov[:, 0]

        b = np.eye(*cov.shape, dtype=self._working_dtype)
        for k in range(1, cov.shape[0]):
            # find Bkj for Zk
            bk = cov_xz[k, :k] / var_z[:k]
            # with Bkj, find var(Zk)
            var_z[k] = cov[k, k] - bk @ cov_xz[k, :k]
            # with Bkj, find cov(Xi, Zk)
            for i in range(k + 1, cov.shape[0]):
                cov_xz[i, k] = cov[i, k] - bk @ cov_xz[i, :k]
            b[k, :k] = bk

        if logger.getEffectiveLevel() <= logging.DEBUG:
            logger.debug(f"Gram-Schmidt coefficients: \n{b.round(4)}")

        return b

    def _process_tile(
        self,
        pan_im: DatasetReader,
        pan_ds_im: DatasetReader,
        ms_im: DatasetReader,
        tile_win: Window,
        pan_index: int,
        ms_indexes: Sequence[int],
        out_im: DatasetWriter,
        interp: Interp | str,
        write_mask: bool,
        means: np.ndarray,
        coeffs: np.ndarray,
    ) -> None:
        """Thread-safe function to pan-sharpen and write a tile."""
        # find MS grid tile window corresponding to the pan grid tile_win
        tile_ds_win = ms_im.window(*pan_im.window_bounds(tile_win))
        # expand tile_ds_win so that partial resampling kernel coverage is discarded when upsampling
        # back to tile_win
        interp = Interp(interp)
        expand_pixels = {Interp.lanczos: 3, Interp.cubic: 2}.get(interp, 1)
        tile_ds_win = common.expand_window_to_grid(tile_ds_win, (expand_pixels, expand_pixels))
        tile_ds_win = tile_ds_win.crop(*ms_im.shape)

        # read pan and MS tiles
        with self._pan_lock:
            pan_ds_array = pan_ds_im.read(indexes=pan_index, window=tile_ds_win)
        with self._ms_lock:
            ms_array = ms_im.read(indexes=ms_indexes, window=tile_ds_win)

        # find the GS transformed bands on the MS grid (nodata nans are passed through)
        pan_ms_array = np.concatenate(
            (pan_ds_array.reshape(1, -1), ms_array.reshape(len(ms_indexes), -1)), axis=0
        )
        # GS coefficients are derived from covariances i.e. zero mean bands
        pan_ms_array -= means.reshape(-1, 1)
        gs_array = np.zeros(pan_ms_array.shape, dtype=self._working_dtype)
        gs_array[0] = pan_ms_array[0]
        for i in range(1, pan_ms_array.shape[0]):
            gs_array[i] = pan_ms_array[i] - coeffs[i, :i] @ gs_array[:i]

        # upsample gs_array to the pan grid (omitting the first i.e. pan band)
        gs_array = gs_array.reshape(gs_array.shape[0], tile_ds_win.height, tile_ds_win.width)
        gs_transform = ms_im.window_transform(tile_ds_win)
        gs_profile = dict(crs=ms_im.crs, transform=gs_transform)
        gs_us_profile = self._profiles['ms_to_pan'].copy()
        gs_us_profile.update(
            src_transform=gs_transform, src_nodata=self._working_nodata, num_threads=1
        )
        with (
            common.MemoryDataset(gs_array[1:], **gs_profile) as gs_im,
            WarpedVRT(gs_im, **gs_us_profile, resampling=interp.to_rio()) as gs_us_im,
        ):
            gs_us_array = gs_us_im.read(window=tile_win)

        # insert the full res pan band in place of the omitted band
        with self._pan_lock:
            pan_array = pan_im.read(indexes=pan_index, window=tile_win)
        pan_array -= means[0]
        gs_us_array = np.concatenate(
            (pan_array.reshape(1, -1), gs_us_array.reshape(len(ms_indexes), -1)), axis=0
        )

        # reverse the GS transform to find the pan sharpened MS bands
        ms_us_array = coeffs[1:] @ gs_us_array
        # add the forward transform subtracted means back
        ms_us_array += means[1:].reshape(-1, 1)
        ms_us_array = ms_us_array.reshape(len(ms_indexes), tile_win.height, tile_win.width)

        # convert the dtype, and nodata value if necessary
        mask = common.nan_equals(ms_us_array, self._working_nodata)
        ms_us_array = common.convert_array_dtype(ms_us_array, out_im.dtypes[0])
        if out_im.nodata is not None and not common.nan_equals(out_im.nodata, self._working_nodata):
            ms_us_array[mask] = out_im.nodata

        # write the pan-sharpened tile
        with self._out_lock:
            out_im.write(ms_us_array, window=tile_win)
            if write_mask:
                out_im.write_mask(mask, window=tile_win)

    def process(
        self,
        out_file: str | PathLike | OpenFile,
        pan_index: int = _default_alg_config['pan_index'],
        ms_indexes: Sequence[int] = _default_alg_config['ms_indexes'],
        weights: bool | Sequence[float] = _default_alg_config['weights'],
        interp: str | Interp = _default_alg_config['interp'],
        write_mask: bool | None = common._default_out_config['write_mask'],
        dtype: str = common._default_out_config['dtype'],
        compress: str | Compress | None = common._default_out_config['compress'],
        build_ovw: bool = common._default_out_config['build_ovw'],
        creation_options: dict | None = None,
        driver: str | Driver = common._default_out_config['driver'],
        overwrite: bool = common._default_out_config['overwrite'],
        progress: bool | Sequence[dict] = False,
    ):
        """
        Pan-sharpen.

        The pan-sharpened image is created on the panchromatic pixel grid.  Pan-sharpened image
        bounds are the intersection of the panchromatic and multispectral image bounds.

        Pan-sharpening consists of two steps, both of which process image tiles concurrently:

        1. Derive the Gram-Schmidt parameters from image statistics.
        2. Generate the pan-sharpened image.

        :param out_file:
            Pan-sharpened image file to create.  Can be a path or URI string, or an
            :class:`~fsspec.core.OpenFile` object in binary mode (``'wb'``).
        :param pan_index:
            Index of the panchromatic band to use (1-based).
        :param ms_indexes:
            Indexes of the multispectral bands to use (1-based).  If set to ``None`` (the default),
            all non-alpha multispectral bands are used.
        :param weights:
            Multi-spectral to panchromatic weights (≥0).  If set to ``None`` (the default),
            weights are estimated from the images.

            .. deprecated:: 0.8.0

                This parameter has no effect and will be removed in a future release.

        :param interp:
            Interpolation method for upsampling the Gram-Schmidt bands.
        :param write_mask:
            Mask valid pan-sharpened pixels with an internal mask (``True``), or with a nodata
            value based on ``dtype`` (``False``). An internal mask helps remove nodata noise
            caused by lossy compression. If set to ``None`` (the default), the mask will be
            written when JPEG compression is used.
        :param dtype:
            Pan-sharpened image data type (``uint8``, ``uint16``, ``int16``, ``float32`` or
            ``float64``).  If set to ``None`` (the default), the source image data type is used.
        :param compress:
            Pan-sharpened image compression type (``jpeg``, ``deflate``, ``lzw`` or ``zstd``).
            ``deflate``, ``lzw`` and ``zstd`` can be used with any ``dtype``, and ``jpeg`` with
            the uint8 ``dtype``.  With supporting Rasterio builds, ``jpeg`` can also be used with
            uint16, in which case the ortho is 12 bit JPEG compressed. If ``compress`` is set to
            ``None`` (the default), ``jpeg`` is used for the uint8 ``dtype``, and ``deflate``
            otherwise.
        :param build_ovw:
            Whether to build overviews for the pan-sharpened image.
        :param creation_options:
            Pan-sharpened image creation options as dictionary of ``name: value`` pairs.  If
            supplied, ``compress`` is ignored.  See the `GDAL docs
            <https://gdal.org/en/latest/drivers/raster/gtiff.html#creation-options>`__ for details.
        :param driver:
            Pan-sharpened image driver (``gtiff`` or ``cog``).
        :param overwrite:
            Whether to overwrite the pan-sharpened image if it exists.
        :param progress:
            Whether to display a progress bar monitoring the portion of tiles processed in each
            step. Can be set to a sequence of two argument dictionaries that define a custom
            `tqdm <https://tqdm.github.io/docs/tqdm/>`_ bar for each step.
        """
        if weights:
            warnings.warn(
                "The 'weights' parameter has no effect.  It is deprecated and will be removed in a "
                "future release.",
                category=FutureWarning,
                stacklevel=2,
            )
        # set up progress bars
        if progress is True:
            progress = [
                common.get_tqdm_kwargs(desc=desc, unit='blocks')
                for desc in ['Statistics', 'Sharpening']
            ]
        elif progress is False:
            progress = [dict(disable=True, leave=False)] * 2

        exit_stack = ExitStack()
        with exit_stack:
            exit_stack.enter_context(common.suppress_no_georef())

            # open pan & MS images
            exit_stack.enter_context(
                rio.Env(
                    GDAL_NUM_THREADS='ALL_CPUS',
                    GTIFF_FORCE_RGBA=False,
                    GDAL_TIFF_INTERNAL_MASK=True,
                )
            )
            pan_im = exit_stack.enter_context(common.OpenRaster(self._pan_file, 'r'))
            ms_im = exit_stack.enter_context(common.OpenRaster(self._ms_file, 'r'))

            # validate indexes
            ms_indexes = self._validate_indexes(pan_im, ms_im, pan_index, ms_indexes)

            # open output image & resolve write_mask
            dtype = dtype or ms_im.dtypes[0]
            pan_profile = self._profiles['pan_to_pan']
            out_profile, write_mask = common.create_profile(
                driver=driver,
                shape=(len(ms_indexes), pan_profile['height'], pan_profile['width']),
                dtype=dtype,
                compress=compress,
                write_mask=write_mask,
                creation_options=creation_options,
            )
            out_profile.update(crs=pan_profile['crs'], transform=pan_profile['transform'])
            out_im = exit_stack.enter_context(
                common.OpenRaster(out_file, 'w', overwrite=overwrite, **out_profile)
            )

            # copy colorinterp from MS to output
            out_im.colorinterp = [ms_im.colorinterp[mi - 1] for mi in ms_indexes]

            # open MS and downsampled pan datasets on the MS grid
            pan_ds_im = exit_stack.enter_context(
                WarpedVRT(pan_im, **self._profiles['pan_to_ms'], resampling=Resampling.average)
            )
            ms_im = exit_stack.enter_context(WarpedVRT(ms_im, **self._profiles['ms_to_ms']))

            # find the GS coefficients
            means, cov = self._get_stats(pan_ds_im, ms_im, pan_index, ms_indexes, progress[0])
            coeffs = self._get_coeffs(cov)

            # open the pan dataset on its own grid
            pan_im = exit_stack.enter_context(WarpedVRT(pan_im, **self._profiles['pan_to_pan']))

            # pan-sharpen tiles in a thread pool (with each pool thread's BLAS / OpenMP pools
            # limited to 1 thread)
            limiter = exit_stack.enter_context(common.limit_blas_omp_threads(limits=1))
            executor = exit_stack.enter_context(
                ThreadPoolExecutor(max_workers=os.cpu_count(), initializer=limiter.initialiser)
            )
            futures = [
                executor.submit(
                    self._process_tile,
                    pan_im,
                    pan_ds_im,
                    ms_im,
                    tile_win,
                    pan_index,
                    ms_indexes,
                    out_im,
                    interp,
                    write_mask,
                    means,
                    coeffs,
                )
                # empirically, a block_shape of (512, 1024) gives the best overall performance &
                # memory usage
                for tile_win in common.block_windows(out_im, block_shape=self._process_block_shape)
            ]

            pbar = exit_stack.enter_context(tqdm(**progress[1], total=len(futures)))
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as ex:
                    executor.shutdown(wait=False, cancel_futures=True)
                    raise RuntimeError('Could not pan sharpen tile.') from ex
                pbar.update()
            pbar.refresh()

            if build_ovw:
                common.build_overviews(out_im)

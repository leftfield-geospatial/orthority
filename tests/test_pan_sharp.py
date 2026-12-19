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

from __future__ import annotations

import logging
import os
from contextlib import ExitStack
from itertools import product
from pathlib import Path

import numpy as np
import pytest
import rasterio as rio
from rasterio.enums import ColorInterp, MaskFlags, Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window
from rasterio.windows import transform as window_transform

from orthority import common
from orthority.enums import Compress, Driver, Interp
from orthority.errors import OrthorityError
from orthority.pan_sharp import PanSharpen
from tests.conftest import create_profile

logger = logging.getLogger(__name__)


@pytest.fixture(scope='session')
def pan_sharpen(pan_file: Path, ms_file: Path) -> PanSharpen:
    """A pan-sharpener."""
    return PanSharpen(pan_file, ms_file)


@pytest.fixture(scope='session')
def mask_pan_file(
    pan_file: Path, webmerc_crs: str, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """Georeferenced and internally masked panchromatic image with a border of masked pixels along
    the top and left edges.
    """
    # read pan_file
    with rio.open(pan_file, 'r') as src_im:
        out_array = src_im.read()

    # mask out_array
    pad = 100
    nodata = 0
    out_array[:, :pad, :] = nodata
    out_array[:, :, :pad] = nodata

    # create a georeferenced profile
    transform = rio.Affine(2, 0, 10, 0, -2, 20)
    out_profile = create_profile(out_array, crs=webmerc_crs, transform=transform)

    # write to output file
    out_file = tmp_path_factory.mktemp('data').joinpath('mask_pan.tif')
    with rio.open(out_file, 'w', **out_profile) as out_im:
        out_im.write(out_array)
        out_im.write_mask((out_array != nodata).all(axis=0))
    return out_file


@pytest.fixture(scope='session')
def mask_ms_file(ms_file: Path, webmerc_crs: str, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Georeferenced and internally masked multispectral image with a border of masked pixels along
    the bottom and right edges.  Also has a non-standard ``colorinterp``.  Same extents as
    ``mask_pan_file``.
    """
    # read ms_file
    with rio.open(ms_file, 'r') as src_im:
        out_array = src_im.read()

    # mask out_array
    scale = 4  # scale relative to mask_pan_file
    pad = int(100 / scale)
    nodata = 0
    out_array[:, -pad:, :] = nodata
    out_array[:, :, -pad:] = nodata

    # create a georeferenced profile that shares bounds with mask_pan_file
    transform = rio.Affine(2, 0, 10, 0, -2, 20) * rio.Affine.scale(scale)
    out_profile = create_profile(out_array, crs=webmerc_crs, transform=transform)

    # write to output file
    out_file = tmp_path_factory.mktemp('data').joinpath('mask_ms.tif')
    with rio.open(out_file, 'w', **out_profile) as out_im:
        out_im.colorinterp = [ColorInterp.nir, ColorInterp.yellow, ColorInterp.coastal]
        out_im.write(out_array)
        out_im.write_mask((out_array != nodata).all(axis=0))
    return out_file


def test_init_profiles(pan_file: Path, ms_file: Path):
    """Basic test of pan / MS reprojection profiles."""
    pan_sharp = PanSharpen(pan_file, ms_file)

    req_keys = ['crs', 'src_transform', 'transform', 'width', 'height']
    for profile_key in ['pan_to_pan', 'pan_to_ms', 'ms_to_ms', 'ms_to_pan']:
        assert profile_key in pan_sharp._profiles
        profile = pan_sharp._profiles[profile_key]
        assert all([k in profile for k in req_keys])
        assert profile['dtype'] == PanSharpen._working_dtype
        assert common.nan_equals(profile['nodata'], PanSharpen._working_nodata)
        assert profile['num_threads'] == os.cpu_count()


def test_init_res_error(pan_file: Path, ms_file: Path):
    """Test initialisation raises an error when the pan resolution is larger than the multispectral
    resolution.
    """
    with pytest.raises(OrthorityError, match='resolution'):
        _ = PanSharpen(ms_file, pan_file)


def test_init_bounds_error(mask_pan_file: Path, mask_ms_file: Path):
    """Test initialisation raises an error when pan and multispectral bounds don't overlap."""
    with ExitStack() as stack:
        # create a pan dataset whose bounds are shifted past those of mask_ms_file
        pan_im = stack.enter_context(rio.open(mask_pan_file))
        pan_transform = pan_im.transform * rio.Affine.translation(pan_im.shape[1], 0)
        pan_im = stack.enter_context(
            WarpedVRT(pan_im, transform=pan_transform, width=pan_im.width, height=pan_im.height)
        )

        with pytest.raises(OrthorityError, match='bounds'):
            _ = PanSharpen(pan_im, mask_ms_file)


def test_init_crs_error(odm_dem_file: Path, ngi_dem_file: Path):
    """Test initialisation raises an error when pan and multispectral CRSs don't match."""
    with pytest.raises(OrthorityError, match='same CRS'):
        _ = PanSharpen(odm_dem_file, ngi_dem_file)


def _test_pan_sharp_file(out_file, pan_file, ms_file, ms_indexes=None):
    """Test pan-sharpened file geo-referencing, masking and content."""
    with ExitStack() as stack:
        out_im = stack.enter_context(common.OpenRaster(out_file))
        pan_im = stack.enter_context(common.OpenRaster(pan_file))
        ms_im = stack.enter_context(common.OpenRaster(ms_file))

        # find the MS transform, and pan grid window defining the pan-sharpened bounds
        test_dtype = 'float32'
        ms_transform = ms_im.transform
        pan_transform = pan_im.transform
        pan_ovl_win = Window(0, 0, pan_im.width, pan_im.height)
        if ms_im.crs is None:
            # MS not georeferenced - assume bounds match
            ms_scale = np.array(pan_im.shape) / ms_im.shape
            ms_transform = pan_transform * rio.Affine.scale(*ms_scale[::-1])
        elif pan_im.crs is None:
            # pan not georeferenced - assume bounds match
            pan_scale = np.array(ms_im.shape[::-1]) / pan_im.shape[::-1]
            pan_transform = ms_im.transform * rio.Affine.scale(*pan_scale)
        else:
            # MS and pan georeferenced - find overlapping bounds
            pan_ovl_win = common.expand_window_to_grid(pan_im.window(*ms_im.bounds))
            pan_ovl_win = pan_ovl_win.crop(*pan_im.shape)

        # test the pan-sharpened grid
        assert out_im.crs == pan_im.crs
        assert out_im.transform == window_transform(pan_ovl_win, pan_transform)
        assert out_im.shape == (pan_ovl_win.height, pan_ovl_win.width)

        # reproject the pan-sharpened and pan images to the MS grid
        out_profile = dict(
            crs=ms_im.crs,
            transform=ms_transform,
            width=ms_im.width,
            height=ms_im.height,
            dtype=test_dtype,
            nodata=float('nan'),
            resampling=Resampling.average,
        )
        out_im = stack.enter_context(WarpedVRT(out_im, **out_profile))
        out_array = out_im.read(out_dtype=test_dtype)
        out_mask = out_im.dataset_mask().view('bool')

        pan_profile = out_profile.copy()
        pan_profile.update(src_transform=pan_transform)
        pan_im = stack.enter_context(WarpedVRT(pan_im, **pan_profile))
        pan_mask = pan_im.dataset_mask().view('bool')

        # read the MS image window corresponding to the pan-sharpened bounds
        default_ms_indexes = [
            bi + 1 for bi in range(ms_im.count) if ms_im.colorinterp[bi] != ColorInterp.alpha
        ]
        ms_indexes = ms_indexes or default_ms_indexes
        ms_array = ms_im.read(ms_indexes, out_dtype=test_dtype)
        ms_mask = ms_im.dataset_mask().view('bool')

        # test the pan sharpened mask and content
        ref_mask = ms_mask & pan_mask
        assert (out_mask == ref_mask).all()
        abs_err = np.abs(out_array[:, ref_mask] - ms_array[:, ref_mask])
        assert abs_err.mean() < 1
        assert abs_err.std() < 1


# ruff: ignore[E501]
@pytest.mark.parametrize(
    'pan_profile, ms_profile',
    [
        # pan & MS not georeferenced
        (dict(), dict()),
        # pan georeferenced
        (
            dict(crs='EPSG:3857', src_transform=(t := rio.Affine(2, 0, 10, 0, -2, 20)), transform=t),
            dict(),
        ),
        # MS georeferenced
        (dict(), dict(crs='EPSG:3857', src_transform=t, transform=t)),
        # pan & MS georeferenced with matching bounds
        (
            dict(crs='EPSG:3857', src_transform=t, transform=t),
            dict(crs='EPSG:3857', src_transform=(ms_t := t * rio.Affine.scale(4)), transform=ms_t),
        ),
        # pan & MS georeferenced with MS bounds inside pan bounds
        (
            dict(crs='EPSG:3857', src_transform=t, transform=t, width=1200, height=800),
            dict(crs='EPSG:3857', src_transform=ms_t, transform=ms_t * rio.Affine.translation(50, 50), width=342 - 50, height=228 - 50),
        ),
        # pan & MS georeferenced with MS bounds overlapping pan bounds
        (
            dict(crs='EPSG:3857', src_transform=t, transform=t),
            dict(crs='EPSG:3857', src_transform=ms_t, transform=ms_t * rio.Affine.translation(50, 50), nodata=0),
        ),
    ],
)  # fmt: skip
def test_georef(pan_file: Path, ms_file: Path, pan_profile: dict, ms_profile: dict, tmp_path: Path):
    """Test the geo-referencing, masking and content of the pan-sharpened image with different
    combinations of pan & MS georeferencing and bounds.
    """
    out_file = tmp_path.joinpath('pan_sharp.tif')
    with rio.open(pan_file, 'r') as pan_im, rio.open(ms_file, 'r') as ms_im:
        # set profile widths & heights if they are not set already
        pan_profile.setdefault('width', pan_im.width)
        pan_profile.setdefault('height', pan_im.height)
        ms_profile.setdefault('width', ms_im.width)
        ms_profile.setdefault('height', ms_im.height)

        # simulate pan & MS georeferencing, and pan-sharpen
        with WarpedVRT(pan_im, **pan_profile) as pan_im, WarpedVRT(ms_im, **ms_profile) as ms_im:
            pan_sharp = PanSharpen(pan_im, ms_im)
            pan_sharp.process(out_file, compress='deflate')
            assert out_file.exists()

            _test_pan_sharp_file(out_file, pan_im, ms_im)


@pytest.mark.parametrize('vrt_profile', [None, dict(nodata=0), dict(add_alpha=True)])
def test_mask(mask_pan_file: Path, mask_ms_file: Path, tmp_path: Path, vrt_profile: dict):
    """Test the masking of the pan-sharpened image when pan & MS images have internal, nodata or
    alpha masks.
    """
    with ExitStack() as exit_stack:
        pan_im = exit_stack.enter_context(rio.open(mask_pan_file, 'r'))
        ms_im = exit_stack.enter_context(rio.open(mask_ms_file, 'r'))

        if vrt_profile:
            pan_im = exit_stack.enter_context(WarpedVRT(pan_im, **vrt_profile))
            ms_im = exit_stack.enter_context(WarpedVRT(ms_im, **vrt_profile))

        pan_sharp = PanSharpen(pan_im, ms_im)
        out_file = tmp_path.joinpath('pan_sharp.tif')
        pan_sharp.process(out_file, compress='deflate')
        assert out_file.exists()

        _test_pan_sharp_file(out_file, pan_im, ms_im)


def test_content(pan_file: Path, ms_file: Path, odm_image_file: Path, tmp_path: Path):
    """Test the full resolution pan-sharpened image against the source image used to generate
    ``pan_file`` and ``ms_file``.
    """
    pan_sharp = PanSharpen(pan_file, ms_file)
    out_file = tmp_path.joinpath('pan_sharp.tif')
    pan_sharp.process(out_file, dtype='float32', compress='deflate')
    assert out_file.exists()

    with rio.open(odm_image_file) as ref_im, rio.open(out_file) as out_im:
        ref_array = ref_im.read()
        out_array = out_im.read()

    err_array = np.abs(out_array - ref_array)
    assert err_array.mean() < 5
    assert err_array.std() < 5


def test_stats(pan_file: Path, ms_file: Path, monkeypatch: pytest.MonkeyPatch):
    """Test block-by-block ``PanSharpen._get_stats()`` against full band reference values."""
    working_dtype = PanSharpen._working_dtype
    pan_sharp = PanSharpen(pan_file, ms_file)

    with ExitStack() as stack:
        pan_im = stack.enter_context(rio.open(pan_file, 'r'))
        ms_im = stack.enter_context(rio.open(ms_file, 'r'))
        pan_ds_im = stack.enter_context(
            WarpedVRT(pan_im, **pan_sharp._profiles['pan_to_ms'], resampling=Resampling.average)
        )
        ms_im = stack.enter_context(WarpedVRT(ms_im, **pan_sharp._profiles['ms_to_ms']))

        # find reference full band stats
        pan_ds_array = pan_ds_im.read(out_dtype=working_dtype)
        ms_array = ms_im.read(out_dtype=working_dtype)
        pan_ms_array = np.concatenate(
            (pan_ds_array.reshape(1, -1), ms_array.reshape(ms_array.shape[0], -1)), axis=0
        )
        ref_means = pan_ms_array.mean(axis=1)
        ref_cov = np.cov(pan_ms_array)

        # test stats with one band-sized block
        with monkeypatch.context() as mp:
            mp.setattr(PanSharpen, '_stats_block_shape', ms_im.shape)
            test_means, test_cov = pan_sharp._get_stats(pan_ds_im, ms_im, 1, ms_im.indexes, {})
        assert test_means == pytest.approx(ref_means, abs=1e-9)
        assert test_cov == pytest.approx(ref_cov, abs=1e-9)

        # test stats with many small blocks
        with monkeypatch.context() as mp:
            mp.setattr(PanSharpen, '_stats_block_shape', (64, 64))
            test_means, test_cov = pan_sharp._get_stats(pan_ds_im, ms_im, 1, ms_im.indexes, {})
        assert test_means == pytest.approx(ref_means, abs=1e-9)
        assert test_cov == pytest.approx(ref_cov, abs=1e-9)


def test_gs_coeffs(pan_file: Path, ms_file: Path):
    """Test the ``PanSharpen._get_coeffs()`` GS coefficients against full band reference values."""
    working_dtype = PanSharpen._working_dtype
    pan_sharp = PanSharpen(pan_file, ms_file)

    with ExitStack() as stack:
        pan_im = stack.enter_context(rio.open(pan_file, 'r'))
        ms_im = stack.enter_context(rio.open(ms_file, 'r'))
        pan_ds_im = stack.enter_context(
            WarpedVRT(pan_im, **pan_sharp._profiles['pan_to_ms'], resampling=Resampling.average)
        )
        ms_im = stack.enter_context(WarpedVRT(ms_im, **pan_sharp._profiles['ms_to_ms']))

        # find reference coefficients using a QR decomposition
        pan_ds_array = pan_ds_im.read(out_dtype=working_dtype)
        ms_array = ms_im.read(out_dtype=working_dtype)
        pan_ms_array = np.concatenate(
            (pan_ds_array.reshape(1, -1), ms_array.reshape(ms_array.shape[0], -1)), axis=0
        )
        pan_ms_array -= pan_ms_array.mean(axis=1).reshape(-1, 1)
        r = np.linalg.qr(pan_ms_array.T, mode='r')
        ref_coeffs = r.T / np.diagonal(r)

        # find test coefficients using PanSharpen
        _, cov = pan_sharp._get_stats(pan_ds_im, ms_im, 1, ms_im.indexes, {})
        test_coeffs = pan_sharp._get_coeffs(cov)

        assert test_coeffs == pytest.approx(ref_coeffs, abs=1e-6)


@pytest.mark.parametrize('interp', [Interp.nearest, Interp.bilinear, Interp.cubic, Interp.lanczos])
def test_resampling_kernel_coverage(
    pan_file: Path, ms_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interp: Interp
):
    """Test ``_process_tile()`` MS grid block overlap is sufficient for full resampling kernel
    coverage when upsampling GS transformed bands to the pan grid.
    """
    pan_sharp = PanSharpen(pan_file, ms_file)

    # find reference pan sharpened file using one band-sized block
    with monkeypatch.context() as mp, rio.open(pan_file) as pan_im:
        mp.setattr(PanSharpen, '_process_block_shape', pan_im.shape)
        ref_out_file = tmp_path.joinpath('pan_sharp_band.tif')
        pan_sharp.process(ref_out_file, interp=interp, compress='deflate')

    # find test pan sharpened file using many small blocks
    with monkeypatch.context() as mp:
        mp.setattr(PanSharpen, '_process_block_shape', (64, 64))
        test_out_file = tmp_path.joinpath('pan_sharp_block.tif')
        pan_sharp.process(test_out_file, interp=interp, compress='deflate')

    # compare full band and block-by-block pan sharpened files
    with rio.open(ref_out_file) as ref_im, rio.open(test_out_file) as test_im:
        ref_array = ref_im.read()
        test_array = test_im.read()
        assert (test_array == ref_array).all()


def test_process_weights_warning(pan_sharpen: PanSharpen, tmp_path: Path):
    """Test ``PanSharpen.process()`` raises a warning when the ``weights`` parameter is passed."""
    out_file = tmp_path.joinpath('pan_sharp.tif')
    with pytest.warns(FutureWarning, match='no effect'):
        pan_sharpen.process(out_file, weights=(1, 1, 1))


def test_process_pan_index_error(pan_sharpen: PanSharpen, tmp_path: Path):
    """Test ``PanSharpen.process()`` raises an error when ``pan_index`` is invalid."""
    out_file = tmp_path.joinpath('pan_sharp.tif')
    with pytest.raises(OrthorityError) as ex:
        pan_sharpen.process(out_file, pan_index=2)
    assert 'Pan index' in str(ex)


@pytest.mark.parametrize('ms_indexes', [(1, 2, 3), (3, 2, 1)])
def test_process_ms_indexes(pan_file: Path, ms_file: Path, tmp_path: Path, ms_indexes: tuple):
    """Test pan-sharpened bands are correctly defined by the ``PanSharpen.process()``
    ``ms_indexes`` parameter.
    """
    pan_sharp = PanSharpen(pan_file, ms_file)
    out_file = tmp_path.joinpath('pan_sharp.tif')
    pan_sharp.process(out_file, ms_indexes=ms_indexes, compress='deflate')
    assert out_file.exists()

    _test_pan_sharp_file(out_file, pan_file, ms_file, ms_indexes=ms_indexes)


def test_process_ms_indexes_error(pan_sharpen: PanSharpen, tmp_path: Path):
    """Test ``PanSharpen.process()`` raises an error when ``ms_indexes`` is invalid."""
    out_file = tmp_path.joinpath('pan_sharp.tif')
    for ms_indexes in [[0], [4]]:
        with pytest.raises(OrthorityError, match='out of range'):
            pan_sharpen.process(out_file, ms_indexes=ms_indexes)
    with pytest.raises(OrthorityError, match='duplicate'):
        pan_sharpen.process(out_file, ms_indexes=(1, 2, 2))


@pytest.mark.parametrize('interp', [Interp.bilinear, Interp.cubic, Interp.lanczos])
def test_process_interp(pan_sharpen: PanSharpen, tmp_path: Path, interp: Interp):
    """Test the ``PanSharpen.process()`` ``interp`` argument by comparing with an
    ``interp='nearest'`` image.
    """
    ref_file = tmp_path.joinpath('ref.tif')
    pan_sharpen.process(ref_file, compress='deflate', interp=Interp.nearest)
    test_file = tmp_path.joinpath('test.tif')
    pan_sharpen.process(test_file, compress='deflate', interp=interp)

    with rio.open(ref_file, 'r') as ref_im, rio.open(test_file, 'r') as test_im:
        ref_array = ref_im.read(out_dtype='float32')
        test_array = test_im.read(out_dtype='float32')

    # compare
    assert np.any(test_array != ref_array)
    abs_diff = np.abs(test_array - ref_array)
    assert abs_diff.mean() < 5
    assert abs_diff.std() < 5


@pytest.mark.parametrize('driver', Driver)
def test_process_driver(pan_sharpen: PanSharpen, tmp_path: Path, driver: Driver):
    """Test the ``PanSharpen.process()`` ``driver`` argument."""
    out_file = tmp_path.joinpath('pan_sharp.tif')
    pan_sharpen.process(out_file, driver=driver)
    assert out_file.exists()

    with rio.open(out_file, 'r') as out_im:
        assert out_im.driver.lower() == 'gtiff'
        im_struct = out_im.tags(ns='IMAGE_STRUCTURE')
        if driver is Driver.gtiff:
            assert 'LAYOUT' not in im_struct or im_struct['LAYOUT'].lower() != 'cog'
        else:
            assert im_struct['LAYOUT'].lower() == 'cog'


@pytest.mark.parametrize(
    'write_mask, compress',
    [(None, Compress.jpeg), (None, Compress.deflate), (False, None), (True, None)],
)
def test_process_write_mask(
    pan_sharpen: PanSharpen, tmp_path: Path, write_mask: bool, compress: Compress
):
    """Test the ``PanSharpen.process()`` ``write_mask`` argument and its default value interaction
    with compression.
    """
    out_file = tmp_path.joinpath('pan_sharp.tif')
    pan_sharpen.process(out_file, compress=compress, write_mask=write_mask)

    if write_mask is None:
        write_mask = True if compress is Compress.jpeg else False
    mask_flag = MaskFlags.per_dataset if write_mask else MaskFlags.nodata

    with rio.open(out_file, 'r') as out_im:
        assert all([mf[0] == mask_flag for mf in out_im.mask_flag_enums])
        assert (
            (out_im.nodata is None)
            if write_mask
            else common.nan_equals(out_im.nodata, common._nodata_vals[out_im.dtypes[0]])
        )


@pytest.mark.parametrize(
    'ms_dtype, out_dtype',
    [('uint8', None), ('float32', None), *[(None, dt) for dt in common._nodata_vals.keys()]],
)
def test_process_dtype(
    pan_file: Path, ms_file: Path, tmp_path: Path, ms_dtype: str, out_dtype: str
):
    """Test the ``PanSharpen.process()`` ``dtype`` argument and its default value interaction with
    the multispectral image dtype.
    """
    with rio.open(ms_file, 'r') as ms_im_:
        profile = dict(width=ms_im_.width, height=ms_im_.height, dtype=ms_dtype)
        with WarpedVRT(ms_im_, **profile) as ms_im:
            pan_sharp = PanSharpen(pan_file, ms_im)
            out_file = tmp_path.joinpath('pan_sharp.tif')
            pan_sharp.process(out_file, dtype=out_dtype)

        out_dtype = out_dtype or ms_im.dtypes[0]

    with rio.open(out_file, 'r') as out_im:
        assert out_im.profile['dtype'] == out_dtype


@pytest.mark.parametrize(
    'compress, dtype', [(None, 'uint8'), (None, 'float32'), *[(c, None) for c in Compress]]
)
def test_process_compress(pan_sharpen: PanSharpen, tmp_path: Path, compress: Compress, dtype: str):
    """Test the ``PanSharpen.process()`` ``compress`` argument and its default value interaction
    with ``dtype``.
    """
    out_file = tmp_path.joinpath('pan_sharp.tif')
    pan_sharpen.process(out_file, dtype=dtype, compress=compress)

    if compress is None:
        compress = Compress.jpeg if dtype == 'uint8' else Compress.deflate

    with rio.open(out_file, 'r') as out_im:
        assert compress.value in out_im.profile['compress'].lower()


@pytest.mark.parametrize('build_ovw, driver', [*product([True, False], Driver)])
def test_process_overview(pan_sharpen: PanSharpen, tmp_path: Path, build_ovw: bool, driver: Driver):
    """Test ``PanSharpen.process()`` creates overview(s) according to the ``build_ovw`` value."""
    out_file = tmp_path.joinpath('pan_sharp.tif')
    pan_sharpen.process(out_file, driver=driver, build_ovw=build_ovw)
    assert out_file.exists()

    with rio.open(out_file, 'r') as out_im:
        assert min(out_im.shape) >= 512
        assert len(out_im.overviews(1)) > 0 if build_ovw else len(out_im.overviews(1)) == 0


@pytest.mark.parametrize('driver', Driver)
def test_process_colorinterp(pan_file: Path, mask_ms_file: Path, tmp_path: Path, driver: Driver):
    """Test ``PanSharpen.process()`` copies ``colorinterp`` from source to pan-sharpened image."""
    out_file = tmp_path.joinpath('pan_sharp.tif')
    pan_sharp = PanSharpen(pan_file, mask_ms_file)
    # use deflate compression as JPEG forces the colorinterp to RGB
    pan_sharp.process(out_file, driver=driver, compress=Compress.deflate)
    assert out_file.exists()

    with rio.open(mask_ms_file, 'r') as ms_im, rio.open(out_file, 'r') as out_im:
        assert out_im.colorinterp == ms_im.colorinterp


def test_process_creation_options(pan_sharpen: PanSharpen, tmp_path: Path):
    """Test ``PanSharpen.process()`` configures the pan-sharpened image with
    ``creation_options``.
    """
    out_file = tmp_path.joinpath('pan_sharp.tif')
    pan_sharpen.process(
        out_file, creation_options=dict(tiled=True, compress='jpeg', jpeg_quality=50)
    )
    assert out_file.exists()

    with rio.open(out_file, 'r') as out_im:
        assert out_im.profile['tiled'] is True
        assert out_im.profile['compress'].lower() == 'jpeg'
        assert out_im.tags(ns='IMAGE_STRUCTURE')['JPEG_QUALITY'] == '50'


def test_process_progress(pan_sharpen: PanSharpen, tmp_path: Path, capsys: pytest.CaptureFixture):
    """Test ``PanSharpen.process()`` progress bar display."""
    # default bars
    out_file = tmp_path.joinpath('pan_sharp.tif')
    pan_sharpen.process(out_file, progress=True)
    cap = capsys.readouterr()
    progress_words = ['Statistics', 'Sharpening', 'blocks', '100%']
    assert all([w in cap.err for w in progress_words])

    # no bars
    pan_sharpen.process(out_file, overwrite=True, progress=False)
    cap = capsys.readouterr()
    assert not any([w in cap.err for w in progress_words])

    # custom bars
    descs = ['bar1', 'bar2']
    pan_sharpen.process(out_file, overwrite=True, progress=[dict(desc=d) for d in descs])
    cap = capsys.readouterr()
    assert all([w in cap.err for w in descs])


def test_process_ms_indexes_order(pan_file: Path, ms_file: Path, tmp_path: Path):
    """Test pan-sharpened bands do not depend on the ``PanSharpen.process()`` ``ms_indexes``
    order.
    """
    out_arrays = []
    out_file = tmp_path.joinpath('pan_sharp.tif')
    for ms_indexes in [(1, 2, 3), (3, 2, 1)]:
        pan_sharp = PanSharpen(pan_file, ms_file)
        pan_sharp.process(
            out_file,
            ms_indexes=ms_indexes,
            dtype='float32',
            compress=Compress.deflate,
            overwrite=True,
        )
        with rio.open(out_file, 'r') as out_im:
            out_arrays.append(out_im.read(indexes=ms_indexes))

    assert np.allclose(*out_arrays, atol=1e-3, rtol=0)

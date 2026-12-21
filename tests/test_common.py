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
import os
import sys
import warnings
from contextlib import contextmanager
from io import BytesIO, TextIOWrapper
from pathlib import Path
from threading import Thread

import cv2
import fsspec
import numpy as np
import pytest
import rasterio as rio
from affine import Affine
from rasterio.crs import CRS
from rasterio.enums import MaskFlags, PhotometricInterp
from rasterio.errors import NotGeoreferencedWarning
from rasterio.transform import from_origin
from threadpoolctl import threadpool_limits

from orthority import common
from orthority.enums import Compress, Driver
from orthority.errors import OrthorityError
from tests.conftest import checkerboard, create_profile


def test_suppress_nogeoref():
    """Test ``suppress_nogeoref()``."""
    with warnings.catch_warnings():
        warnings.simplefilter(action='error', category=NotGeoreferencedWarning)

        with common.suppress_no_georef():
            warnings.warn('test', category=NotGeoreferencedWarning, stacklevel=2)

        # test nesting of suppress_no_georef()
        with common.suppress_no_georef(), common.suppress_no_georef():
            warnings.warn('test', category=NotGeoreferencedWarning, stacklevel=2)

        # test context applies to created threads
        with common.suppress_no_georef():

            def issue_warning():
                warnings.warn('test', category=NotGeoreferencedWarning, stacklevel=2)

            thread = Thread(target=issue_warning)
            thread.start()
            thread.join()


@pytest.mark.parametrize(
    'a, b, exp_res',
    [
        # a & b arrays without nans
        (np.array([[0, 1, 2]]), np.array([[2, 1, 0]]), np.array([[False, True, False]])),
        # a & b arrays with nans
        (
            np.array([[np.nan, 1, np.nan]]),
            np.array([[np.nan, 1, 0]]),
            np.array([[True, True, False]]),
        ),
        # a an array and b a scalar
        (np.array([[np.nan, 1, 2]]), np.nan, np.array([[True, False, False]])),
        # a a scalar and b an array
        (1, np.array([[np.nan, 1, 2]]), np.array([[False, True, False]])),
    ],
)
def test_nan_equals(a: np.ndarray, b: np.ndarray, exp_res: np.ndarray):
    """Test ``nan_equals()``."""
    res = common.nan_equals(a, b)
    assert res.shape == exp_res.shape
    assert np.all(res == exp_res)


@pytest.mark.parametrize(
    'lat, lon, exp_epsg',
    [(-33, 23, 32734), (33, 23, 32634), (-33, 23 + 360, 32734), (33, 23 - 360, 32634)],
)
def test_utm_crs_from_latlon(lat: float, lon: float, exp_epsg: int):
    """Test ``utm_crs_from_latlon()``."""
    epsg = common.utm_crs_from_latlon(lat, lon)
    assert epsg == exp_epsg


@pytest.mark.parametrize(
    'schema, coll',
    [
        ({str: int}, dict(a=1, b=2)),
        (dict(a=1, b=2.2, c='c'), dict(a=1, b=2.2, c='c')),
        (dict(dict(a=1)), dict(dict(a=1))),
        ([int], [1, 2]),
        ([1, 2.2, 'c'], [1, 2.2, 'c']),
        ([[1]], [[1]]),
        ([dict], [dict(dict(a=1))]),
        (dict(a=None, b=None), dict(a=1, b=2)),
        ([None], [1, 2]),
    ],
)
def test_validate_collection(schema: list | dict, coll: list | dict):
    """Test ``validate_collection`` passes valid ``schema`` / ``coll`` combinations."""
    common.validate_collection(schema, coll)


@pytest.mark.parametrize(
    'schema, coll',
    [
        ({str: int}, {1: 1}),
        ({str: int}, {'a': 'a'}),
        (dict(a=1), dict(a=2)),
        (dict(a=1), dict(b=1)),
        ([int], ['a']),
        ([1, 2.2], [1, 2.3]),
        ([dict(dict(a=1))], [dict()]),
        (dict(a=[]), dict()),
        ([[]], [dict()]),
        ([dict()], [[]]),
    ],
)
def test_validate_collection_error(schema: list | dict, coll: list | dict):
    """Test ``validate_collection`` fails invalid ``schema`` / ``coll`` combinations."""
    with pytest.raises((ValueError, TypeError, KeyError)):
        common.validate_collection(schema, coll)


@pytest.mark.parametrize('file', ['odm_image_file', 'odm_image_url'])
def test_get_filename(file: str, request: pytest.FixtureRequest):
    """Test get_filename() returns with different ``file`` objects."""
    file = request.getfixturevalue(file)
    exp_val = Path(file).name
    assert common.get_filename(file) == exp_val
    ofile = fsspec.open(file, 'rb')
    assert common.get_filename(ofile) == exp_val
    with common.Open(file, 'rb') as f:
        assert common.get_filename(f) == exp_val
    with common.OpenRaster(file, 'r') as f:
        assert common.get_filename(f) == exp_val


@pytest.mark.parametrize('file', ['odm_image_file', 'odm_image_url'])
def test_join_ofile(file: str, request: pytest.FixtureRequest):
    """Test join_ofile() returns valid OpenFile instances for existing paths / URIs,
    with different base path / URI types, and with and without trailing slashes on the base path
    / URI.
    """
    file = request.getfixturevalue(file)
    ofile = fsspec.open(file)
    parts = str(file).replace('\\', '/').split('/')

    path_types = [str, fsspec.open, Path] if isinstance(file, Path) else [str, fsspec.open]
    for path_type in path_types:
        for pidx in [1, 2]:
            _base_path = '/'.join(parts[:-pidx])
            rel_path = '/'.join(parts[-pidx:])

            for base_path in map(path_type, [_base_path, _base_path + '/']):
                join_ofile = common.join_ofile(base_path, rel_path)
                assert isinstance(join_ofile, fsspec.core.OpenFile)
                assert join_ofile.path == ofile.path
                assert join_ofile.fs.exists(join_ofile.path)


@pytest.mark.parametrize('raster_file', ['odm_image_file', 'odm_image_url'])
def test_open_raster_read(raster_file: str, request: pytest.FixtureRequest):
    """Test OpenRaster in ``'r'`` mode with path / URI, fsspec OpenFile and dataset objects."""
    raster_file = request.getfixturevalue(raster_file)

    def _test_open_raster_read(_raster_file, test_closed: bool = True):
        """Test OpenRaster for the given ``_raster_file`` object."""
        with common.OpenRaster(_raster_file, 'r') as _ds:
            assert isinstance(_ds, rio.DatasetReader)
            assert not _ds.closed
            assert _ds.filename == Path(raster_file).name
            _ = _ds.read(1, window=_ds.block_window(1, 0, 0))
        if test_closed:
            assert _ds.closed

    _test_open_raster_read(raster_file)
    _test_open_raster_read(fsspec.open(raster_file, 'rb'))
    with common.OpenRaster(raster_file, 'r') as ds:
        _test_open_raster_read(ds, test_closed=False)
    assert ds.closed


def test_open_raster_write(tmp_path: Path):
    """Test OpenRaster in ``'w'`` mode with path / URI, fsspec OpenFile and dataset objects."""
    raster_file = tmp_path.joinpath('test_open_raster_write.tif')
    profile = rio.default_gtiff_profile
    array = np.ones((256, 256), dtype=profile['dtype'])
    profile.update(width=array.shape[1], height=array.shape[0], count=1)

    @contextmanager
    def _test_temp_file(filename: Path):
        """Test ``filename`` exists on exit, then delete."""
        try:
            yield filename
        finally:
            assert filename.exists()
            filename.unlink()

    def _test_open_raster_write(_raster_file, test_closed: bool = True):
        """Test OpenRaster for the given ``_raster_file`` object."""
        with common.OpenRaster(_raster_file, 'w', **profile) as _ds:
            assert isinstance(_ds, rio.io.DatasetWriter)
            assert not _ds.closed
            assert _ds.filename == Path(raster_file).name
            _ds.write(array, indexes=1)
        if test_closed:
            assert _ds.closed

    with _test_temp_file(raster_file):
        _test_open_raster_write(raster_file)
    with _test_temp_file(raster_file):
        _test_open_raster_write(fsspec.open(str(raster_file), 'wb'))
    with _test_temp_file(raster_file):
        with common.OpenRaster(raster_file, 'w', **profile) as ds:
            _test_open_raster_write(ds, test_closed=False)
        assert ds.closed


def test_open_raster_overwrite(tmp_path: Path):
    """Test the OpenRaster ``overwrite`` argument."""
    raster_file = tmp_path.joinpath('test_open_raster_overwrite.tif')
    profile = rio.default_gtiff_profile
    array = np.ones((256, 256), dtype=profile['dtype'])
    profile.update(width=array.shape[1], height=array.shape[0], count=1)
    raster_file.touch()

    def _test_open_raster_overwrite(_raster_file, overwrite: bool):
        with common.OpenRaster(_raster_file, 'w', overwrite=overwrite, **profile) as _ds:
            _ds.write(array, indexes=1)

    # test overwriting an existing file with overwrite=True
    _test_open_raster_overwrite(raster_file, overwrite=True)
    _test_open_raster_overwrite(fsspec.open(str(raster_file), 'wb'), overwrite=True)

    # test writing to an existing file with overwrite=False raises FileExistsError
    with pytest.raises(FileExistsError) as ex:
        _test_open_raster_overwrite(raster_file, overwrite=False)
    assert raster_file.name in str(ex.value)
    with pytest.raises(FileExistsError) as ex:
        _test_open_raster_overwrite(fsspec.open(str(raster_file), 'wb'), overwrite=False)
    assert raster_file.name in str(ex.value)


@pytest.mark.parametrize(
    'raster_file',
    [
        'unknown/unknown.tif',
        # TODO: add in URL tests when rio.open(opener=...) is working
        # 'https://un.known/unknown.tif',
        # 'https://raw.githubusercontent.com/leftfield-geospatial/orthority/main/unknown.tif',
    ],
)
def test_open_raster_not_found_error(raster_file: str):
    """Test OpenRaster raises a FileNotFoundError error with non-existing file path / URIs."""
    with pytest.raises(FileNotFoundError):
        with common.OpenRaster(raster_file, 'r'):
            pass
    ofile = fsspec.open(raster_file, 'rb')
    with pytest.raises(FileNotFoundError):
        with common.OpenRaster(ofile, 'r'):
            pass


@pytest.mark.parametrize(
    'file, kwargs',
    [
        ('ngi_oty_int_param_file', dict(newline=None, encoding='utf8')),
        ('ngi_oty_int_param_url', dict()),
    ],
)
def test_open_read(file: str, kwargs: dict, request: pytest.FixtureRequest):
    """Test Open in ``'rt'`` mode with path / URI, fsspec OpenFile and file objects."""
    file = request.getfixturevalue(file)

    def _test_open_read(_file, test_closed: bool = True, **kwargs):
        """Test Open for the given ``_file`` object."""
        with common.Open(_file, 'rt', **kwargs) as _f:
            assert isinstance(_f, TextIOWrapper)
            assert not _f.closed
            assert _f.filename == Path(file).name
            _ = _f.read()
        if test_closed:
            assert _f.closed

    _test_open_read(file)
    _test_open_read(fsspec.open(file, 'rt'))
    with common.Open(file, 'rt', **kwargs) as f:
        _test_open_read(f, test_closed=False, **kwargs)
    assert f.closed


def test_open_write(tmp_path: Path):
    """Test Open in ``'w'`` mode with path / URI, fsspec OpenFile and file objects."""
    file = tmp_path.joinpath('test_open_write.txt')

    @contextmanager
    def _test_temp_file(filename: Path):
        """Test ``filename`` exists on exit, then delete."""
        try:
            yield filename
        finally:
            assert filename.exists()
            assert filename.read_text()
            filename.unlink()

    def _test_open_write(_file, test_closed: bool = True, **kwargs):
        """Test Open for the given ``_file`` object."""
        with common.Open(_file, 'wt', **kwargs) as _f:
            assert isinstance(_f, TextIOWrapper)
            assert not _f.closed
            assert _f.filename == Path(file).name
            _f.write('test')
        if test_closed:
            assert _f.closed

    kwargs = dict(newline=None, encoding='utf8')
    with _test_temp_file(file):
        _test_open_write(file, **kwargs)
    with _test_temp_file(file):
        _test_open_write(fsspec.open(str(file), 'wt'), **kwargs)
    with _test_temp_file(file):
        with common.Open(file, 'wt', **kwargs) as f:
            _test_open_write(f, test_closed=False, **kwargs)
        assert f.closed


def test_open_overwrite(tmp_path: Path):
    """Test the Open ``overwrite`` argument."""
    file = tmp_path.joinpath('test_open_overwrite.txt')
    file.touch()

    def _test_open_overwrite(_file, overwrite: bool):
        with common.Open(_file, 'wt', overwrite=overwrite) as _f:
            _f.write('test')

    # test overwriting an existing file with overwrite=True
    _test_open_overwrite(file, overwrite=True)
    _test_open_overwrite(fsspec.open(str(file), 'wt'), overwrite=True)

    # test writing to an existing file with overwrite=False raises FileExistsError
    with pytest.raises(FileExistsError) as ex:
        _test_open_overwrite(file, overwrite=False)
    assert file.name in str(ex.value)
    with pytest.raises(FileExistsError) as ex:
        _test_open_overwrite(fsspec.open(str(file), 'wt'), overwrite=False)
    assert file.name in str(ex.value)


@pytest.mark.parametrize(
    'file',
    ['unknown/unknown.txt', 'https://un.known/unknown.txt', 'https://github.com/unknown.txt'],
)
def test_open_not_found_error(file: str):
    """Test Open raises a FileNotFoundError error with non-existing file path / URIs."""
    with pytest.raises(FileNotFoundError):
        with common.Open(file, 'rt'):
            pass
    ofile = fsspec.open(file, 'rt')
    with pytest.raises(FileNotFoundError):
        with common.Open(ofile, 'rt'):
            pass


@pytest.mark.parametrize('driver', Driver)
def test_create_profile_driver(driver: Driver):
    """Test ``create_profile()`` sets ``driver``."""
    profile, _ = common.create_profile(driver=driver, shape=(1, 1, 1), dtype='uint8')
    assert profile['driver'] == driver


def test_create_profile_shape():
    """Test ``create_profile()`` sets ``shape`` related items."""
    shape = (3, 2, 1)
    profile, _ = common.create_profile(driver=Driver.gtiff, shape=shape, dtype='uint8')
    assert profile['count'] == shape[0]
    assert profile['height'] == shape[1]
    assert profile['width'] == shape[2]


def test_create_profile_dtype():
    """Test ``create_profile()`` sets ``dtype``."""
    dtype = 'uint16'
    profile, _ = common.create_profile(driver=Driver.gtiff, shape=(1, 1, 1), dtype=dtype)
    assert profile['dtype'] == dtype


@pytest.mark.parametrize(
    'driver, exp_profile',
    [
        (Driver.gtiff, dict(tiled=True, blockxsize=512, blockysize=512, bigtiff='if_safer')),
        (Driver.cog, dict(blocksize=512, bigtiff='if_safer')),
    ],
)
def test_create_profile_non_config_items(driver: Driver, exp_profile: dict):
    """Test ``create_profile()`` non-configurable items."""
    profile, _ = common.create_profile(driver=driver, shape=(1, 1, 1), dtype='uint8')
    for k, v in exp_profile.items():
        assert profile[k] == v


@pytest.mark.parametrize(
    'dtype, compress, exp_value',
    [
        # compress defaults to 'jpeg' if dtype is uint8, and to 'deflate' otherwise
        ('uint8', None, 'jpeg'),
        ('uint16', None, 'deflate'),
        # compress is copied through as is when provided
        ('uint8', 'deflate', 'deflate'),
        ('uint16', 'jpeg', 'jpeg'),
        ('int16', 'lzw', 'lzw'),
        ('float32', 'zstd', 'zstd'),
    ],
)
def test_create_profile_compress(dtype: str, compress: str, exp_value: str):
    """Test ``create_profile()`` ``compress`` configuration."""
    for driver in Driver:
        profile, _ = common.create_profile(
            driver=driver, shape=(1, 1, 1), dtype=dtype, compress=compress
        )

        assert profile['compress'] == exp_value


@pytest.mark.parametrize(
    'compress, shape, exp_value',
    [
        # jpeg compression with 3 bands should give ''ycbcr'
        ('jpeg', (3, 1, 1), 'ycbcr'),
        # any other configuration should give None
        ('deflate', (3, 1, 1), None),
    ],
)
def test_create_profile_photometric(compress: str, shape: tuple, exp_value: str | None):
    """Test ``create_profile()`` ``photometric`` configuration with ``driver='gtiff'``."""
    profile, _ = common.create_profile(
        driver=Driver.gtiff, shape=shape, dtype='uint8', compress=compress
    )

    assert profile['dtype'] == 'uint8'
    assert profile['compress'] == compress
    assert profile.get('photometric', None) == exp_value


@pytest.mark.parametrize('driver', Driver)
def test_create_profile_12bit_jpeg(driver: Driver):
    """Test ``create_profile()`` correctly configures a 12bit jpeg profile."""
    # Note: depending on how rasterio is built, it may or may not support reading/writing 12 bit
    # jpeg compression.  This test just checks the profile is correct.
    profile, write_mask = common.create_profile(
        driver=driver, shape=(1, 1, 1), dtype='uint16', compress=Compress.jpeg
    )

    assert write_mask
    assert profile['dtype'] == 'uint16'
    assert profile['compress'] == 'jpeg'
    assert 'nbits' in profile and profile['nbits'] == 12


@pytest.mark.parametrize(
    'dtype, write_mask, exp_values',
    [
        # with a uint8 dtype (i.e. jpeg compression) write_mask should default to True and nodata
        # to None
        ('uint8', None, (True, None)),
        # with other dtypes write_mask should default to False and nodata to the dtype min value /
        # nan
        ('uint16', None, (False, 0)),
        ('int16', None, (False, np.iinfo('int16').min)),
        # when write_mask is False, it should be copied through as is, and nodata set to the
        # dtype min value / nan
        ('uint8', False, (False, 0)),
        ('float32', False, (False, float('nan'))),
        ('float64', False, (False, float('nan'))),
        # when write_mask is True, it should be copied through as is, and nodata set to None
        ('uint8', True, (True, None)),
    ],
)
def test_create_profile_write_mask_nodata(dtype: str, write_mask: bool | None, exp_values: tuple):
    """Test ``create_profile()`` correctly sets ``write_mask`` and ``nodata``."""
    for driver in Driver:
        profile, write_mask = common.create_profile(
            driver=driver, shape=(1, 1, 1), dtype=dtype, write_mask=write_mask
        )

        assert write_mask is exp_values[0]
        if profile['nodata'] is None or exp_values[1] is None:
            assert profile['nodata'] is None and exp_values[1] is None
        else:
            assert common.nan_equals(profile['nodata'], exp_values[1])


def test_create_profile_driver_error():
    """Test ``create_profile()`` raises an error when ``driver`` is not supported."""
    with pytest.raises(ValueError) as ex:
        common.create_profile(driver='other', shape=(1, 1, 1), dtype='uint8')

    assert 'other' in str(ex.value)


def test_create_profile_dtype_error():
    """Test ``create_profile()`` raises an error when ``dtype`` is not supported."""
    with pytest.raises(OrthorityError) as ex:
        common.create_profile(
            driver=Driver.gtiff, shape=(1, 1, 1), dtype='uint32', compress=Compress.jpeg
        )

    assert 'uint32' in str(ex.value)


@pytest.mark.parametrize('driver', Driver)
def test_create_profile_compress_error(driver: Driver):
    """Test ``create_profile()`` raises an error when ``compress`` is JPEG and ``dtype`` is not
    uint8 or uint16.
    """
    with pytest.raises(OrthorityError) as ex:
        common.create_profile(
            driver=driver, shape=(1, 1, 1), dtype='float32', compress=Compress.jpeg
        )

    assert 'uint8' in str(ex.value)


def test_create_profile_creation_options():
    """Test ``create_profile()`` populates the profile with ``creation_options`` creation options
    only.
    """
    driver = Driver.gtiff
    dtype = 'uint16'
    shape = (3, 2, 1)
    creation_options = dict(item1=123, item2='abc')
    profile, write_mask = common.create_profile(
        driver=driver, shape=shape, dtype=dtype, creation_options=creation_options
    )

    exp_profile = dict(
        driver=driver.value,
        dtype=dtype,
        width=shape[2],
        height=shape[1],
        count=shape[0],
        bigtiff='if_safer',
        nodata=0,
        **creation_options,
    )
    assert write_mask is False
    assert profile == exp_profile


@pytest.mark.parametrize(
    'driver, count, dtype, compress, write_mask',
    [
        (Driver.gtiff, 1, 'uint8', Compress.jpeg, False),
        (Driver.gtiff, 1, 'uint16', Compress.deflate, True),
        (Driver.gtiff, 3, 'float32', Compress.lzw, False),
        (Driver.gtiff, 3, 'uint8', Compress.jpeg, True),
        (Driver.gtiff, 3, 'float64', Compress.zstd, False),
        (Driver.cog, 1, 'uint8', Compress.jpeg, False),
        (Driver.cog, 1, 'uint16', Compress.deflate, True),
        (Driver.cog, 3, 'float32', Compress.lzw, False),
        (Driver.cog, 3, 'uint8', Compress.jpeg, True),
        (Driver.cog, 3, 'float64', Compress.zstd, False),
    ],
)
def test_create_profile_image(
    driver: Driver, count: int, dtype: str, compress: Compress, write_mask: bool, tmp_path: Path
):
    """Test the ``create_profile()`` profile generates an image with the correct configuration."""
    # GDAL 3.13.3 sets LAYOUT=COG for any GeoTIFF with 1 tile (even if it has overviews and is
    # not a COG), so choose shape to produce >1 tile
    shape = (count, 512, 520)
    profile, write_mask = common.create_profile(
        driver=driver, shape=shape, dtype=dtype, compress=compress, write_mask=write_mask
    )
    array = 100 * np.ones(shape, dtype=dtype)
    test_file = tmp_path.joinpath('test.tif')
    with rio.open(test_file, 'w', **profile) as im:
        im.write(array)
        if write_mask:
            im.write_mask(array > 0)

    with rio.open(test_file, 'r') as im:
        # driver
        assert im.driver.lower() == 'gtiff'
        im_struct = im.tags(ns='IMAGE_STRUCTURE')
        if driver is Driver.gtiff:
            assert 'LAYOUT' not in im_struct or im_struct['LAYOUT'].lower() != 'cog'
        else:
            assert im_struct['LAYOUT'].lower() == 'cog'

        # tiling
        assert im.profile['tiled']
        assert im.profile['blockxsize'] == im.profile['blockysize'] == 512

        # dtype and compression
        assert im.dtypes[0] == dtype
        assert compress.value in im.profile['compress'].lower()

        # photometric
        if shape[0] == 3 and compress is Compress.jpeg:
            assert im.photometric is PhotometricInterp.ycbcr
        else:
            assert im.photometric is None

        # write_mask and nodata
        mask_flag = MaskFlags.per_dataset if write_mask else MaskFlags.nodata
        assert all([mf[0] == mask_flag for mf in im.mask_flag_enums])
        assert (
            (im.nodata is None)
            if write_mask
            else common.nan_equals(im.nodata, common._nodata_vals[dtype])
        )


@pytest.mark.parametrize(
    'driver, creation_options',
    [
        (
            Driver.gtiff,
            dict(
                tiled=True,
                blockxsize=256,
                blockysize=256,
                compress='jpeg',
                photometric='ycbcr',
                jpeg_quality=90,
            ),
        ),
        (Driver.cog, dict(blocksize=256, compress='jpeg', quality=90)),
    ],
)
def test_create_profile_image_creation_options(
    tmp_path: Path, driver: Driver, creation_options: dict
):
    """Test the ``create_profile()`` profile with ``creation_options`` generates an image with the
    correct configuration.
    """
    # GDAL 3.13.3 sets LAYOUT=COG for any GeoTIFF with 1 tile (even if it has overviews and is
    # not a COG), so choose shape to produce >1 tile
    shape = (3, 512, 520)
    dtype = 'uint8'
    write_mask = True
    profile, write_mask = common.create_profile(
        driver=driver,
        shape=shape,
        dtype=dtype,
        write_mask=write_mask,
        creation_options=creation_options,
    )
    array = 100 * np.ones(shape, dtype=dtype)
    test_file = tmp_path.joinpath('test.tif')
    with rio.open(test_file, 'w', **profile) as im:
        im.write(array)
        if write_mask:
            im.write_mask(array > 0)
        # overviews are required to differentiate between COG and GeoTIFF
        im.build_overviews([2])

    with rio.open(test_file, 'r') as im:
        # driver
        assert im.driver.lower() == 'gtiff'
        im_struct = im.tags(ns='IMAGE_STRUCTURE')
        if driver is Driver.gtiff:
            assert 'LAYOUT' not in im_struct or im_struct['LAYOUT'].lower() != 'cog'
        else:
            assert im_struct['LAYOUT'].lower() == 'cog'

        # tiling
        assert im.profile['tiled'] is True
        assert im.profile['blockxsize'] == im.profile['blockysize'] == 256

        # compression
        assert 'jpeg' in im.profile['compress'].lower()
        assert im.photometric is PhotometricInterp.ycbcr
        im_struct = im.tags(ns='IMAGE_STRUCTURE')
        assert im_struct['JPEG_QUALITY'] == '90'


@pytest.mark.parametrize(
    'src_dtype, dst_dtype',
    [
        ('uint16', 'uint8'),
        ('uint16', 'int16'),
        ('uint16', 'float32'),
        ('float32', 'uint8'),
        ('float32', 'uint16'),
        ('float32', 'int16'),
        ('float32', 'int32'),
        ('float32', 'float32'),
        ('float32', 'float64'),
        ('float64', 'float32'),
        ('float64', 'float64'),
    ],
)
def test_convert_array_dtype(src_dtype: str, dst_dtype: str):
    """Test convert_array_dtype() conversion with combinations covering rounding and clipping
    (with and w/o type promotion).
    """
    src_info = np.iinfo(src_dtype) if np.issubdtype(src_dtype, np.integer) else np.finfo(src_dtype)
    dst_info = np.iinfo(dst_dtype) if np.issubdtype(dst_dtype, np.integer) else np.finfo(dst_dtype)

    # create array that spans the src_dtype range & includes decimals
    array = np.geomspace(1, src_info.max, 50, dtype=src_dtype).reshape(5, 10)
    if src_info.min != 0:
        array = np.concatenate(
            (array, np.geomspace(-1, src_info.min, 50, dtype=src_dtype).reshape(5, 10))
        )

    # convert to dtype
    test_array = common.convert_array_dtype(array, dst_dtype)

    # create rounded & clipped array to test against
    ref_array = array
    if np.issubdtype(dst_dtype, np.integer):
        # promote dtype to clip correctly
        ref_array = ref_array.astype(np.promote_types(array.dtype, dst_dtype))
        ref_array = np.clip(np.round(ref_array), dst_info.min, dst_info.max)
    elif np.issubdtype(src_dtype, np.floating):
        # don't clip float but set out of range vals to +-inf (as np.astype does)
        ref_array[ref_array < dst_info.min] = float('-inf')
        ref_array[ref_array > dst_info.max] = float('inf')
        assert np.any(ref_array % 1 != 0)  # check contains decimals

    assert test_array.dtype == dst_dtype
    # use approx test for case of (expected) precision loss e.g. float64->float32
    assert test_array == pytest.approx(ref_array, rel=1e-6)


def test_build_overviews():
    """Test build_overviews() builds overviews for an open in-memory dataset."""
    # create in-memory dataset
    array = checkerboard((768, 1024)).astype('uint8')
    array = np.stack((array,) * 3, axis=0)
    profile = create_profile(array)
    buf = BytesIO()
    with rio.open(buf, 'w', driver='GTiff', **profile) as im:
        im.write(array)
        # build overviews
        common.build_overviews(im, min_level_pixels=256)

    buf.seek(0)
    with rio.open(buf, 'r') as im:
        assert len(im.overviews(1)) > 0


def test_block_windows(ms_float_src_file):
    """Test ``block_windows()`` against the corresponding Rasterio method."""
    with rio.open(ms_float_src_file, 'r') as im:
        test_block_wins = [*common.block_windows(im)]
        ref_block_wins = [win for _, win in im.block_windows(1)]

    assert test_block_wins == ref_block_wins


# both PyPI and conda-forge OpenCV packages for macOS are built with GCD which is not supported by
# cv2.setNumThreads() (see https://github.com/opencv/opencv/issues/23091)
@pytest.mark.skipif(sys.platform == 'darwin', reason='Not supported')
def test_limit_cv_threads():
    """Test ``limit_cv_threads()``."""
    start_limit = cv2.getNumThreads()
    limit = 1 if start_limit > 1 else 2
    with common.limit_cv_threads(limit):
        assert cv2.getNumThreads() == limit
    assert cv2.getNumThreads() == start_limit


# the PyPI NumPy package for macOS uses Accelerate which is not supported by threadpoolctl
# (see https://github.com/joblib/threadpoolctl/issues/135)
@pytest.mark.skipif(sys.platform == 'darwin', reason="Not supported")
def test_limit_blas_omp_threads():
    """Test ``limit_blas_omp_threads()``."""
    import numpy as np  # ensure numpy is imported  # noqa: F401

    # get starting info (avoiding known issues)
    with common.limit_blas_omp_threads() as limiter:
        start_info = limiter._controller.info()

    # test limits are set correctly inside the context
    limits = 1  # assumes the limits are not 1 already
    with common.limit_blas_omp_threads(limits=limits) as limiter:
        info = limiter._controller.info()
        assert len(info) >= 1
        assert all(i['num_threads'] == limits for i in info)
        os.cpu_count()

    # test limits revert to their starting values
    assert limiter._controller.info() == start_info

    try:
        # test thread initialiser() sets limits correctly
        limiter.initialiser()
        info = limiter._controller.info()
        assert len(info) >= 1
        assert all(i['num_threads'] == limits for i in info)
    finally:
        # revert to starting values
        threadpool_limits(start_info)


def test_memory_dataset():
    """Test ``MemoryDataset``."""
    crs = CRS.from_epsg(3857)
    transform = from_origin(10, 20, 5, 5)
    shape = (3, 5, 20)
    dtype = 'float32'
    array = np.arange(np.prod(shape), dtype=dtype).reshape(*shape)

    with common.MemoryDataset(array, crs=crs, transform=transform) as ds:
        assert ds.crs == crs
        assert ds.transform == transform
        assert ds.dtypes[0] == dtype

        test_array = ds.read()
        assert (test_array == array).all()

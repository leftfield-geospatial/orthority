.. include:: shared.txt

``oty exif``
============

Frame camera models can be derived from image EXIF / XMP tags with |oty exif|_.  The :doc:`EXIF / XMP documentation <../../file_formats/exif_xmp>` describes the required tags.  This example orthorectifies drone imagery using an OpenDroneMap generated DSM.  Ortho images are placed in the current directory:

.. code-block:: bash

    oty exif --dem odm/odm_dem/dsm.tif odm/images/*.tif

The world / ortho CRS defaults to a UTM CRS whose zone covers the camera positions.  This can be changed with :option:`--crs <oty-exif --crs>`:

.. code-block:: bash

    oty exif --dem odm/odm_dem/dsm.tif --crs EPSG:32651 odm/images/*.tif

If necessary, manufacturer defaults for converting roll, pitch & yaw tag values to the `standard convention <https://support.pix4d.com/hc/en-us/articles/202558969#Yaw,%20Pitch,%20Roll%20definition>`__, can be overriden with :option:`--rpy-gains <oty-exif --rpy-gains>` and :option:`--rpy-offsets <oty-exif --rpy-offsets>`:

.. code-block:: bash

    oty exif --dem odm/odm_dem/dsm.tif --rpy-gains 1 1 1 --rpy-offsets 0 90 0 odm/images/100_0005_0140.tif


.. note::

    EXIF / XMP tag values typically contain inaccuracies that can result in distortion and positioning errors in the ortho images.  This is the case with the Orthority test data, and a general limitation of this approach.

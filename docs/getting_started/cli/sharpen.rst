.. include:: shared.txt

``oty sharpen``
===============

|oty sharpen|_ implements a Gram-Schmidt pan-sharpening method.  This example pan-sharpens a multispectral (RGB) drone image with its matching panchromatic image:

.. code-block:: bash

    oty sharpen --pan pan_sharp/pan.tif --multispectral pan_sharp/ms.tif --out-file pan_sharp.tif

Multispectral band indexes for sharpening can be specified with :option:`--ms-index <oty-sharpen --ms-index>`.  By default all non-alpha multispectral bands are used.

.. code-block:: bash

    oty sharpen --pan pan_sharp/pan.tif --multispectral pan_sharp/ms.tif --out-file pan_sharp.tif --ms-index 1 --ms-index 2 --ms-index 3

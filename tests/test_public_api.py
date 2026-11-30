"""The public API (REFACTOR_PROGRESS.md ×50): what users import, and that the
removed capture-object API stays removed. No real data needed."""
import importlib

import pytest


def test_top_level_api():
    import hypso
    from hypso import Product, open, read_product, write_product  # noqa: F401, A004

    assert callable(hypso.open) and isinstance(Product, type)
    assert hypso.__version__


def test_processing_functions():
    from hypso.processing import (  # noqa: F401
        capture_params, correct_atmosphere, l1a_to_l1b, georeference_l1b, l1b_to_l1c, select_bands, make_l2b, derive,
    )


def test_io_modules():
    from hypso.io.naming import parse_product_name, product_name  # noqa: F401
    from hypso.io.product import convert_product, list_band_variables, read_product, write_product  # noqa: F401
    from hypso.io.provenance import add_step, PRODUCT_FORMAT_VERSION  # noqa: F401


def test_masks_and_ac():
    from hypso.masks import read_sea_land_cloud, sea_land_cloud_masks  # noqa: F401
    from hypso.masks.flags import apply_flags, decode_flags, encode_flags  # noqa: F401
    from hypso.ac import (  # noqa: F401
        load_acolite_l2r_nc, load_acolite_l2w_nc, load_ocsmart_h5, load_polymer_l2_v1_nc, load_polymer_l2_v2_nc,
    )
    from hypso.ac.config import load_ac_config, tool_config  # noqa: F401


def test_srf():
    from hypso.srf import (SpectralResponse, compute_spectral_response, earth_sun_distance,  # noqa: F401
                           load_solar_irradiance, srf_dataset)
    from hypso.processing import toa_reflectance  # noqa: F401


def test_grid():
    from hypso.grid import (area_definition, grid_area, regrid, resample_product, swath_definition,  # noqa: F401
                            utm_crs)


def test_window():
    from hypso.window import window_statistics  # noqa: F401


def test_rgb():
    from hypso.rgb import HSI2RGB  # noqa: F401


def test_polymer_srf_getter_hook_paths():
    # Polymer resolves these by dotted name (srf_getter=<path>) inside its own
    # process, so they must resolve exactly as written.
    mod = importlib.import_module("hypso.ac.ac_polymer")
    for path, func in ((mod.SRF_GETTER_PATH, mod.ac_polymer_srf_getter),
                       (mod.SRF_GETTER_FROM_L1_PATH, mod.ac_polymer_srf_getter_from_l1)):
        module_path, attr_name = path.rsplit(".", 1)
        assert getattr(importlib.import_module(module_path), attr_name) is func


@pytest.mark.parametrize("name", ["Hypso", "Hypso1", "Hypso2"])
def test_capture_object_api_removed(name):
    import hypso
    assert not hasattr(hypso, name)


@pytest.mark.parametrize("module", ["hypso.HypsoCapture", "hypso.capture_types", "hypso.containers",
                                    "hypso.io.dispatch", "hypso.io.reader", "hypso.io.writer", "hypso.load",
                                    "hypso.write", "hypso.calibration.pipeline", "hypso.ac.adapters.polymer",
                                    "hypso.classification", "hypso.spectral_analysis", "hypso.reflectance",
                                    "hypso.georeferencing", "hypso.geometry_definition", "hypso.resample",
                                    "hypso.masks.jonas_svm_classifier", "hypso.masks.jon_cnn_classifier"])
def test_old_modules_removed(module):
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(module)
